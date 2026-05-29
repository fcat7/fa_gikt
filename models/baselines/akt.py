import math
import numpy as np
import torch
import torch.nn.functional as F
from enum import IntEnum
from torch import nn
from torch.nn.init import xavier_uniform_, constant_


class Dim(IntEnum):
	batch = 0
	seq = 1
	feature = 2


class AKT(nn.Module):
	def __init__(self, n_question, n_skill=None, d_model=256, n_blocks=1, dropout=0.05, d_ff=256,
			kq_same=1, final_fc_dim=512, num_attn_heads=8, separate_qa=False):
		super().__init__()
		self.model_name = "akt"
		self.n_question = n_question
		self.n_skill = n_skill if n_skill is not None else n_question
		self.dropout = dropout
		self.kq_same = kq_same
		self.n_pid = 0
		self.model_type = self.model_name
		self.separate_qa = separate_qa
		self.emb_type = "qid"
		embed_l = d_model

		self.c_embed = nn.Embedding(self.n_skill + 10, embed_l)
		self.q_diff_embed = nn.Embedding(self.n_question + 10, 1)
		self.c_var_embed = nn.Embedding(self.n_skill + 10, embed_l)

		if self.separate_qa:
			self.r_embed = nn.Embedding(2 * self.n_question + 10, embed_l)
		else:
			self.r_embed = nn.Embedding(10, embed_l)
		self.r_var_embed = nn.Embedding(10, embed_l)

		self.model = Architecture(
			n_question=n_question,
			n_blocks=n_blocks,
			n_heads=num_attn_heads,
			dropout=dropout,
			d_model=d_model,
			d_feature=d_model // num_attn_heads,
			d_ff=d_ff,
			kq_same=self.kq_same,
			model_type=self.model_type,
			emb_type=self.emb_type,
		)

		self.out = nn.Sequential(
			nn.Linear(d_model + embed_l, final_fc_dim),
			nn.ReLU(),
			nn.Dropout(self.dropout),
			nn.Linear(final_fc_dim, 256),
			nn.ReLU(),
			nn.Dropout(self.dropout),
			nn.Linear(256, 1),
		)
		self.reset()

	def reset(self):
		for p in self.parameters():
			if p.size(0) == self.n_pid + 1 and self.n_pid > 0:
				torch.nn.init.constant_(p, 0.)
		if hasattr(self, "q_diff_embed"):
			torch.nn.init.constant_(self.q_diff_embed.weight, 0.)

	def base_emb(self, q_data, c_data, target):
		q_data = q_data * (q_data > -1).long()
		c_data = c_data * (c_data > -1).long()
		target = target * (target > -1).long()

		c_emb = self.c_embed(c_data)
		q_diff = self.q_diff_embed(q_data)
		c_var = self.c_var_embed(c_data)

		q_embed_data = c_emb + q_diff * c_var

		if self.separate_qa:
			qa_data = q_data + self.n_question * target
			r_emb = self.r_embed(qa_data)
		else:
			r_emb = self.r_embed(target)
		r_var = self.r_var_embed(target)
		qa_embed_data = (c_emb + r_emb) + q_diff * (r_var + c_var)
		return q_embed_data, qa_embed_data

	def forward(self, question, response, mask=None, interval_time=None, response_time=None, skill=None):
		q_data = question
		c_data = skill if skill is not None else torch.zeros_like(question)
		target = response

		if self.emb_type.startswith("qid"):
			q_embed_data, qa_embed_data = self.base_emb(q_data, c_data, target)

		pid_embed_data = None

		d_output = self.model(q_embed_data, qa_embed_data, pid_embed_data, padding_mask=mask)
		concat_q = torch.cat([d_output[:, :-1, :], q_embed_data[:, 1:, :]], dim=-1)
		output = self.out(concat_q).squeeze(-1)
		return output


class Architecture(nn.Module):
	def __init__(self, n_question, n_blocks, d_model, d_feature, d_ff, n_heads, dropout, kq_same, model_type, emb_type):
		super().__init__()
		self.d_model = d_model
		self.model_type = model_type

		if model_type in {"akt"}:
			self.blocks_1 = nn.ModuleList([
				TransformerLayer(
					d_model=d_model,
					d_feature=d_model // n_heads,
					d_ff=d_ff,
					dropout=dropout,
					n_heads=n_heads,
					kq_same=kq_same,
					emb_type=emb_type,
				)
				for _ in range(n_blocks)
			])
			self.blocks_2 = nn.ModuleList([
				TransformerLayer(
					d_model=d_model,
					d_feature=d_model // n_heads,
					d_ff=d_ff,
					dropout=dropout,
					n_heads=n_heads,
					kq_same=kq_same,
					emb_type=emb_type,
				)
				for _ in range(n_blocks * 2)
			])

	def forward(self, q_embed_data, qa_embed_data, pid_embed_data, padding_mask=None):
		seqlen, _ = q_embed_data.size(1), q_embed_data.size(0)

		qa_pos_embed = qa_embed_data
		q_pos_embed = q_embed_data

		y = qa_pos_embed
		x = q_pos_embed

		for block in self.blocks_1:
			y = block(causal_k=1, query=y, key=y, values=y, pdiff=pid_embed_data, padding_mask=padding_mask)
		flag_first = True
		for block in self.blocks_2:
			if flag_first:
				x = block(causal_k=1, query=x, key=x, values=x, apply_pos=False, pdiff=pid_embed_data, padding_mask=padding_mask)
				flag_first = False
			else:
				x = block(causal_k=0, query=x, key=x, values=y, apply_pos=True, pdiff=pid_embed_data, padding_mask=padding_mask)
				flag_first = True
		return x


class TransformerLayer(nn.Module):
	def __init__(self, d_model, d_feature, d_ff, n_heads, dropout, kq_same, emb_type):
		super().__init__()
		kq_same = kq_same == 1
		self.masked_attn_head = MultiHeadAttention(
			d_model,
			d_feature,
			n_heads,
			dropout,
			kq_same=kq_same,
			emb_type=emb_type,
		)

		self.layer_norm1 = nn.LayerNorm(d_model)
		self.dropout1 = nn.Dropout(dropout)

		self.linear1 = nn.Linear(d_model, d_ff)
		self.activation = nn.ReLU()
		self.dropout = nn.Dropout(dropout)
		self.linear2 = nn.Linear(d_ff, d_model)

		self.layer_norm2 = nn.LayerNorm(d_model)
		self.dropout2 = nn.Dropout(dropout)

	def forward(self, causal_k, query, key, values, apply_pos=True, pdiff=None, padding_mask=None):
		seqlen, batch_size = query.size(1), query.size(0)
		nopeek_mask = np.triu(np.ones((1, 1, seqlen, seqlen)), k=causal_k).astype("uint8")
		src_mask = (torch.from_numpy(nopeek_mask) == 0).to(query.device)

		if padding_mask is not None:
			p_mask = padding_mask.view(batch_size, 1, 1, seqlen).bool()
			src_mask = src_mask & p_mask

		if causal_k == 0:
			query2 = self.masked_attn_head(query, key, values, mask=src_mask, zero_pad=True, pdiff=pdiff)
		else:
			query2 = self.masked_attn_head(query, key, values, mask=src_mask, zero_pad=False, pdiff=pdiff)

		query = query + self.dropout1(query2)
		query = self.layer_norm1(query)
		if apply_pos:
			query2 = self.linear2(self.dropout(self.activation(self.linear1(query))))
			query = query + self.dropout2(query2)
			query = self.layer_norm2(query)
		return query


class MultiHeadAttention(nn.Module):
	def __init__(self, d_model, d_feature, n_heads, dropout, kq_same, bias=True, emb_type="qid"):
		super().__init__()
		self.d_model = d_model
		self.emb_type = emb_type
		if emb_type.endswith("avgpool"):
			pool_size = 3
			self.pooling = nn.AvgPool1d(pool_size, stride=1, padding=pool_size // 2, count_include_pad=False)
			self.out_proj = nn.Linear(d_model, d_model, bias=bias)
		elif emb_type.endswith("linear"):
			self.linear = nn.Linear(d_model, d_model, bias=bias)
			self.out_proj = nn.Linear(d_model, d_model, bias=bias)
		elif emb_type.startswith("qid"):
			self.d_k = d_feature
			self.h = n_heads
			self.kq_same = kq_same

			self.v_linear = nn.Linear(d_model, d_model, bias=bias)
			self.k_linear = nn.Linear(d_model, d_model, bias=bias)
			if kq_same is False:
				self.q_linear = nn.Linear(d_model, d_model, bias=bias)
			self.dropout = nn.Dropout(dropout)
			self.proj_bias = bias
			self.out_proj = nn.Linear(d_model, d_model, bias=bias)
			self.gammas = nn.Parameter(torch.zeros(n_heads, 1, 1))
			torch.nn.init.xavier_uniform_(self.gammas)
			self._reset_parameters()

	def _reset_parameters(self):
		xavier_uniform_(self.k_linear.weight)
		xavier_uniform_(self.v_linear.weight)
		if self.kq_same is False:
			xavier_uniform_(self.q_linear.weight)

		if self.proj_bias:
			constant_(self.k_linear.bias, 0.)
			constant_(self.v_linear.bias, 0.)
			if self.kq_same is False:
				constant_(self.q_linear.bias, 0.)
			constant_(self.out_proj.bias, 0.)

	def forward(self, q, k, v, mask, zero_pad, pdiff=None):
		bs = q.size(0)

		if self.emb_type.endswith("avgpool"):
			scores = self.pooling(v)
			concat = self.pad_zero(scores, bs, scores.shape[2], zero_pad)
		elif self.emb_type.endswith("linear"):
			scores = self.linear(v)
			concat = self.pad_zero(scores, bs, scores.shape[2], zero_pad)
		elif self.emb_type.startswith("qid"):
			k = self.k_linear(k).view(bs, -1, self.h, self.d_k)
			if self.kq_same is False:
				q = self.q_linear(q).view(bs, -1, self.h, self.d_k)
			else:
				q = self.k_linear(q).view(bs, -1, self.h, self.d_k)
			v = self.v_linear(v).view(bs, -1, self.h, self.d_k)

			k = k.transpose(1, 2)
			q = q.transpose(1, 2)
			v = v.transpose(1, 2)

			gammas = self.gammas
			if self.emb_type.find("pdiff") == -1:
				pdiff = None
			scores = attention(q, k, v, self.d_k, mask, self.dropout, zero_pad, gammas, pdiff)
			concat = scores.transpose(1, 2).contiguous().view(bs, -1, self.d_model)

		output = self.out_proj(concat)
		return output

	def pad_zero(self, scores, bs, dim, zero_pad):
		if zero_pad:
			pad_zero = torch.zeros(bs, 1, dim).to(scores.device)
			scores = torch.cat([pad_zero, scores[:, 0:-1, :]], dim=1)
		return scores


def attention(q, k, v, d_k, mask, dropout, zero_pad, gamma=None, pdiff=None):
	scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
	bs, head, seqlen = scores.size(0), scores.size(1), scores.size(2)

	x1 = torch.arange(seqlen).expand(seqlen, -1).to(q.device)
	x2 = x1.transpose(0, 1).contiguous()

	with torch.no_grad():
		if scores.dtype == torch.float16:
			scores_ = scores.masked_fill(mask == 0, -65504.0)
		else:
			scores_ = scores.masked_fill(mask == 0, -1e32)
		scores_ = F.softmax(scores_, dim=-1)
		scores_ = scores_ * mask.float().to(q.device)
		distcum_scores = torch.cumsum(scores_, dim=-1)
		disttotal_scores = torch.sum(scores_, dim=-1, keepdim=True)
		position_effect = torch.abs(x1 - x2)[None, None, :, :].type(torch.FloatTensor).to(q.device)
		dist_scores = torch.clamp((disttotal_scores - distcum_scores) * position_effect, min=0.)
		dist_scores = dist_scores.sqrt().detach()
	m = nn.Softplus()
	gamma = -1. * m(gamma).unsqueeze(0)
	if pdiff is None:
		total_effect = torch.clamp(torch.clamp((dist_scores * gamma).exp(), min=1e-5), max=1e5)
	else:
		diff = pdiff.unsqueeze(1).expand(pdiff.shape[0], dist_scores.shape[1], pdiff.shape[1], pdiff.shape[2])
		diff = diff.sigmoid().exp()
		total_effect = torch.clamp(torch.clamp((dist_scores * gamma * diff).exp(), min=1e-5), max=1e5)
	scores = scores * total_effect

	scores.masked_fill_(mask == 0, -1e32)
	scores = F.softmax(scores, dim=-1)
	if zero_pad:
		pad_zero = torch.zeros(bs, head, 1, seqlen).to(q.device)
		scores = torch.cat([pad_zero, scores[:, :, 1:, :]], dim=2)
	scores = dropout(scores)
	output = torch.matmul(scores, v)
	return output
