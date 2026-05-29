import torch
import torch.nn as nn
from torch.nn import Module, Parameter, Embedding, Linear, Dropout
from torch.nn.init import kaiming_normal_


class DeepIRT(Module):
	def __init__(self, num_q, num_c, dim_s=64, size_m=50, dropout=0.2):
		super().__init__()
		self.model_name = "deep_irt"
		self.num_q = num_q
		self.num_c = num_c
		self.dim_s = dim_s
		self.size_m = size_m

		self.v_q_emb_layer = Embedding(self.num_q * 2 + 10, self.dim_s // 2)
		self.v_c_emb_layer = Embedding(self.num_c * 2 + 10, self.dim_s // 2)
		self.k_q_emb_layer = Embedding(self.num_q + 10, self.dim_s // 2)
		self.k_c_emb_layer = Embedding(self.num_c + 10, self.dim_s // 2)

		self.Mk = Parameter(torch.Tensor(self.size_m, self.dim_s))
		self.Mv0 = Parameter(torch.Tensor(self.size_m, self.dim_s))
		kaiming_normal_(self.Mk)
		kaiming_normal_(self.Mv0)

		self.f_layer = Linear(self.dim_s * 2, self.dim_s)
		self.dropout_layer = Dropout(dropout)
		self.p_layer = Linear(self.dim_s, 1)

		self.diff_layer = nn.Sequential(Linear(self.dim_s, 1), nn.Tanh())
		self.ability_layer = nn.Sequential(Linear(self.dim_s, 1), nn.Tanh())

		self.e_layer = Linear(self.dim_s, self.dim_s)
		self.a_layer = Linear(self.dim_s, self.dim_s)

	def forward(self, question, response, mask=None, interval_time=None, r_time=None, skill=None, **kwargs):
		batch_size = question.shape[0]
		skill = skill if skill is not None else torch.zeros_like(question)

		xq = question + self.num_q * response
		xc = skill + self.num_c * response

		k_q = self.k_q_emb_layer(question)
		k_c = self.k_c_emb_layer(skill)
		k = torch.cat([k_q, k_c], dim=-1)

		v_q = self.v_q_emb_layer(xq)
		v_c = self.v_c_emb_layer(xc)
		v = torch.cat([v_q, v_c], dim=-1)

		Mvt = self.Mv0.unsqueeze(0).repeat(batch_size, 1, 1)
		Mv = [Mvt]

		w = torch.softmax(torch.matmul(k, self.Mk.T), dim=-1)
		e = torch.sigmoid(self.e_layer(v))
		a = torch.tanh(self.a_layer(v))

		for et, at, wt in zip(e.permute(1, 0, 2), a.permute(1, 0, 2), w.permute(1, 0, 2)):
			Mvt = Mvt * (1 - (wt.unsqueeze(-1) * et.unsqueeze(1))) + \
				(wt.unsqueeze(-1) * at.unsqueeze(1))
			Mv.append(Mvt)

		Mv = torch.stack(Mv, dim=1)
		f = torch.tanh(
			self.f_layer(
				torch.cat(
					[
						(w[:, 1:].unsqueeze(-1) * Mv[:, 1:-1]).sum(-2),
						k[:, 1:]
					],
					dim=-1,
				)
			)
		)

		stu_ability = self.ability_layer(self.dropout_layer(f))
		que_diff = self.diff_layer(self.dropout_layer(k[:, 1:]))
		logits = 3.0 * stu_ability - que_diff
		logits = logits.squeeze(-1)
		return logits
