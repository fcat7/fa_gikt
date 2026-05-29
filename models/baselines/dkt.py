import torch
from torch import nn
from torch.nn import Module, Embedding, LSTM, Linear, Dropout


class DKT(Module):
	def __init__(self, num_question, num_skill=None, emb_dim=100, dropout=0.6):
		super().__init__()
		self.model_name = "dkt"
		self.num_question = num_question
		self.num_skill = num_skill if num_skill is not None else num_question
		self.emb_dim = emb_dim
		self.hidden_size = emb_dim

		self.c_emb = Embedding(self.num_skill * 2 + 10, self.emb_dim)
		self.lstm_layer = LSTM(self.emb_dim, self.hidden_size, batch_first=True)
		self.dropout_layer = Dropout(dropout)
		self.out_layer = Linear(self.hidden_size, self.num_skill)

	def forward(self, question, response, mask=None, interval_time=None, response_time=None, skill=None):
		skill = skill if skill is not None else torch.zeros_like(question)
		xc = skill + self.num_skill * response
		input_emb = self.c_emb(xc)
		h, _ = self.lstm_layer(input_emb)
		h = self.dropout_layer(h)

		y_logits = self.out_layer(h)
		pred_logits_full = y_logits[:, :-1, :]
		next_items = skill[:, 1:]
		gathered_logits = torch.gather(pred_logits_full, 2, next_items.unsqueeze(2)).squeeze(2)

		batch_size, seq_len = question.shape
		final_logits = torch.zeros(batch_size, seq_len, device=question.device)
		final_logits[:, :-1] = gathered_logits
		return final_logits
