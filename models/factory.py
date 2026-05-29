import os
import torch
from scipy import sparse

from models.baselines import AKT, DeepIRT, DKT, DKVMN, GIKT, SimpleKT
from util.utils import build_adj_list, gen_gikt_graph


class ModelFactory:
	@staticmethod
	def get_model(model_name, num_question, num_skill, device, config=None, **kwargs):
		name_key = model_name.lower()
		model = None

		if name_key == "gikt":
			q_neighbors = kwargs.get("q_neighbors")
			s_neighbors = kwargs.get("s_neighbors")
			qs_table = kwargs.get("qs_table")

			if q_neighbors is None or s_neighbors is None or qs_table is None:
				if config is None:
					raise ValueError("GIKT requires neighbors and qs_table or a valid config to load them.")
				q_neighbors_list, s_neighbors_list = build_adj_list(config.PROCESSED_DATA_DIR)
				q_neighbors, s_neighbors = gen_gikt_graph(
					q_neighbors_list,
					s_neighbors_list,
					kwargs.get("size_q_neighbors", 4),
					kwargs.get("size_s_neighbors", 10),
				)
				qs_table = torch.tensor(
					sparse.load_npz(os.path.join(config.PROCESSED_DATA_DIR, "qs_table.npz")).toarray(),
					dtype=torch.int64,
				).to(device)

			model = GIKT(
				num_question=num_question,
				num_skill=num_skill,
				q_neighbors=q_neighbors,
				s_neighbors=s_neighbors,
				qs_table=qs_table,
				agg_hops=kwargs.get("agg_hops", 3),
				dim_emb=kwargs.get("emb_dim", 100),
				dropout4gru=kwargs.get("dropout_linear", 0.1),
				dropout4gnn=kwargs.get("dropout_gnn", 0.1),
				rank_k=kwargs.get("rank_k", 20),
			).to(device)

		elif name_key == "dkt":
			emb_size = kwargs.get("emb_size", 64)
			dropout = kwargs.get("dropout", 0.1)
			model = DKT(num_question, num_skill, emb_dim=emb_size, dropout=dropout).to(device)

		elif name_key == "dkvmn":
			emb_size = kwargs.get("emb_size", 64)
			dim_s = kwargs.get("dim_s", emb_size)
			size_m = kwargs.get("size_m", 20)
			dropout = kwargs.get("dropout", 0.1)
			model = DKVMN(num_question, dim_s=dim_s, size_m=size_m, dropout=dropout).to(device)

		elif name_key == "akt":
			d_model = kwargs.get("d_model", 64)
			n_blocks = kwargs.get("n_blocks", 4)
			d_ff = kwargs.get("d_ff", 256)
			num_attn_heads = kwargs.get("num_attn_heads", 4)
			dropout = kwargs.get("dropout", 0.05)
			model = AKT(
				n_question=num_question,
				n_skill=num_skill,
				d_model=d_model,
				n_blocks=n_blocks,
				d_ff=d_ff,
				num_attn_heads=num_attn_heads,
				dropout=dropout,
			).to(device)

		elif name_key == "simplekt":
			d_model = kwargs.get("d_model", 256)
			n_blocks = kwargs.get("n_blocks", 4)
			d_ff = kwargs.get("d_ff", 256)
			num_attn_heads = kwargs.get("num_attn_heads", 4)
			dropout = kwargs.get("dropout", 0.1)
			final_fc_dim = kwargs.get("final_fc_dim", 256)
			model = SimpleKT(
				n_question=num_question,
				n_skill=num_skill,
				d_model=d_model,
				n_blocks=n_blocks,
				d_ff=d_ff,
				num_attn_heads=num_attn_heads,
				dropout=dropout,
				final_fc_dim=final_fc_dim,
			).to(device)

		elif name_key == "deep_irt":
			dim_s = kwargs.get("dim_s", kwargs.get("emb_size", 64))
			size_m = kwargs.get("size_m", 50)
			dropout = kwargs.get("dropout", 0.1)
			model = DeepIRT(num_q=num_question, num_c=num_skill, dim_s=dim_s, size_m=size_m, dropout=dropout).to(device)

		else:
			raise ValueError(f"Unknown model: {model_name}")

		if model is not None:
			model.model_name = name_key
		return model
