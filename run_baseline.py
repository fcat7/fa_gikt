import argparse
import json
import os
import random

import numpy as np
import torch

from config import get_config
from dataset import UnifiedParquetDataset
from models.factory import ModelFactory
from trainer import BaselineTrainer


def set_seed(seed=42):
	random.seed(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False


def get_metadata(processed_data_dir):
	metadata_path = os.path.join(processed_data_dir, "metadata.json")
	if not os.path.exists(metadata_path):
		raise FileNotFoundError(
			f"Metadata file not found: {metadata_path}. Please execute data_process.py first."
		)
	with open(metadata_path, "r", encoding="utf-8") as f:
		meta = json.load(f)
	num_question = meta["metrics"].get("n_question", 0)
	num_skill = meta["metrics"].get("n_skill", 0)
	return num_question, num_skill


def load_best_params(model_name, dataset_name, best_params_root):
	best_params_path = os.path.join(best_params_root, f"{model_name}_best_params.json")
	if not os.path.exists(best_params_path):
		return {}

	with open(best_params_path, "r", encoding="utf-8") as f:
		best_params_dict = json.load(f)

	ds_name = dataset_name.lower()
	base_ds_name = ds_name.split("-")[0]
	matched_key = None
	for k in best_params_dict.keys():
		k_norm = k.lower()
		if k_norm == base_ds_name or k_norm in base_ds_name:
			matched_key = k
			break

	if matched_key:
		print(f"[{model_name.upper()}] Auto-loading parameters for '{matched_key}':")
		return best_params_dict[matched_key]
	if "default" in best_params_dict:
		print(f"[{model_name.upper()}] No match for '{dataset_name}', using 'default' parameters:")
		return best_params_dict["default"]

	print(f"[{model_name.upper()}] No best params found for '{dataset_name}', and no 'default' provided.")
	return {}


def main():
	parser = argparse.ArgumentParser(description="Train baseline KT models")
	parser.add_argument(
		"--model_name",
		type=str,
		required=True,
		choices=["dkt", "dkvmn", "akt", "simplekt", "deep_irt", "gikt"],
		help="Baseline model name",
	)
	parser.add_argument("--dataset", type=str, required=True, help="Dataset name, e.g. assist09")
	parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
	parser.add_argument("--k_fold", type=int, default=5, help="K-Fold cross validation splits")
	parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
	parser.add_argument("--save_model", action="store_true", help="Enable model saving (global best only)")
	parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
	parser.add_argument("--learning_rate", type=float, default=None, help="如果提供，将覆盖最优学习率 (快速测试使用)")
	parser.add_argument("--seed", type=int, default=42, help="Random seed")
	args = parser.parse_args()

	set_seed(args.seed)
	print(f"[{args.model_name.upper()}] Seed fixed to {args.seed}")

	project_root = os.path.dirname(os.path.abspath(__file__))
	best_params_root = os.path.join(project_root, "config", "best_params")
	model_kwargs = load_best_params(args.model_name, args.dataset, best_params_root)
	for param_k, param_v in model_kwargs.items():
		print(f"  |-- {param_k} = {param_v}")

	if args.learning_rate is not None:
		model_kwargs["learning_rate"] = args.learning_rate
		print(f"[{args.model_name.upper()}] learning_rate overridden to: {args.learning_rate}")

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	data_config = get_config(args.dataset)
	num_question, num_skill = get_metadata(data_config.PROCESSED_DATA_DIR)

	print(f"[{args.model_name.upper()}] Loading dataset {args.dataset}...")
	dataset = UnifiedParquetDataset(data_config, mode="train")
	test_dataset = UnifiedParquetDataset(data_config, mode="test")

	checkpoint_dir = os.path.join(data_config.path.MODEL_DIR, "baseline")
	os.makedirs(checkpoint_dir, exist_ok=True)
	save_path = os.path.join(
		checkpoint_dir,
		f"{args.model_name}_{args.dataset}_best.pt",
	)

	def factory_func(**f_kwargs):
		f_kwargs.update(model_kwargs)
		f_kwargs.pop("model_name", None)
		f_kwargs.pop("dataset_name", None)
		return ModelFactory.get_model(args.model_name, **f_kwargs)

	save_model = args.save_model
	kwargs = {
		"task_name": "train_baseline",
		"model_name": args.model_name,
		"dataset_name": args.dataset,
		"epochs": args.epochs,
		"batch_size": args.batch_size,
		"learning_rate": model_kwargs.get("learning_rate", 1e-3),
		"k_fold": args.k_fold,
		"patience": args.patience,
		"save_model": save_model,
		"save_fold_checkpoints": False,
		"save_global_best": save_model,
		"model_save_path": save_path,
		"amp_enabled": False,
	}

	trainer = BaselineTrainer(
		model_factory_func=factory_func,
		num_question=num_question,
		num_skill=num_skill,
		device=device,
		config=data_config,
		kwargs=kwargs,
	)

	print(f"Start training {args.model_name.upper()}...")
	if save_model:
		print(f"  - Global best path: {save_path}")

	fold_aucs = trainer.cross_validate(dataset, test_dataset=test_dataset)
	best_auc = max(fold_aucs) if fold_aucs else 0.0
	print(f"[{args.model_name.upper()}] Training finished. Max validation AUC: {best_auc:.4f}")
	if save_model and os.path.exists(save_path):
		print(f"Saved to {save_path}")


if __name__ == "__main__":
	main()
