import gc
import logging
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import metrics
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, ShuffleSplit
from torch.utils.data import DataLoader, Subset

from dataset import SeqFeatureKey
from util.utils import plot_training_history


class BaselineTrainer:
	def __init__(self, model_factory_func, num_question, num_skill, device, config, kwargs):
		self.model_factory_func = model_factory_func
		self.num_question = num_question
		self.num_skill = num_skill
		self.device = device
		self.config = config
		self.kwargs = kwargs

		self.model_name = kwargs.get("model_name", "Unknown")
		self.dataset_name = kwargs.get("dataset_name", "Unknown")
		self.task_name = kwargs.get("task_name", "train_baseline")
		self.epochs = kwargs.get("epochs", 50)
		self.patience = kwargs.get("patience", 5)
		self.k_fold = kwargs.get("k_fold", 5)
		self.batch_size = kwargs.get("batch_size", 64)
		self.learning_rate = kwargs.get("learning_rate", 1e-3)
		self.reg_4pl = kwargs.get("reg_4pl", 1e-5)
		self.gradient_clip_norm = kwargs.get("gradient_clip_norm", 1.0)
		self.verbose_batch = kwargs.get("verbose_batch", False)
		self.save_model = kwargs.get("save_model", True)
		self.amp_enabled = kwargs.get("amp_enabled", False)

		self.criterion = nn.BCEWithLogitsLoss()
		self._setup_logger()

	def _setup_logger(self):
		self.logger = logging.getLogger("BaselineTrainer")
		self.logger.setLevel(logging.INFO)

		if not self.logger.handlers:
			formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
			ch = logging.StreamHandler()
			ch.setFormatter(formatter)
			self.logger.addHandler(ch)

			try:
				log_dir = getattr(self.config.path, "LOG_DIR", "./output/logs")
			except AttributeError:
				log_dir = "./output/logs"

			os.makedirs(log_dir, exist_ok=True)
			time_now = datetime.now().strftime("%Y%m%d_%H%M%S")
			log_file = os.path.join(log_dir, f"baseline_trainer_{time_now}_{self.model_name}_{self.dataset_name}.log")
			fh = logging.FileHandler(log_file, encoding="utf-8")
			fh.setFormatter(formatter)
			self.logger.addHandler(fh)
			self.logger.info(f"Logger initialized. File output: {log_file}")

	def _autocast_context(self, use_amp):
		if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
			device_type = "cuda" if torch.cuda.is_available() else "cpu"
			return torch.amp.autocast(device_type=device_type, enabled=use_amp)
		class DummyContext:
			def __enter__(self):
				return self
			def __exit__(self, exc_type, exc_val, exc_tb):
				return False
		return DummyContext()

	def _train_epoch(self, model, dataloader, optimizer, scaler, use_amp, epoch_idx=None):
		model.train()
		total_loss = 0.0
		total_samples = 0
		all_preds = []
		all_targets = []

		for batch_idx, batch in enumerate(dataloader):
			batch_start_time = time.time()
			features = {k: v.to(self.device) for k, v in batch.items()}
			question = features[SeqFeatureKey.Q].to(torch.long)
			skill = features.get(SeqFeatureKey.C, torch.zeros_like(question)).to(torch.long)
			response = features[SeqFeatureKey.R].to(torch.long)
			mask = features[SeqFeatureKey.MASK].to(torch.bool)
			eval_mask = features.get(SeqFeatureKey.EVAL_MASK, mask).to(torch.bool)
			interval = features[SeqFeatureKey.T_INTERVAL].to(torch.float32)
			r_time = features[SeqFeatureKey.T_RESPONSE].to(torch.float32)

			interval = torch.nan_to_num(interval, nan=0.0)
			r_time = torch.nan_to_num(r_time, nan=0.0)

			optimizer.zero_grad()
			model_name = getattr(model, "model_name", "").lower()
			cognitive_mode = getattr(model, "cognitive_mode", None)

			with self._autocast_context(use_amp):
				if model_name == "dkt":
					y_hat = model(question, response, mask, skill=skill)
					preds = y_hat[:, :-1]
				elif model_name in ["dkvmn", "akt", "simplekt", "deep_irt"]:
					try:
						y_hat = model(question, response, mask, interval, r_time, skill=skill)
					except TypeError:
						y_hat = model(question, response, mask, interval, r_time)
					preds = y_hat if y_hat.shape[1] != question.shape[1] else y_hat[:, :-1]
				elif model_name in ["gikt"] or cognitive_mode == "classic":
					y_hat = model(question, response, mask, interval, r_time)
					preds = y_hat[:, 1:]
				else:
					y_hat = model(question, response, mask)
					preds = y_hat[:, 1:]

				targets = response[:, 1:].float()
				mask_valid = mask[:, 1:]
				eval_mask_valid = eval_mask[:, 1:]
				final_mask = mask_valid & eval_mask_valid

				if final_mask.sum() == 0:
					continue

				preds_filtered = preds[final_mask]
				targets_filtered = targets[final_mask]
				loss = self.criterion(preds_filtered, targets_filtered)

				reg_loss = 0.0
				if hasattr(model, "discrimination_gain"):
					reg_loss += 0.01 * (model.discrimination_gain ** 2)
				if hasattr(model, "difficulty_bias"):
					reg_loss += self.reg_4pl * torch.sum(model.difficulty_bias.weight ** 2)
				if hasattr(model, "discrimination_bias"):
					reg_loss += self.reg_4pl * torch.sum(model.discrimination_bias.weight ** 2)
				if hasattr(model, "guessing_bias") and hasattr(model, "slipping_bias"):
					reg_loss += self.reg_4pl * torch.sum(model.guessing_bias.weight ** 2)
					reg_loss += self.reg_4pl * torch.sum(model.slipping_bias.weight ** 2)
				if model_name == "akt" and hasattr(model, "q_diff_embed"):
					rasch_loss = torch.sum(model.q_diff_embed.weight ** 2)
					reg_loss += 1e-5 * rasch_loss

				loss = loss + reg_loss

			scaler.scale(loss).backward()
			if self.gradient_clip_norm > 0:
				scaler.unscale_(optimizer)
				torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip_norm)
			scaler.step(optimizer)
			scaler.update()

			total_loss += loss.item() * preds_filtered.size(0)
			total_samples += preds_filtered.size(0)

			with torch.no_grad():
				prob_preds = torch.sigmoid(preds_filtered)
				valid_mask = torch.isfinite(prob_preds) & torch.isfinite(targets_filtered)
				if valid_mask.sum() > 0:
					all_preds.extend(prob_preds[valid_mask].cpu().numpy())
					all_targets.extend(targets_filtered[valid_mask].cpu().numpy())

			if self.verbose_batch:
				batch_time = time.time() - batch_start_time
				self.logger.info(
					f"[Train] Epoch {epoch_idx} | Batch {batch_idx + 1}/{len(dataloader)} | "
					f"Loss: {loss.item():.4f} | Time: {batch_time:.3f}s"
				)

		epoch_loss = total_loss / total_samples if total_samples > 0 else 0.0
		train_auc, train_acc = 0.0, 0.0
		if all_preds and all_targets:
			all_preds_np = np.array(all_preds)
			all_targets_np = np.array(all_targets)
			if not (np.isnan(all_preds_np).any() or np.isinf(all_preds_np).any()):
				try:
					train_auc = metrics.roc_auc_score(all_targets_np, all_preds_np)
					train_acc = metrics.accuracy_score(all_targets_np, [1 if p >= 0.5 else 0 for p in all_preds_np])
				except ValueError:
					pass

		return epoch_loss, train_auc, train_acc, total_samples

	def _evaluate(self, model, dataloader, use_amp, epoch_idx=None):
		model.eval()
		all_preds = []
		all_targets = []
		total_loss = 0.0
		total_samples = 0

		with torch.no_grad():
			for batch_idx, batch in enumerate(dataloader):
				batch_start_time = time.time()
				features = {k: v.to(self.device) for k, v in batch.items()}
				question = features[SeqFeatureKey.Q].to(torch.long)
				skill = features.get(SeqFeatureKey.C, torch.zeros_like(question)).to(torch.long)
				response = features[SeqFeatureKey.R].to(torch.long)
				mask = features[SeqFeatureKey.MASK].to(torch.bool)
				eval_mask = features.get(SeqFeatureKey.EVAL_MASK, mask).to(torch.bool)
				interval = features[SeqFeatureKey.T_INTERVAL].to(torch.float32)
				r_time = features[SeqFeatureKey.T_RESPONSE].to(torch.float32)

				interval = torch.nan_to_num(interval, nan=0.0)
				r_time = torch.nan_to_num(r_time, nan=0.0)

				model_name = getattr(model, "model_name", "").lower()
				cognitive_mode = getattr(model, "cognitive_mode", None)

				with self._autocast_context(use_amp):
					if model_name == "dkt":
						y_hat = model(question, response, mask, skill=skill)
						preds = y_hat[:, :-1]
						y_hat_prob = torch.sigmoid(preds)
					elif model_name in ["dkvmn", "akt", "simplekt", "deep_irt"]:
						try:
							y_hat = model(question, response, mask, interval, r_time, skill=skill)
						except TypeError:
							y_hat = model(question, response, mask, interval, r_time)
						preds = y_hat if y_hat.shape[1] != question.shape[1] else y_hat[:, :-1]
						y_hat_prob = torch.sigmoid(preds)
					elif model_name in ["gikt"] or cognitive_mode == "classic":
						y_hat = model(question, response, mask, interval, r_time)
						preds = y_hat[:, 1:]
						y_hat_prob = torch.sigmoid(preds)
					else:
						y_hat = model(question, response, mask)
						preds = y_hat[:, 1:]
						y_hat_prob = torch.sigmoid(preds)

				targets = response[:, 1:].float()
				mask_valid = mask[:, 1:]
				eval_mask_valid = eval_mask[:, 1:]
				final_mask = mask_valid & eval_mask_valid

				if final_mask.sum() > 0:
					p_logits = preds[final_mask]
					p_prob = y_hat_prob[final_mask].cpu().numpy()
					t = targets[final_mask]
					val_loss = self.criterion(p_logits, t)
					total_loss += val_loss.item() * t.size(0)
					total_samples += t.size(0)
					all_preds.extend(p_prob)
					all_targets.extend(t.cpu().numpy())

				if self.verbose_batch:
					batch_time = time.time() - batch_start_time
					self.logger.info(
						f"[Eval] Epoch {epoch_idx} | Batch {batch_idx + 1}/{len(dataloader)} | Time: {batch_time:.3f}s"
					)

		if not all_preds:
			return 0.0, 0.0, 0.0, 0

		avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
		all_targets = np.array(all_targets)
		all_preds = np.array(all_preds)
		auc = metrics.roc_auc_score(all_targets, all_preds)
		acc = metrics.accuracy_score(all_targets, [1 if p >= 0.5 else 0 for p in all_preds])
		return auc, acc, avg_loss, total_samples

	@staticmethod
	def _format_fold_records(fold_result_records, key, value_format):
		formatted = []
		for record in fold_result_records:
			value = record.get(key, "")
			if isinstance(value, (int, np.integer)):
				value_str = f"{int(value)}"
			elif isinstance(value, (float, np.floating)):
				value_str = format(float(value), value_format)
			else:
				value_str = str(value)
			formatted.append(f"F{record['fold']}:{value_str}")
		return "; ".join(formatted)

	def _append_baseline_summary(self, summary_path, summary_row):
		import csv

		summary_headers = [
			"Date",
			"Task Name",
			"Model",
			"Dataset",
			"K Fold",
			"Run Name",
			"History CSV",
			"Fold Best Epochs",
			"Fold Best Val AUCs",
			"Fold Best Val ACCs",
			"Fold Best Val LOSSes",
			"Fold Test AUCs",
			"Fold Test ACCs",
			"Fold Test LOSSes",
			"Mean Test AUC",
			"Std Test AUC",
			"Mean Test ACC",
			"Std Test ACC",
			"Mean Test LOSS",
			"Std Test LOSS",
			"Max AUC (Fold)",
			"Min AUC (Fold)",
			"Avg Epoch Train Time",
			"Avg Epoch Val Time",
			"Avg Epoch Total Time",
			"Avg Epoch Test Time",
			"Total Train Time",
			"Total Val Time",
			"Total Test Time",
			"Total Wall Time",
		]

		os.makedirs(os.path.dirname(summary_path), exist_ok=True)
		file_exists = os.path.exists(summary_path) and os.path.getsize(summary_path) > 0

		with open(summary_path, "a", newline="", encoding="utf-8") as f:
			writer = csv.DictWriter(f, fieldnames=summary_headers)
			if not file_exists:
				writer.writeheader()
			writer.writerow(summary_row)

	def cross_validate(self, dataset, test_dataset=None):
		cv_start_time = time.time()
		groups = getattr(dataset, "groups", None)

		if groups is not None:
			if self.k_fold == 0:
				k_fold = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
			else:
				k_fold = GroupKFold(n_splits=self.k_fold)
			splits = list(k_fold.split(dataset, groups=groups))
		else:
			if self.k_fold == 0:
				k_fold = ShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
			else:
				k_fold = KFold(n_splits=self.k_fold, shuffle=True, random_state=42)
			splits = list(k_fold.split(dataset))

		fold_aucs = []
		fold_result_records = []
		history_records = []

		time_now = datetime.now().strftime("%Y%m%d_%H%M%S")
		try:
			base_out_dir = self.config.path.OUTPUT_DIR
		except AttributeError:
			base_out_dir = "./output"

		run_name = f"{self.model_name}_{self.dataset_name}_{time_now}"
		task_root_dir = os.path.join(base_out_dir, self.task_name)

		model_save_path = self.kwargs.get("model_save_path") if self.save_model else None

		global_best_val_auc = float("-inf")
		global_best_fold = 0

		use_amp = self.amp_enabled and torch.cuda.is_available()
		if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "GradScaler"):
			scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
		elif hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
			scaler = torch.amp.GradScaler(enabled=use_amp)
		else:
			class DummyScaler:
				def scale(self, loss):
					return loss
				def step(self, optimizer):
					optimizer.step()
				def update(self):
					pass
			scaler = DummyScaler()

		for fold, (train_indices, val_indices) in enumerate(splits):
			self.logger.info(f"--- Fold {fold + 1}/{len(splits)} ---")

			train_set = Subset(dataset, train_indices)
			val_set = Subset(dataset, val_indices)
			train_loader = DataLoader(train_set, batch_size=self.batch_size, shuffle=True)
			val_loader = DataLoader(val_set, batch_size=self.batch_size, shuffle=False)

			model = self.model_factory_func(
				num_question=self.num_question,
				num_skill=self.num_skill,
				device=self.device,
				config=self.config,
				**self.kwargs,
			)
			wd = float(self.kwargs.get("weight_decay", 1e-5))
			optimizer = optim.Adam(model.parameters(), lr=float(self.learning_rate), weight_decay=wd)

			best_val_auc = 0.0
			best_val_acc = 0.0
			best_val_loss = float("inf")
			best_epoch = 0
			patience_counter = 0
			best_state_dict_cpu = None
			fold_train_time_sec = 0.0
			fold_val_time_sec = 0.0
			fold_test_time_sec = 0.0
			epochs_run = 0
			best_fold_test_auc = 0.0
			best_fold_test_acc = 0.0
			best_fold_test_loss = 0.0

			for epoch in range(self.epochs):
				train_start_time = time.time()
				train_loss, train_auc, train_acc, train_samples = self._train_epoch(
					model,
					train_loader,
					optimizer,
					scaler,
					use_amp,
					epoch_idx=epoch + 1,
				)
				train_time_sec = time.time() - train_start_time

				val_start_time = time.time()
				val_auc, val_acc, val_loss, val_samples = self._evaluate(
					model,
					val_loader,
					use_amp,
					epoch_idx=epoch + 1,
				)
				val_time_sec = time.time() - val_start_time
				epoch_time_sec = train_time_sec + val_time_sec

				fold_train_time_sec += train_time_sec
				fold_val_time_sec += val_time_sec
				epochs_run += 1

				current_lr = optimizer.param_groups[0]["lr"]
				is_best_epoch = False

				self.logger.info(
					f"Epoch {epoch + 1:02d} | Train Loss: {train_loss:.4f} | Train AUC: {train_auc:.4f} | "
					f"Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f} | "
					f"train: {train_time_sec:.2f}s | val: {val_time_sec:.2f}s | total: {epoch_time_sec:.2f}s"
				)

				if val_auc > best_val_auc:
					best_val_auc = val_auc
					best_val_acc = val_acc
					best_val_loss = val_loss
					best_epoch = epoch + 1
					is_best_epoch = True
					patience_counter = 0
					try:
						with torch.no_grad():
							best_state_dict_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
					except Exception as e:
						self.logger.warning(f"Failed to snapshot best state_dict to CPU: {e}")
					if self.save_model and model_save_path and val_auc > global_best_val_auc:
						global_best_val_auc = val_auc
						global_best_fold = fold + 1
						torch.save(model.state_dict(), model_save_path)
				else:
					patience_counter += 1

				history_records.append({
					"fold": fold + 1,
					"epoch": epoch + 1,
					"train_loss": train_loss,
					"train_auc": train_auc,
					"train_acc": train_acc,
					"val_loss": val_loss,
					"val_auc": val_auc,
					"val_acc": val_acc,
					"train_time_sec": train_time_sec,
					"val_time_sec": val_time_sec,
					"epoch_time_sec": epoch_time_sec,
					"train_samples": train_samples,
					"val_samples": val_samples,
					"learning_rate": current_lr,
					"is_best_epoch": is_best_epoch,
				})

				if is_best_epoch:
					for prev_idx in range(len(history_records) - 2, -1, -1):
						if history_records[prev_idx]["fold"] != (fold + 1):
							break
						if history_records[prev_idx].get("is_best_epoch", False):
							history_records[prev_idx]["is_best_epoch"] = False

				if patience_counter >= self.patience:
					self.logger.info(f"Early stopping triggered at epoch {epoch + 1}")
					break

			if test_dataset is not None:
				if best_state_dict_cpu is not None:
					self.logger.info(f"Loading best model for fold {fold + 1} test evaluation (CPU snapshot)...")
					try:
						model.load_state_dict(best_state_dict_cpu)
					except Exception as e:
						self.logger.error(f"Failed to load in-memory best state_dict: {e}")
				elif self.save_model:
					best_model_candidates = []
					if model_save_path:
						best_model_candidates.append(model_save_path)
					loaded_from_disk = False
					for best_model_path in best_model_candidates:
						if best_model_path and os.path.exists(best_model_path):
							self.logger.info(
								f"Loading best model for fold {fold + 1} test evaluation (disk): {best_model_path}"
							)
							try:
								state_dict = torch.load(best_model_path, map_location=self.device)
								if isinstance(state_dict, torch.nn.Module):
									model = state_dict
								else:
									model.load_state_dict(state_dict)
								loaded_from_disk = True
								break
							except Exception as e:
								self.logger.error(f"Failed to load best model from disk ({best_model_path}): {e}")
					if not loaded_from_disk:
						self.logger.warning(f"Fold {fold + 1} has no available checkpoint for fallback loading.")

				gc.collect()
				if torch.cuda.is_available():
					torch.cuda.empty_cache()

				test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
				test_start_time = time.time()
				test_auc, test_acc, test_loss, _ = self._evaluate(model, test_loader, use_amp)
				fold_test_time_sec = time.time() - test_start_time
				best_fold_test_auc = test_auc
				best_fold_test_acc = test_acc
				best_fold_test_loss = test_loss
				self.logger.info(
					f"Fold {fold + 1} Test ACC: {test_acc:.4f} | Test AUC: {test_auc:.4f} | "
					f"Test Loss: {test_loss:.4f} | Test Time: {fold_test_time_sec:.2f}s\n"
				)

			fold_aucs.append(best_val_auc)
			fold_result_records.append({
				"fold": fold + 1,
				"best_epoch": best_epoch,
				"best_val_auc": best_val_auc,
				"best_val_acc": best_val_acc,
				"best_val_loss": best_val_loss,
				"test_auc": best_fold_test_auc,
				"test_acc": best_fold_test_acc,
				"test_loss": best_fold_test_loss,
				"fold_train_time_sec": fold_train_time_sec,
				"fold_val_time_sec": fold_val_time_sec,
				"fold_test_time_sec": fold_test_time_sec,
				"epochs_run": epochs_run,
			})

		history_csv_path = ""
		try:
			import pandas as pd

			df_history = pd.DataFrame(history_records)
			chart_data_dir = os.path.join(task_root_dir, "chart_data")
			chart_img_dir = os.path.join(task_root_dir, "chart")
			os.makedirs(chart_data_dir, exist_ok=True)
			os.makedirs(chart_img_dir, exist_ok=True)

			history_csv_path = os.path.join(chart_data_dir, f"{self.model_name}_{self.dataset_name}_history_{time_now}.csv")
			df_history.to_csv(history_csv_path, index=False)

			test_aucs = [record["test_auc"] for record in fold_result_records]
			test_accs = [record["test_acc"] for record in fold_result_records]
			test_losses = [record["test_loss"] for record in fold_result_records]
			total_train_time = sum(record["fold_train_time_sec"] for record in fold_result_records)
			total_val_time = sum(record["fold_val_time_sec"] for record in fold_result_records)
			total_test_time = sum(record["fold_test_time_sec"] for record in fold_result_records)
			total_wall_time = time.time() - cv_start_time

			avg_epoch_train_time = float(df_history["train_time_sec"].mean()) if not df_history.empty else 0.0
			avg_epoch_val_time = float(df_history["val_time_sec"].mean()) if not df_history.empty else 0.0
			avg_epoch_total_time = float(df_history["epoch_time_sec"].mean()) if not df_history.empty else 0.0
			avg_epoch_test_time = float(total_test_time / len(fold_result_records)) if fold_result_records else 0.0

			mean_test_auc = float(np.mean(test_aucs)) if test_aucs else 0.0
			std_test_auc = float(np.std(test_aucs)) if test_aucs else 0.0
			mean_test_acc = float(np.mean(test_accs)) if test_accs else 0.0
			std_test_acc = float(np.std(test_accs)) if test_accs else 0.0
			mean_test_loss = float(np.mean(test_losses)) if test_losses else 0.0
			std_test_loss = float(np.std(test_losses)) if test_losses else 0.0

			max_auc_text = ""
			min_auc_text = ""
			if test_aucs:
				max_auc_idx = int(np.argmax(test_aucs))
				min_auc_idx = int(np.argmin(test_aucs))
				max_auc_text = f"{test_aucs[max_auc_idx]:.4f} (F{fold_result_records[max_auc_idx]['fold']})"
				min_auc_text = f"{test_aucs[min_auc_idx]:.4f} (F{fold_result_records[min_auc_idx]['fold']})"

			summary_path = os.path.join(task_root_dir, "baseline_summary.csv")
			summary_row = {
				"Date": time_now,
				"Task Name": self.task_name,
				"Model": self.model_name,
				"Dataset": self.dataset_name,
				"K Fold": len(splits),
				"Run Name": run_name,
				"History CSV": history_csv_path,
				"Fold Best Epochs": self._format_fold_records(fold_result_records, "best_epoch", "d"),
				"Fold Best Val AUCs": self._format_fold_records(fold_result_records, "best_val_auc", ".4f"),
				"Fold Best Val ACCs": self._format_fold_records(fold_result_records, "best_val_acc", ".4f"),
				"Fold Best Val LOSSes": self._format_fold_records(fold_result_records, "best_val_loss", ".4f"),
				"Fold Test AUCs": self._format_fold_records(fold_result_records, "test_auc", ".4f"),
				"Fold Test ACCs": self._format_fold_records(fold_result_records, "test_acc", ".4f"),
				"Fold Test LOSSes": self._format_fold_records(fold_result_records, "test_loss", ".4f"),
				"Mean Test AUC": f"{mean_test_auc:.4f}",
				"Std Test AUC": f"{std_test_auc:.4f}",
				"Mean Test ACC": f"{mean_test_acc:.4f}",
				"Std Test ACC": f"{std_test_acc:.4f}",
				"Mean Test LOSS": f"{mean_test_loss:.4f}",
				"Std Test LOSS": f"{std_test_loss:.4f}",
				"Max AUC (Fold)": max_auc_text,
				"Min AUC (Fold)": min_auc_text,
				"Avg Epoch Train Time": f"{avg_epoch_train_time:.4f}",
				"Avg Epoch Val Time": f"{avg_epoch_val_time:.4f}",
				"Avg Epoch Total Time": f"{avg_epoch_total_time:.4f}",
				"Avg Epoch Test Time": f"{avg_epoch_test_time:.4f}",
				"Total Train Time": f"{total_train_time:.4f}",
				"Total Val Time": f"{total_val_time:.4f}",
				"Total Test Time": f"{total_test_time:.4f}",
				"Total Wall Time": f"{total_wall_time:.4f}",
			}
			self._append_baseline_summary(summary_path, summary_row)
			plot_training_history(df_history, chart_img_dir, self.model_name, self.dataset_name, time_now)

			if self.save_model and model_save_path and os.path.exists(model_save_path):
				if global_best_fold > 0 and global_best_val_auc > float("-inf"):
					self.logger.info(
						f"Global best checkpoint saved: {model_save_path} "
						f"(Fold {global_best_fold}, Best Val AUC={global_best_val_auc:.4f})"
					)
				else:
					self.logger.info(f"Global best checkpoint saved: {model_save_path}")
		except Exception as e:
			self.logger.error(f"Failed to save training history: {e}")

		return fold_aucs
