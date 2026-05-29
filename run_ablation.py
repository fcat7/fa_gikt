import os
import json
import subprocess
import argparse
from datetime import datetime

BASE_CONFIG_NAME = "default"
CHECKPOINT_FILE = "ablation_checkpoint.json"

# Experiment name -> override list
ABLATION_TARGETS = {
	"A_Full_Model": [],
	"B_Remove_PID": [
		"model.use_pid=False",
	],
	"C_Remove_Cognitive": [
		"model.state_model='lstm'",
	],
	"D_Remove_IRT": [
		"model.use_4pl_irt=False",
	],
	"E_Remove_PID_Cognitive": [
		"model.use_pid=False",
		"model.state_model='lstm'",
	],
	"F_Remove_PID_IRT": [
		"model.use_pid=False",
		"model.use_4pl_irt=False",
	],
	"G_Remove_Cognitive_IRT": [
		"model.state_model='lstm'",
		"model.use_4pl_irt=False",
	],
}


def ensure_csv_initialized(csv_path, headers):
	if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
		return
	os.makedirs(os.path.dirname(csv_path), exist_ok=True)
	import csv
	with open(csv_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(headers)


def load_checkpoint(resume, reset):
	if reset and os.path.exists(CHECKPOINT_FILE):
		os.remove(CHECKPOINT_FILE)
	if resume and os.path.exists(CHECKPOINT_FILE):
		try:
			with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
				return json.load(f)
		except Exception:
			return []
	return []


def build_command(args, exp_name, override_args):
	cmd = ["python", "run_train_test.py", "--name", BASE_CONFIG_NAME]
	if args.full:
		cmd.append("--full")
	cmd.extend(["--ablation_name", exp_name])
	if args.save_model:
		cmd.append("--save_model")

	final_overrides = list(override_args)
	if args.nolog:
		final_overrides.append("train.verbose=False")
	if args.dataset_name:
		final_overrides.append(f"train.dataset_name={args.dataset_name}")
	if args.epochs:
		final_overrides.append(f"train.epochs={args.epochs}")
	if args.patience:
		final_overrides.append(f"train.patience={args.patience}")

	if final_overrides:
		cmd.append("--override")
		cmd.extend(final_overrides)
	return cmd


def summarize_results(csv_path, tail_count):
	if not os.path.exists(csv_path):
		print("No ablation summary found.")
		return
	try:
		import pandas as pd
		if os.path.getsize(csv_path) <= 10:
			print("Ablation summary is empty.")
			return
		df = pd.read_csv(csv_path)
		if df.empty:
			print("Ablation summary has headers only.")
			return
		show_n = min(tail_count, len(df))
		print(df.tail(show_n).to_markdown(index=False))
	except Exception as e:
		print(f"Failed to read summary: {e}")
		print(f"Summary path: {csv_path}")


def main():
	parser = argparse.ArgumentParser(description="FA-GIKT ablation runner")
	parser.add_argument("--full", action="store_true", help="Use full dataset config")
	parser.add_argument("--nolog", action="store_true", help="Disable verbose logs")
	parser.add_argument("--dataset_name", type=str, help="Override train.dataset_name")
	parser.add_argument("--epochs", type=int, help="Override train.epochs")
	parser.add_argument("--patience", type=int, help="Override train.patience")
	parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
	parser.add_argument("--reset", action="store_true", help="Reset checkpoint")
	parser.add_argument("--save_model", action="store_true", help="Enable model saving (override config)")
	args = parser.parse_args()

	completed = load_checkpoint(args.resume, args.reset)
	if completed:
		print(f"Resuming, completed: {completed}")

	csv_path = os.path.join("output", "run_ablation", "ablation_summary.csv")
	csv_headers = [
		"Ablation Group", "Date", "Dataset", "K Fold",
		"Fold Best Epochs", "Fold Best Val AUCs", "Fold Best Val ACCs", "Fold Best Val LOSSes", "Fold Best Thresholds",
		"Fold Test AUCs", "Fold Test ACCs", "Fold Test LOSSes",
		"Mean Test AUC", "Std Test AUC", "Mean Test ACC", "Std Test ACC", "Mean Test LOSS", "Std Test LOSS",
		"Max AUC (Fold)", "Min AUC (Fold)",
		"Avg Epoch Train Time", "Avg Epoch Val Time", "Avg Epoch Total Time", "Avg Epoch Test Time",
		"Total Train Time", "Total Val Time", "Total Test Time", "Total Wall Time",
		"Time", "experiments_name",
	]
	ensure_csv_initialized(csv_path, csv_headers)

	print(f"Start ablations, total={len(ABLATION_TARGETS)}")
	for exp_name, override_args in ABLATION_TARGETS.items():
		if exp_name in completed:
			print(f"Skip completed: {exp_name}")
			continue
		print("=" * 80)
		print(f"Running: {exp_name}")
		print("=" * 80)

		cmd = build_command(args, exp_name, override_args)
		print("Command:", " ".join(cmd))
		try:
			subprocess.run(cmd, check=True)
			completed.append(exp_name)
			with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
				json.dump(completed, f, ensure_ascii=False, indent=2)
		except subprocess.CalledProcessError as e:
			print(f"Failed: {exp_name}, exit code={e.returncode}")
			print("Use --resume to continue.")
			break

	if len(completed) == len(ABLATION_TARGETS) and os.path.exists(CHECKPOINT_FILE):
		os.remove(CHECKPOINT_FILE)
		print("All done, checkpoint cleared.")

	print("\nSummary tail:")
	summarize_results(csv_path, tail_count=min(len(ABLATION_TARGETS), 10))


if __name__ == "__main__":
	main()
