"""
Train and evaluate FA-GIKT with clear, verbose logs.
该脚本负责：数据加载、图结构构建、K-Fold/holdout 划分、训练与评估、日志与图表输出。
"""
import os
import time
from datetime import datetime
import argparse
import ast
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, ShuffleSplit, GroupKFold, GroupShuffleSplit

import torch
import contextlib
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler

from config import Config, DEVICE, COLOR_LOG_B, COLOR_LOG_Y, COLOR_LOG_G, COLOR_LOG_END
from params import HyperParameters
from util.utils import gen_gikt_graph, build_adj_list, plot_training_history
from dataset import UnifiedParquetDataset, SeqFeatureKey
from models.fa_gikt import FA_GIKT


def set_seed(seed):
    # 固定随机种子，保证实验可复现
    import random
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_parser():
    # 命令行参数定义
    parser = argparse.ArgumentParser(description="Train and Test FA-GIKT")
    parser.add_argument("--full", action="store_true", help="Use full dataset config")
    parser.add_argument("--name", type=str, default="default", help="Experiment name")
    parser.add_argument("--override", nargs="*", help="Override params, e.g. model.state_model='lstm'")
    parser.add_argument("--ablation_name", type=str, default="", help="Optional ablation name for log tag")
    parser.add_argument("--save_model", action="store_true", help="Enable model saving (override config)")
    return parser


def get_exp_config_path(is_full=False, name="default"):
    # 根据 full/name 组合实验配置路径
    return f"config/experiments/exp_{'full' if is_full else 'sample'}_{name}.toml"


def load_skill_domain_map(processed_dir, num_skill):
    # 读取技能到领域的映射（用于 PID domain 模式）
    metadata_path = os.path.join(processed_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        return None

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = f.read()

    try:
        import json
        metadata = json.loads(metadata)
    except Exception:
        return None

    map_file = metadata.get("mappings", {}).get("skill_domain_map")
    if not map_file:
        return None

    map_path = os.path.join(processed_dir, map_file)
    if not os.path.exists(map_path):
        return None

    with open(map_path, "r", encoding="utf-8") as f:
        raw = f.read()

    try:
        raw = json.loads(raw)
    except Exception:
        return None

    domain_map = [0] * num_skill
    for k, v in raw.items():
        try:
            idx = int(k)
            domain_map[idx] = int(v)
        except Exception:
            continue
    return domain_map


def parse_args():
    # 解析命令行参数
    return get_parser().parse_args()


def load_params(args):
    # 加载配置文件，并支持命令行 override
    exp_config_path = get_exp_config_path(is_full=args.full, name=args.name)
    params = HyperParameters.load(exp_config_path=exp_config_path)

    if args.override:
        for override_item in args.override:
            if "=" not in override_item:
                continue
            key_path, value_str = override_item.split("=", 1)
            try:
                parsed_value = ast.literal_eval(value_str)
            except (ValueError, SyntaxError):
                parsed_value = value_str

            parts = key_path.split(".")
            if len(parts) == 2:
                section, key = parts
                if hasattr(params, section):
                    sub_obj = getattr(params, section)
                    if hasattr(sub_obj, key):
                        setattr(sub_obj, key, parsed_value)
    if args.save_model:
        params.train.save_model = True
    return params, exp_config_path


def init_runtime(params):
    # 初始化运行时：随机种子、AMP 开关、梯度裁剪阈值
    set_seed(params.common.random_seed)
    use_amp = params.train.amp_enabled and torch.cuda.is_available()
    scaler = GradScaler(enabled=use_amp)
    gradient_clip_norm = params.train.gradient_clip_norm
    return use_amp, scaler, gradient_clip_norm


def init_logging(config, dataset_name, time_now, params, exp_config_path):
    # 初始化日志文件，并打印关键环境信息
    output_path = f"{config.path.LOG_DIR}/{time_now}_{dataset_name}{'_save_model' if params.train.save_model else ''}.log"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_file = open(output_path, "a", buffering=1)

    print(f"Using dataset: {dataset_name}, Data dir: {config.PROCESSED_DATA_DIR}\n")
    print(f"Using experiment config: {exp_config_path}\n")
    print(f"Using device: {torch.cuda.is_available() and torch.cuda.get_device_name(0) or 'cpu'}\n")

    output_file.write(str(params) + "\n")
    print(params)
    return output_file


def build_graph_and_tables(config, params):
    # 构建 Q-S 图结构相关输入（qs_table + 邻接采样）
    qs_table = torch.tensor(
        sparse.load_npz(os.path.join(config.PROCESSED_DATA_DIR, "qs_table.npz")).toarray(),
        dtype=torch.int64,
        device=DEVICE,
    )
    num_question = int(qs_table.shape[0])
    num_skill = int(qs_table.shape[1])

    q_neighbors_list, s_neighbors_list = build_adj_list(config.PROCESSED_DATA_DIR)
    q_neighbors, s_neighbors = gen_gikt_graph(
        q_neighbors_list,
        s_neighbors_list,
        params.model.size_q_neighbors,
        params.model.size_s_neighbors,
    )
    skill_domain_map = load_skill_domain_map(config.PROCESSED_DATA_DIR, num_skill)
    return qs_table, num_question, num_skill, q_neighbors, s_neighbors, skill_domain_map


def build_datasets(config, params):
    # 构造训练/验证/测试数据集
    print("Using UnifiedParquetDataset (Parquet + Metadata)")
    dataset_train_augment = UnifiedParquetDataset(
        config,
        augment=params.train.enable_data_augmentation,
        prob_mask=params.train.aug_mask_prob,
        mode="train",
    )
    dataset_train_clean = UnifiedParquetDataset(config, augment=False, mode="train")

    try:
        dataset_test = UnifiedParquetDataset(config, augment=False, mode="test")
        dataset_test_loader = DataLoader(
            dataset_test,
            batch_size=params.train.batch_size,
            num_workers=params.common.num_workers,
            pin_memory=True,
        )
        print(f"Loaded Test Set: {len(dataset_test)} samples.")
    except Exception as e:
        dataset_test = None
        dataset_test_loader = None
        print(f"Warning: Test set load failed ({e}). Skipping independent testing.")

    return dataset_train_augment, dataset_train_clean, dataset_test, dataset_test_loader


def build_splits(dataset_train_clean, params):
    # 根据 groups 与 k_fold 构造划分策略（k_fold=0 -> holdout）
    groups = dataset_train_clean.groups
    if groups is not None:
        print(f"Using Group-based split with {len(np.unique(groups))} users.")
        if params.train.k_fold == 0:
            k_fold = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=params.common.random_seed)
        else:
            k_fold = GroupKFold(n_splits=params.train.k_fold)
        splits = list(k_fold.split(dataset_train_clean, groups=groups))
    else:
        if params.train.k_fold == 0:
            k_fold = ShuffleSplit(n_splits=1, test_size=0.2, random_state=params.common.random_seed)
        else:
            k_fold = KFold(n_splits=params.train.k_fold, shuffle=True, random_state=params.common.random_seed)
        splits = list(k_fold.split(dataset_train_clean))
    return splits


def build_model(params, num_question, num_skill, q_neighbors, s_neighbors, qs_table, skill_domain_map):
    # 实例化 FA-GIKT 模型
    return FA_GIKT(
        num_question=num_question,
        num_skill=num_skill,
        q_neighbors=q_neighbors,
        s_neighbors=s_neighbors,
        qs_table=qs_table,
        agg_hops=params.model.agg_hops,
        emb_dim=params.model.emb_dim,
        dropout_linear=params.model.dropout_linear,
        dropout_gnn=params.model.dropout_gnn,
        drop_edge_rate=params.model.drop_edge_rate,
        feature_noise_scale=params.model.feature_noise_scale,
        hard_recap=params.model.hard_recap,
        rank_k=params.model.rank_k,
        state_model=params.model.state_model,
        use_pid=params.model.use_pid,
        pid_mode=params.model.pid_mode,
        pid_ema_alpha=params.model.pid_ema_alpha,
        pid_lambda=params.model.pid_lambda,
        pid_init_i=params.model.pid_init_i,
        pid_init_d=params.model.pid_init_d,
        guessing_prob_init=params.model.guessing_prob_init,
        slipping_prob_init=params.model.slipping_prob_init,
        use_4pl_irt=params.model.use_4pl_irt,
        skill_domain_map=skill_domain_map,
    ).to(DEVICE)


def run_one_epoch(model, train_loader, optimizer, scaler, use_amp, params, loss_fun, gradient_clip_norm):
    # 单个训练 epoch：前向、损失、反向、指标统计
    model.train()
    train_loss = 0.0
    train_total = 0
    train_right = 0
    all_train_targets = []
    all_train_probs = []
    train_start_time = time.time()

    for batch_idx, data in enumerate(train_loader, 1):
        optimizer.zero_grad()
        features = {k: v.to(DEVICE) for k, v in data.items()}
        x = features[SeqFeatureKey.Q].long()
        y_target = features[SeqFeatureKey.R].long()
        mask = features[SeqFeatureKey.MASK].bool()
        eval_mask = features.get(SeqFeatureKey.EVAL_MASK, mask).bool()
        interval_time = features[SeqFeatureKey.T_INTERVAL].float()
        response_time = features[SeqFeatureKey.T_RESPONSE].float()

        # AMP 只在 GPU 且开启时启用
        autocast_ctx = autocast if use_amp else contextlib.nullcontext
        with autocast_ctx():
            # 前向：模型输出 logits（后续统一用 BCEWithLogitsLoss）
            y_hat = model(x, y_target, mask, interval_time, response_time)
            y_hat = y_hat[:, 1:]
            y_target_shift = y_target[:, 1:].float()
            mask_valid = mask[:, 1:]
            eval_mask_valid = eval_mask[:, 1:]
            final_mask = mask_valid & eval_mask_valid

            y_hat_flat = torch.masked_select(y_hat, final_mask)
            y_target_flat = torch.masked_select(y_target_shift, final_mask)

            # 标签平滑（防止过拟合）
            if params.train.label_smoothing > 0:
                y_target_flat_smoothed = y_target_flat * (1.0 - params.train.label_smoothing) + 0.5 * params.train.label_smoothing
                loss = loss_fun(y_hat_flat, y_target_flat_smoothed)
            else:
                loss = loss_fun(y_hat_flat, y_target_flat)

            # 4PL-IRT 正则化项（抑制参数爆炸）
            reg_loss = 0.0
            if hasattr(model, "difficulty_bias"):
                reg_loss += params.train.reg_4pl * torch.sum(model.difficulty_bias.weight ** 2)
            if hasattr(model, "discrimination_bias"):
                reg_loss += params.train.reg_4pl * torch.sum(model.discrimination_bias.weight ** 2)
            if hasattr(model, "guessing_bias") and hasattr(model, "slipping_bias"):
                reg_loss += params.train.reg_4pl * torch.sum(model.guessing_bias.weight ** 2)
                reg_loss += params.train.reg_4pl * torch.sum(model.slipping_bias.weight ** 2)
            loss = loss + reg_loss

        # 梯度缩放 + 反向传播
        scaler.scale(loss).backward()
        # 梯度裁剪（稳定训练）
        if gradient_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        # 计算训练指标
        y_prob = torch.sigmoid(y_hat_flat)
        y_pred = torch.ge(y_prob, 0.5)

        train_loss += loss.item()
        train_right += torch.sum(torch.eq(y_target_flat, y_pred)).item()
        train_total += torch.sum(final_mask).item()

        if len(y_target_flat) > 0:
            all_train_targets.append(y_target_flat.detach().cpu().numpy())
            all_train_probs.append(y_prob.detach().cpu().numpy())

        if params.train.verbose and len(y_target_flat) > 0:
            try:
                batch_auc = roc_auc_score(y_target_flat.detach().cpu().numpy(), y_prob.detach().cpu().numpy())
            except ValueError:
                batch_auc = 0.5
            batch_acc = torch.sum(torch.eq(y_target_flat, y_pred)).item() / len(y_target_flat)
            print(f"step: {batch_idx}, loss: {loss.item():.4f}, acc: {batch_acc:.4f}, auc: {batch_auc:.4f}")

    # 聚合 epoch 指标
    train_loss = train_loss / max(1, len(train_loader))
    train_acc = train_right / train_total if train_total > 0 else 0.0
    if len(all_train_targets) > 0:
        arr_train_targets = np.concatenate(all_train_targets)
        arr_train_probs = np.concatenate(all_train_probs)
        train_auc = roc_auc_score(arr_train_targets, arr_train_probs)
    else:
        train_auc = 0.0

    train_time = time.time() - train_start_time
    return train_loss, train_acc, train_auc, train_total, train_time


def run_validation(model, val_loader, use_amp, params, loss_fun):
    # 单个验证 epoch：前向 + 指标统计
    model.eval()
    val_loss = 0.0
    val_total = 0
    val_right = 0
    all_targets = []
    all_probs = []
    val_start_time = time.time()

    with torch.no_grad():
        for val_batch_idx, data in enumerate(val_loader, 1):
            features = {k: v.to(DEVICE) for k, v in data.items()}
            x = features[SeqFeatureKey.Q].long()
            y_target = features[SeqFeatureKey.R].long()
            mask = features[SeqFeatureKey.MASK].bool()
            eval_mask = features.get(SeqFeatureKey.EVAL_MASK, mask).bool()
            interval_time = features[SeqFeatureKey.T_INTERVAL].float()
            response_time = features[SeqFeatureKey.T_RESPONSE].float()

            # AMP 只在 GPU 且开启时启用
            autocast_ctx = autocast if use_amp else contextlib.nullcontext
            with autocast_ctx():
                y_hat = model(x, y_target, mask, interval_time, response_time)

            # 跳过第一个时间步（无历史上下文）
            y_hat = y_hat[:, 1:]
            y_target_shift = y_target[:, 1:].float()
            mask_valid = mask[:, 1:]
            eval_mask_valid = eval_mask[:, 1:]
            final_mask = mask_valid & eval_mask_valid

            y_hat_flat = torch.masked_select(y_hat, final_mask)
            y_target_flat = torch.masked_select(y_target_shift, final_mask)

            # 验证损失（不做标签平滑）
            loss = loss_fun(y_hat_flat, y_target_flat)
            y_prob = torch.sigmoid(y_hat_flat)
            y_pred = torch.ge(y_prob, 0.5)

            val_loss += loss.item()
            val_right += torch.sum(torch.eq(y_target_flat, y_pred)).item()
            val_total += torch.sum(final_mask).item()

            if len(y_target_flat) > 0:
                all_targets.append(y_target_flat.detach().cpu().numpy())
                all_probs.append(y_prob.detach().cpu().numpy())

            if params.train.verbose and len(y_target_flat) > 0:
                try:
                    batch_auc = roc_auc_score(y_target_flat.cpu().detach().numpy(), y_prob.cpu().detach().numpy())
                except ValueError:
                    batch_auc = 0.5
                batch_acc = torch.sum(torch.eq(y_target_flat, y_pred)).item() / len(y_target_flat)
                print(f"step: {val_batch_idx}, loss: {loss.item():.4f}, acc: {batch_acc:.4f}, auc: {batch_auc:.4f}")

    # 聚合 epoch 指标
    val_loss = val_loss / max(1, len(val_loader))
    val_acc = val_right / val_total if val_total > 0 else 0.0
    if len(all_targets) > 0:
        arr_targets = np.concatenate(all_targets)
        arr_probs = np.concatenate(all_probs)
        val_auc = roc_auc_score(arr_targets, arr_probs)
    else:
        val_auc = 0.0

    best_val_threshold = 0.5
    best_val_f1 = 0.0
    if len(all_targets) > 0:
        try:
            from sklearn.metrics import precision_recall_curve
            precision, recall, _ = precision_recall_curve(arr_targets, arr_probs)
            f1_scores = 2 * recall * precision / (recall + precision + 1e-10)
            best_f1_idx = int(np.argmax(f1_scores)) if len(f1_scores) > 0 else 0
            best_val_f1 = f1_scores[best_f1_idx] if len(f1_scores) > 0 else 0.0

            search_thresholds = np.linspace(0.2, 0.8, 61)
            acc_scores = [np.mean(arr_targets == (arr_probs >= t)) for t in search_thresholds]
            best_acc_idx = int(np.argmax(acc_scores)) if len(acc_scores) > 0 else 0
            best_val_threshold = float(search_thresholds[best_acc_idx])
            val_acc = acc_scores[best_acc_idx] if len(acc_scores) > 0 else val_acc
        except Exception:
            pass

    val_time = time.time() - val_start_time
    return val_loss, val_acc, val_auc, val_total, val_time, best_val_threshold, best_val_f1


def run_one_fold(
    fold_idx,
    total_folds,
    train_indices,
    val_indices,
    dataset_train_augment,
    dataset_train_clean,
    dataset_test_loader,
    params,
    config,
    num_question,
    num_skill,
    q_neighbors,
    s_neighbors,
    qs_table,
    skill_domain_map,
    use_amp,
    scaler,
    gradient_clip_norm,
    loss_fun,
    output_file,
    y_label_aver,
    y_label_all,
    history_records,
):
    print("===================" + COLOR_LOG_Y + f"fold: {fold_idx} / {total_folds}" + COLOR_LOG_END + "====================")
    output_file.write(f"=================== fold: {fold_idx} / {total_folds} ====================\n")

    # 初始化模型与优化器（每折独立训练）
    model = build_model(
        params,
        num_question,
        num_skill,
        q_neighbors,
        s_neighbors,
        qs_table,
        skill_domain_map,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=params.train.lr, weight_decay=params.train.weight_decay)

    # 训练/验证子集
    train_set = Subset(dataset_train_augment, train_indices)
    val_set = Subset(dataset_train_clean, val_indices)

    # DataLoader 基本参数
    loader_kwargs = {
        "batch_size": params.train.batch_size,
        "num_workers": params.common.num_workers,
        "pin_memory": True,
    }
    if params.common.num_workers > 0 and DEVICE.type != "cpu":
        loader_kwargs["prefetch_factor"] = params.train.prefetch_factor

    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    # 早停监控
    best_fold_val_auc = 0.0
    best_fold_val_acc = 0.0
    best_fold_val_loss = float("inf")
    best_fold_epoch = 0
    best_fold_threshold = 0.5
    best_fold_f1 = 0.0
    best_state_dict = None
    patience_counter = 0
    fold_train_time_sec = 0.0
    fold_val_time_sec = 0.0
    fold_test_time_sec = 0.0
    fold_epochs_run = 0

    for epoch in range(params.train.epochs):
        print("===================" + COLOR_LOG_Y + f"Epoch: {epoch + 1}" + COLOR_LOG_END + "====================")
        print("-------------------training------------------")

        # 训练一个 epoch
        train_loss, train_acc, train_auc, train_total, train_time = run_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            use_amp,
            params,
            loss_fun,
            gradient_clip_norm,
        )

        print("-------------------validate------------------")
        # 验证一个 epoch
        val_loss, val_acc, val_auc, val_total, val_time, best_val_threshold, best_val_f1 = run_validation(
            model,
            val_loader,
            use_amp,
            params,
            loss_fun,
        )

        fold_train_time_sec += train_time
        fold_val_time_sec += val_time
        fold_epochs_run += 1

        print(COLOR_LOG_B + f"training: loss: {train_loss:.4f}, acc: {train_acc:.4f}, auc: {train_auc:.4f} | samples: {train_total}" + COLOR_LOG_END)
        print(COLOR_LOG_B + f"validate: loss: {val_loss:.4f}, acc: {val_acc:.4f}, auc: {val_auc:.4f}, f1: {best_val_f1:.4f}, thresh: {best_val_threshold:.2f} | samples: {val_total}" + COLOR_LOG_END)
        print(COLOR_LOG_B + f"train time: {train_time:.2f}s | batches: {len(train_loader)}" + COLOR_LOG_END)
        print(COLOR_LOG_B + f"validate time: {val_time:.2f}s | batches: {len(val_loader)}" + COLOR_LOG_END)

        output_file.write(f"Epoch {epoch + 1} | training: loss: {train_loss:.4f}, acc: {train_acc:.4f}, auc: {train_auc:.4f} | samples: {train_total}\n")
        output_file.write(f"          | validate: loss: {val_loss:.4f}, acc: {val_acc:.4f}, auc: {val_auc:.4f}, f1: {best_val_f1:.4f}, thresh: {best_val_threshold:.2f} | samples: {val_total}\n")
        output_file.write(f"          | train time: {train_time:.2f}s | val time: {val_time:.2f}s\n")

        # 保存每个 epoch 的历史记录（用于绘图）
        history_records.append({
            "fold": fold_idx,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_auc": train_auc,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_auc": val_auc,
            "val_acc": val_acc,
            "time_sec": train_time + val_time,
        })

        y_label_aver[0][epoch] += val_loss
        y_label_aver[1][epoch] += val_acc
        y_label_aver[2][epoch] += val_auc

        idx = (fold_idx - 1) * params.train.epochs + epoch
        if idx < y_label_all.shape[1]:
            y_label_all[0][idx] = val_loss
            y_label_all[1][idx] = val_acc
            y_label_all[2][idx] = val_auc

        # 早停逻辑
        if val_auc > best_fold_val_auc:
            improvement = val_auc - best_fold_val_auc
            best_fold_val_auc = val_auc
            best_fold_val_acc = val_acc
            best_fold_val_loss = val_loss
            best_fold_epoch = epoch + 1
            best_fold_threshold = best_val_threshold
            best_fold_f1 = best_val_f1
            patience_counter = 0
            try:
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            except Exception as e:
                print(f"Warning: failed to snapshot best state_dict: {e}")
            if params.train.verbose:
                print(COLOR_LOG_G + f"New best val AUC: {best_fold_val_auc:.4f} (+{improvement:.4f})" + COLOR_LOG_END)
        else:
            patience_counter += 1
            if params.train.verbose:
                print(COLOR_LOG_Y + f"Val AUC not improved (patience: {patience_counter}/{params.train.patience})" + COLOR_LOG_END)
            if params.train.patience > 0 and patience_counter >= params.train.patience:
                if params.train.verbose:
                    print(COLOR_LOG_Y + f"Early stopping at epoch {epoch + 1} (best AUC: {best_fold_val_auc:.4f})" + COLOR_LOG_END)
                break

    # 使用独立 test 集做评估（若存在）
    best_fold_test_auc = 0.0
    best_fold_test_acc = 0.0
    best_fold_test_loss = 0.0
    if dataset_test_loader is not None:
        test_targets = []
        test_probs = []
        test_loss_sum = 0.0
        test_steps = 0
        test_correct = 0
        test_total = 0
        test_start_time = time.time()
        with torch.no_grad():
            for data in dataset_test_loader:
                features = {k: v.to(DEVICE) for k, v in data.items()}
                x = features[SeqFeatureKey.Q].long()
                y_target = features[SeqFeatureKey.R].long()
                mask = features[SeqFeatureKey.MASK].bool()
                eval_mask = features.get(SeqFeatureKey.EVAL_MASK, mask).bool()
                interval_time = features[SeqFeatureKey.T_INTERVAL].float()
                response_time = features[SeqFeatureKey.T_RESPONSE].float()

                autocast_ctx = autocast if use_amp else contextlib.nullcontext
                with autocast_ctx():
                    y_hat = model(x, y_target, mask, interval_time, response_time)

                y_hat = y_hat[:, 1:]
                y_target_shift = y_target[:, 1:].float()
                mask_valid = mask[:, 1:]
                eval_mask_valid = eval_mask[:, 1:]
                final_mask = mask_valid & eval_mask_valid
                y_hat_flat = torch.masked_select(y_hat, final_mask)
                y_target_flat = torch.masked_select(y_target_shift, final_mask)
                if len(y_target_flat) == 0:
                    continue
                test_loss_sum += loss_fun(y_hat_flat, y_target_flat).item()
                test_steps += 1
                y_prob = torch.sigmoid(y_hat_flat)
                y_pred = torch.ge(y_prob, 0.5)
                test_correct += torch.sum(torch.eq(y_target_flat, y_pred)).item()
                test_total += len(y_target_flat)

                if len(y_target_flat) > 0:
                    test_targets.extend(y_target_flat.detach().cpu().numpy())
                    test_probs.extend(y_prob.detach().cpu().numpy())

        if len(test_targets) > 0:
            best_fold_test_auc = roc_auc_score(test_targets, test_probs)
        if test_steps > 0:
            best_fold_test_loss = test_loss_sum / test_steps
        if test_total > 0:
            best_fold_test_acc = test_correct / test_total
        fold_test_time_sec = time.time() - test_start_time

    print("\n" + "=" * 70)
    print(COLOR_LOG_G + f"Fold {fold_idx} done | Best val AUC: {best_fold_val_auc:.4f}" + COLOR_LOG_END)
    print("=" * 70 + "\n")

    return {
        "fold": fold_idx,
        "best_val_auc": best_fold_val_auc,
        "best_val_acc": best_fold_val_acc,
        "best_val_loss": best_fold_val_loss,
        "best_epoch": best_fold_epoch,
        "best_threshold": best_fold_threshold,
        "best_f1": best_fold_f1,
        "test_auc": best_fold_test_auc,
        "test_acc": best_fold_test_acc,
        "test_loss": best_fold_test_loss,
        "fold_train_time_sec": fold_train_time_sec,
        "fold_val_time_sec": fold_val_time_sec,
        "fold_test_time_sec": fold_test_time_sec,
        "epochs_run": fold_epochs_run,
        "best_state_dict": best_state_dict,
    }


def save_epoch_arrays(y_label_all, y_label_aver, chart_dir, time_now):
    # 保存每折/平均的 epoch 指标曲线到 CSV
    os.makedirs(chart_dir, exist_ok=True)
    columns = ["loss", "acc", "auc"]
    df_all = pd.DataFrame(y_label_all.T, columns=columns)
    df_aver = pd.DataFrame(y_label_aver.T, columns=columns)
    df_all.to_csv(f"{chart_dir}/{time_now}_all.csv", index=False)
    df_aver.to_csv(f"{chart_dir}/{time_now}_aver.csv", index=False)


def save_history(history_records, chart_dir, time_now, dataset_name):
    # 汇总历史记录并绘图
    if not history_records:
        return
    df_history = pd.DataFrame(history_records)
    img_path = plot_training_history(
        df_history,
        save_dir=chart_dir,
        model_name="fa_gikt",
        dataset_name=dataset_name,
        timestamp=time_now,
    )
    if img_path:
        print(f"Training curves saved to {img_path}")


def write_ablation_summary(
    args,
    config,
    time_now,
    time_str,
    dataset_name,
    splits,
    fold_results_test_auc,
    fold_results_test_acc,
    fold_results_test_loss,
    fold_result_records,
    total_train_time_sec,
    total_val_time_sec,
    total_test_time_sec,
    total_duration,
):
    ablation_dir = os.path.join(config.path.OUTPUT_DIR, "run_ablation")
    os.makedirs(ablation_dir, exist_ok=True)
    csv_path = os.path.join(ablation_dir, "ablation_summary.csv")
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0

    mean_auc = np.mean(fold_results_test_auc) if fold_results_test_auc else 0.0
    std_auc = np.std(fold_results_test_auc) if fold_results_test_auc else 0.0
    mean_acc = np.mean(fold_results_test_acc) if fold_results_test_acc else 0.0
    std_acc = np.std(fold_results_test_acc) if fold_results_test_acc else 0.0
    mean_loss = np.mean(fold_results_test_loss) if fold_results_test_loss else 0.0
    std_loss = np.std(fold_results_test_loss) if fold_results_test_loss else 0.0

    avg_epoch_train_time = float(np.mean([r["fold_train_time_sec"] / max(1, r["epochs_run"]) for r in fold_result_records])) if fold_result_records else 0.0
    avg_epoch_val_time = float(np.mean([r["fold_val_time_sec"] / max(1, r["epochs_run"]) for r in fold_result_records])) if fold_result_records else 0.0
    avg_epoch_total_time = avg_epoch_train_time + avg_epoch_val_time
    avg_epoch_test_time = float(np.mean([r["fold_test_time_sec"] for r in fold_result_records])) if fold_result_records else 0.0

    max_auc_idx = int(np.argmax(fold_results_test_auc)) if fold_results_test_auc else 0
    min_auc_idx = int(np.argmin(fold_results_test_auc)) if fold_results_test_auc else 0

    fold_best_epochs = "; ".join([f"F{r['fold']}:{r['best_epoch']}" for r in fold_result_records])
    fold_best_val_aucs = "; ".join([f"F{r['fold']}:{r['best_val_auc']:.4f}" for r in fold_result_records])
    fold_best_val_accs = "; ".join([f"F{r['fold']}:{r['best_val_acc']:.4f}" for r in fold_result_records])
    fold_best_val_losses = "; ".join([f"F{r['fold']}:{r['best_val_loss']:.4f}" for r in fold_result_records])
    fold_best_thresholds = "; ".join([f"F{r['fold']}:{r['best_threshold']:.2f}" for r in fold_result_records])
    fold_test_aucs = "; ".join([f"F{r['fold']}:{r['test_auc']:.4f}" for r in fold_result_records])
    fold_test_accs = "; ".join([f"F{r['fold']}:{r['test_acc']:.4f}" for r in fold_result_records])
    fold_test_losses = "; ".join([f"F{r['fold']}:{r['test_loss']:.4f}" for r in fold_result_records])

    headers = [
        "Ablation Group", "Date", "Dataset", "K Fold",
        "Fold Best Epochs", "Fold Best Val AUCs", "Fold Best Val ACCs", "Fold Best Val LOSSes", "Fold Best Thresholds",
        "Fold Test AUCs", "Fold Test ACCs", "Fold Test LOSSes",
        "Mean Test AUC", "Std Test AUC", "Mean Test ACC", "Std Test ACC", "Mean Test LOSS", "Std Test LOSS",
        "Max AUC (Fold)", "Min AUC (Fold)",
        "Avg Epoch Train Time", "Avg Epoch Val Time", "Avg Epoch Total Time", "Avg Epoch Test Time",
        "Total Train Time", "Total Val Time", "Total Test Time", "Total Wall Time",
        "Time", "experiments_name",
    ]

    row = [
        args.ablation_name,
        time_now,
        dataset_name,
        len(splits),
        fold_best_epochs,
        fold_best_val_aucs,
        fold_best_val_accs,
        fold_best_val_losses,
        fold_best_thresholds,
        fold_test_aucs,
        fold_test_accs,
        fold_test_losses,
        f"{mean_auc:.4f}",
        f"{std_auc:.4f}",
        f"{mean_acc:.4f}",
        f"{std_acc:.4f}",
        f"{mean_loss:.4f}",
        f"{std_loss:.4f}",
        f"{fold_results_test_auc[max_auc_idx]:.4f} (F{max_auc_idx+1})" if fold_results_test_auc else "0.0000 (F1)",
        f"{fold_results_test_auc[min_auc_idx]:.4f} (F{min_auc_idx+1})" if fold_results_test_auc else "0.0000 (F1)",
        f"{avg_epoch_train_time:.4f}",
        f"{avg_epoch_val_time:.4f}",
        f"{avg_epoch_total_time:.4f}",
        f"{avg_epoch_test_time:.4f}",
        f"{total_train_time_sec:.4f}",
        f"{total_val_time_sec:.4f}",
        f"{total_test_time_sec:.4f}",
        f"{total_duration:.4f}",
        time_str,
        args.name,
    ]

    import csv
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow(row)
    print(COLOR_LOG_Y + f"Ablation summary appended to {csv_path}" + COLOR_LOG_END)


def run_training(args):
    # 训练主流程：加载配置 -> 数据准备 -> 分折训练 -> 输出汇总
    from datetime import timedelta, timezone

    beijing_time = datetime.now(timezone(timedelta(hours=8)))
    time_now = beijing_time.strftime("%Y%m%d_%H%M%S")

    # 加载配置与运行时环境
    params, exp_config_path = load_params(args)
    use_amp, scaler, gradient_clip_norm = init_runtime(params)

    dataset_name = params.train.dataset_name
    config = Config(dataset_name=dataset_name)
    # 初始化日志输出
    output_file = init_logging(config, dataset_name, time_now, params, exp_config_path)

    # 图结构与邻接采样
    qs_table, num_question, num_skill, q_neighbors, s_neighbors, skill_domain_map = build_graph_and_tables(config, params)
    # 数据集准备
    dataset_train_augment, dataset_train_clean, _, dataset_test_loader = build_datasets(config, params)
    # 划分策略
    splits = build_splits(dataset_train_clean, params)

    # 统一使用 logits 损失
    loss_fun = torch.nn.BCEWithLogitsLoss().to(DEVICE)
    total_start_time = time.time()
    fold_results_test_auc = []
    fold_results_test_acc = []
    fold_results_test_loss = []
    fold_result_records = []
    total_train_time_sec = 0.0
    total_val_time_sec = 0.0
    total_test_time_sec = 0.0
    global_best_val_auc = float("-inf")
    global_best_state_dict = None

    y_label_aver = np.zeros([3, params.train.epochs])
    y_label_all = np.zeros([3, params.train.epochs * len(splits)])
    history_records = []

    # 外层：多折训练
    for fold_idx, (train_indices, val_indices) in enumerate(splits, start=1):
        fold_result = run_one_fold(
            fold_idx,
            len(splits),
            train_indices,
            val_indices,
            dataset_train_augment,
            dataset_train_clean,
            dataset_test_loader,
            params,
            config,
            num_question,
            num_skill,
            q_neighbors,
            s_neighbors,
            qs_table,
            skill_domain_map,
            use_amp,
            scaler,
            gradient_clip_norm,
            loss_fun,
            output_file,
            y_label_aver,
            y_label_all,
            history_records,
        )
        best_state_dict = fold_result.pop("best_state_dict", None)
        fold_results_test_auc.append(fold_result["test_auc"])
        fold_results_test_acc.append(fold_result["test_acc"])
        fold_results_test_loss.append(fold_result["test_loss"])
        fold_result_records.append(fold_result)
        total_train_time_sec += fold_result["fold_train_time_sec"]
        total_val_time_sec += fold_result["fold_val_time_sec"]
        total_test_time_sec += fold_result["fold_test_time_sec"]
        if params.train.save_model and best_state_dict is not None:
            if fold_result["best_val_auc"] > global_best_val_auc:
                global_best_val_auc = fold_result["best_val_auc"]
                global_best_state_dict = best_state_dict

    print("\n" + "=" * 70)
    print(COLOR_LOG_G + "Cross-validation done" + COLOR_LOG_END)
    print("=" * 70)
    print(f"Fold test AUC: {[f'{auc:.4f}' for auc in fold_results_test_auc]}")
    print(f"Fold test ACC: {[f'{acc:.4f}' for acc in fold_results_test_acc]}")
    print(f"Fold test LOSS: {[f'{loss:.4f}' for loss in fold_results_test_loss]}")
    if fold_results_test_auc:
        print(f"Mean AUC (Test): {np.mean(fold_results_test_auc):.4f} +- {np.std(fold_results_test_auc):.4f}")
        print(f"Mean ACC (Test): {np.mean(fold_results_test_acc):.4f} +- {np.std(fold_results_test_acc):.4f}")
        print(f"Mean LOSS (Test): {np.mean(fold_results_test_loss):.4f} +- {np.std(fold_results_test_loss):.4f}")
        print(f"Best AUC: {np.max(fold_results_test_auc):.4f}")
        print(f"Worst AUC: {np.min(fold_results_test_auc):.4f}")
    print("=" * 70 + "\n")

    output_file.write(f"CV Mean AUC (Test): {np.mean(fold_results_test_auc) if fold_results_test_auc else 0.0:.4f}\n")
    output_file.write(f"CV Mean ACC (Test): {np.mean(fold_results_test_acc) if fold_results_test_acc else 0.0:.4f}\n")
    output_file.write(f"CV Mean LOSS (Test): {np.mean(fold_results_test_loss) if fold_results_test_loss else 0.0:.4f}\n")

    # 计算平均曲线
    if len(splits) > 0:
        y_label_aver /= len(splits)

    # 保存 CSV 与绘图
    save_epoch_arrays(y_label_all, y_label_aver, config.path.CHART_DIR, time_now)
    save_history(history_records, config.path.CHART_DIR, time_now, dataset_name)

    if params.train.save_model and global_best_state_dict is not None:
        model_dir = os.path.join(config.path.MODEL_DIR, "fa_gikt", dataset_name)
        if args.ablation_name:
            model_dir = os.path.join(model_dir, "ablation", args.ablation_name)
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"fagikt_{dataset_name}_best.pt")
        torch.save(global_best_state_dict, model_path)
        print(f"Global best model saved to {model_path}")


    total_end_time = time.time()
    total_duration = total_end_time - total_start_time
    total_hours = int(total_duration // 3600)
    total_minutes = int((total_duration % 3600) // 60)
    total_seconds = int(total_duration % 60)
    time_str = f"{total_hours}h {total_minutes}min {total_seconds}s"
    print(f"Total training time: {time_str}")
    output_file.write(f"Total training time: {time_str}\n")

    # 消融实验结果汇总（放在总时长统计之后）
    if args.ablation_name:
        write_ablation_summary(
            args,
            config,
            time_now,
            time_str,
            dataset_name,
            splits,
            fold_results_test_auc,
            fold_results_test_acc,
            fold_results_test_loss,
            fold_result_records,
            total_train_time_sec,
            total_val_time_sec,
            total_test_time_sec,
            total_duration,
        )
    output_file.close()


def main():
    # 程序入口
    args = parse_args()
    run_training(args)

# python run_train_test.py
# python run_train_test.py --full
if __name__ == "__main__":
    main()
