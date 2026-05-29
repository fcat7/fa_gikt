"""
Utility helpers for FA-GIKT.
"""
import os
import numpy as np
from scipy import sparse


def build_adj_list(data_dir):
    """
    Build question-skill neighbor lists from qs_table.npz.
    """
    qs_table = sparse.load_npz(os.path.join(data_dir, "qs_table.npz")).toarray()
    num_question = qs_table.shape[0]
    num_skill = qs_table.shape[1]
    q_neighbors_list = [[] for _ in range(num_question)]
    s_neighbors_list = [[] for _ in range(num_skill)]
    for q_id in range(num_question):
        s_ids = np.reshape(np.argwhere(qs_table[q_id] > 0), [-1]).tolist()
        q_neighbors_list[q_id] += s_ids
        for s_id in s_ids:
            s_neighbors_list[s_id].append(q_id)
    return q_neighbors_list, s_neighbors_list


def gen_gikt_graph(q_neighbors_list, s_neighbors_list, q_neighbor_size=4, s_neighbor_size=10):
    """
    Sample fixed-size neighbors for questions and skills.
    """
    num_question = len(q_neighbors_list)
    num_skill = len(s_neighbors_list)
    q_neighbors = np.zeros([num_question, q_neighbor_size], dtype=np.int32)
    s_neighbors = np.zeros([num_skill, s_neighbor_size], dtype=np.int32)

    for i, neighbors in enumerate(q_neighbors_list):
        if len(neighbors) == 0:
            continue
        if len(neighbors) >= q_neighbor_size:
            q_neighbors[i] = np.random.choice(neighbors, q_neighbor_size, replace=False)
        else:
            q_neighbors[i] = np.random.choice(neighbors, q_neighbor_size, replace=True)

    for i, neighbors in enumerate(s_neighbors_list):
        if len(neighbors) == 0:
            continue
        if len(neighbors) >= s_neighbor_size:
            s_neighbors[i] = np.random.choice(neighbors, s_neighbor_size, replace=False)
        else:
            s_neighbors[i] = np.random.choice(neighbors, s_neighbor_size, replace=True)

    return q_neighbors, s_neighbors


def plot_training_history(df, save_dir, model_name, dataset_name, timestamp):
    """
    Plot training history curves (loss/auc/acc) with mean and CI if available.
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        os.makedirs(save_dir, exist_ok=True)

        sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
        color_train = "#4DBBD5"
        color_val = "#E64B35"

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        sns.lineplot(
            data=df,
            x="epoch",
            y="train_loss",
            label="Train Loss",
            color=color_train,
            ax=axes[0],
            errorbar="ci",
            n_boot=100,
        )
        sns.lineplot(
            data=df,
            x="epoch",
            y="val_loss",
            label="Val Loss",
            color=color_val,
            ax=axes[0],
            errorbar="ci",
            n_boot=100,
        )
        axes[0].set_title("Loss Curve (Mean & CI)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        sns.lineplot(
            data=df,
            x="epoch",
            y="train_auc",
            label="Train AUC",
            color=color_train,
            ax=axes[1],
            errorbar="ci",
            n_boot=100,
        )
        sns.lineplot(
            data=df,
            x="epoch",
            y="val_auc",
            label="Val AUC",
            color=color_val,
            ax=axes[1],
            errorbar="ci",
            n_boot=100,
        )
        axes[1].set_title("AUC Curve (Mean & CI)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("AUC")
        axes[1].legend()

        sns.lineplot(
            data=df,
            x="epoch",
            y="train_acc",
            label="Train ACC",
            color=color_train,
            ax=axes[2],
            errorbar="ci",
            n_boot=100,
        )
        sns.lineplot(
            data=df,
            x="epoch",
            y="val_acc",
            label="Val ACC",
            color=color_val,
            ax=axes[2],
            errorbar="ci",
            n_boot=100,
        )
        axes[2].set_title("Accuracy Curve (Mean & CI)")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Accuracy")
        axes[2].legend()

        plt.tight_layout()
        img_path = os.path.join(save_dir, f"{model_name}_{dataset_name}_metrics_{timestamp}.png")
        plt.savefig(img_path, dpi=300, bbox_inches="tight")
        plt.close()
        return img_path
    except ModuleNotFoundError:
        return None
    except Exception:
        return None
