import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class SeqFeatureKey:
    """
    Unified sequence feature keys.
    """
    Q = "q_seq"
    C = "c_seq"
    R = "r_seq"
    MASK = "mask"
    EVAL_MASK = "eval_mask"
    T_INTERVAL = "t_interval"
    T_RESPONSE = "t_response"


class UnifiedParquetDataset(Dataset):
    """
    Parquet dataset loader with dynamic padding.
    """
    def __init__(self, config, augment=False, prob_mask=0.1, mode="train"):
        self.config = config
        self.augment = augment
        self.prob_mask = prob_mask
        self.mode = mode

        data_dir = config.PROCESSED_DATA_DIR
        file_path = os.path.join(data_dir, f"{mode}.parquet")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Parquet file not found: {file_path}. Please run data_process.py first.")

        try:
            with open(os.path.join(data_dir, "metadata.json"), "r", encoding="utf-8") as f:
                self.meta = json.load(f)
        except Exception:
            self.meta = {}

        self.max_seq_len = self.meta.get("config_at_processing", {}).get("max_seq_len", 200)
        self.df = pd.read_parquet(file_path)

        if "group_id" in self.df.columns:
            self.groups = self.df["group_id"].values
        else:
            self.groups = None

    def __len__(self):
        return len(self.df)

    def _pad_sequence(self, seq, dtype=np.int64, pad_val=0):
        arr = np.array(seq, dtype=dtype)
        if len(arr) >= self.max_seq_len:
            return arr[:self.max_seq_len]
        padded = np.full(self.max_seq_len, pad_val, dtype=dtype)
        padded[:len(arr)] = arr
        return padded

    def __getitem__(self, index):
        row = self.df.iloc[index]

        q_seq = torch.from_numpy(self._pad_sequence(row["q_seq"], dtype=np.int64))

        if "c_seq" in row and row["c_seq"] is not None:
            c_seq_list = [
                c[0] if (isinstance(c, (list, np.ndarray)) and len(c) > 0)
                else (c if np.isscalar(c) else 0)
                for c in row["c_seq"]
            ]
            c_seq = torch.from_numpy(self._pad_sequence(c_seq_list, dtype=np.int64))
        else:
            c_seq = torch.zeros_like(q_seq)

        r_seq = torch.from_numpy(self._pad_sequence(row["r_seq"], dtype=np.int64))
        mask = torch.from_numpy(self._pad_sequence(row["mask"], dtype=bool, pad_val=False))

        if "eval_mask" in row and row["eval_mask"] is not None:
            eval_mask = torch.from_numpy(self._pad_sequence(row["eval_mask"], dtype=bool, pad_val=False))
        else:
            eval_mask = mask.clone()

        if "t_interval" in row and row["t_interval"] is not None:
            t_interval = torch.from_numpy(self._pad_sequence(row["t_interval"], dtype=np.float32))
        else:
            t_interval = torch.zeros_like(q_seq, dtype=torch.float32)

        if "t_response" in row and row["t_response"] is not None:
            t_response = torch.from_numpy(self._pad_sequence(row["t_response"], dtype=np.float32))
        else:
            t_response = torch.zeros_like(q_seq, dtype=torch.float32)

        if self.augment and self.prob_mask > 0:
            prob_random = torch.rand(q_seq.shape) < self.prob_mask
            mask_to_drop = prob_random & mask

            if mask_to_drop.sum() == mask.sum() and mask.sum() > 0:
                valid_indices = torch.nonzero(mask, as_tuple=True)[0]
                keep_idx = valid_indices[torch.randint(0, len(valid_indices), (1,))]
                mask_to_drop[keep_idx] = False

            mask = mask.clone()
            mask[mask_to_drop] = False
            eval_mask = eval_mask.clone()
            eval_mask[mask_to_drop] = False

        return {
            SeqFeatureKey.Q: q_seq,
            SeqFeatureKey.C: c_seq,
            SeqFeatureKey.R: r_seq,
            SeqFeatureKey.MASK: mask,
            SeqFeatureKey.EVAL_MASK: eval_mask,
            SeqFeatureKey.T_INTERVAL: t_interval,
            SeqFeatureKey.T_RESPONSE: t_response,
        }
