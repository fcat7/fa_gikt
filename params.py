from dataclasses import dataclass, field, asdict
import os
import toml


@dataclass
class CommonParams:
    num_workers: int = 0
    random_seed: int = 42


@dataclass
class ModelParams:
    emb_dim: int = 100
    size_q_neighbors: int = 4
    size_s_neighbors: int = 10
    agg_hops: int = 3
    dropout_linear: float = 0.2
    dropout_gnn: float = 0.3
    drop_edge_rate: float = 0.0
    feature_noise_scale: float = 0.0
    rank_k: int = 20
    state_model: str = "cognitive"  # "cognitive" or "lstm"
    hard_recap: bool = False
    use_pid: bool = True
    pid_mode: str = "domain" # "domain" or "global"
    pid_ema_alpha: float = 0.1
    pid_lambda: float = 0.5
    pid_init_i: float = 0.5
    pid_init_d: float = 0.1
    use_4pl_irt: bool = True
    guessing_prob_init: float = 0.05 # 猜测概率初始化
    slipping_prob_init: float = 0.02 # 失误概率初始化


@dataclass
class TrainParams:
    dataset_name: str
    batch_size: int = 128
    lr: float = 1e-3
    lr_gamma: float = 0.9
    epochs: int = 200
    weight_decay: float = 0.0
    enable_data_augmentation: bool = False
    aug_mask_prob: float = 0.1
    reg_4pl: float = 1e-5
    patience: int = 10
    enable_lr_scheduler: bool = False
    prefetch_factor: int = 2
    k_fold: int = 5
    verbose: bool = True
    save_model: bool = False
    amp_enabled: bool = False
    gradient_clip_norm: float = 1.0
    label_smoothing: float = 0.15


@dataclass
class HyperParameters:
    common: CommonParams = field(default_factory=CommonParams)
    model: ModelParams = field(default_factory=ModelParams)
    train: TrainParams = field(default_factory=TrainParams)

    def __str__(self):
        def _fmt(name, obj):
            params_str = ", ".join(f"{k}={v}" for k, v in asdict(obj).items())
            return f"  [{name:<6}] {params_str}"

        return "\n".join([
            "HyperParameters:",
            _fmt("Common", self.common),
            _fmt("Model", self.model),
            _fmt("Train", self.train),
        ])

    @staticmethod
    def from_dict(data):
        return HyperParameters(
            common=CommonParams(**data.get("common", {})),
            model=ModelParams(**data.get("model", {})),
            train=TrainParams(**data.get("train", {})),
        )

    @classmethod
    def load(cls, exp_config_path=None):
        project_root = os.path.dirname(os.path.abspath(__file__))
        config_root = os.path.join(project_root, "config")
        final_config = cls._load_toml(os.path.join(config_root, "hyper_parameters-global.toml"))

        if exp_config_path and os.path.exists(exp_config_path):
            cls._merge_config(final_config, cls._load_toml(exp_config_path))
        else:
            raise FileNotFoundError(f"Experiment config not found: {exp_config_path}")

        return cls.from_dict(final_config)

    @staticmethod
    def _load_toml(path):
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "rb") as f:
                return toml.load(f)
        except TypeError:
            with open(path, "r", encoding="utf-8") as f:
                return toml.load(f)

    @staticmethod
    def _merge_config(base, update):
        for key, val in update.items():
            if isinstance(val, dict) and key in base and isinstance(base[key], dict):
                HyperParameters._merge_config(base[key], val)
            else:
                base[key] = val
