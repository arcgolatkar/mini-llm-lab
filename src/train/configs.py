"""
configs.py — Model & Training Configuration

All hyperparameters live here. Use named configs (baseline, rope, swiglu, modern)
to reproduce experiments without touching model or training code.

Usage:
    from src.train.configs import get_config
    cfg = get_config("baseline")
    # or override:
    cfg = get_config("rope", n_layers=6, d_model=512)
"""

from dataclasses import dataclass, field, asdict
from typing import Optional
import json


@dataclass
class ModelConfig:
    """Architecture hyperparameters for DecoderTransformer."""

    # Vocabulary & sequence
    vocab_size: int = 65          # default: Tiny Shakespeare char vocab
    max_seq_len: int = 256

    # Architecture
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4

    # Stage flags — flip these to enable upgrades
    norm_type: str = "layernorm"  # "layernorm" | "rmsnorm"
    ffn_type: str = "gelu"        # "gelu" | "swiglu"
    use_rope: bool = False        # False = learned pos emb, True = RoPE
    tie_weights: bool = True      # Tie LM head to token embedding

    # Regularization
    dropout: float = 0.1


@dataclass
class TrainConfig:
    """Training loop hyperparameters."""

    # Data
    dataset: str = "shakespeare"  # "shakespeare" | "wikitext2"
    data_dir: str = "data/"
    batch_size: int = 32
    eval_interval: int = 200      # Evaluate every N steps
    eval_iters: int = 100         # Steps to average for val loss
    log_interval: int = 50

    # Optimization
    max_steps: int = 5000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # LR schedule
    warmup_steps: int = 200
    lr_decay: bool = True         # Cosine decay after warmup
    min_lr: float = 3e-5

    # Hardware
    device: str = "cuda"          # "cuda" | "mps" | "cpu"
    dtype: str = "float32"        # "float32" | "bfloat16" | "float16"
    compile: bool = False         # torch.compile() — requires PyTorch 2.0+

    # Checkpointing
    out_dir: str = "results/checkpoints"
    save_interval: int = 1000     # Save checkpoint every N steps
    resume_from: Optional[str] = None  # Path to checkpoint to resume from

    # Reproducibility
    seed: int = 42

    # Experiment name (used for logging + checkpoint filename)
    experiment_name: str = "baseline"


@dataclass
class ExperimentConfig:
    """Combines model + train config for a named experiment."""
    model: ModelConfig
    train: TrainConfig

    def to_dict(self):
        return {"model": asdict(self.model), "train": asdict(self.train)}

    def save(self, path: str):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Config saved to {path}")

    @classmethod
    def load(cls, path: str) -> "ExperimentConfig":
        with open(path) as f:
            d = json.load(f)
        return cls(
            model=ModelConfig(**d["model"]),
            train=TrainConfig(**d["train"]),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Named experiment configurations
# ─────────────────────────────────────────────────────────────────────────────

_CONFIGS = {
    # ── Stage 0: Baseline ─────────────────────────────────────────────────
    "baseline": ExperimentConfig(
        model=ModelConfig(
            norm_type="layernorm",
            ffn_type="gelu",
            use_rope=False,
        ),
        train=TrainConfig(
            experiment_name="baseline",
        ),
    ),

    # ── Stage 1: + RMSNorm ────────────────────────────────────────────────
    "rmsnorm": ExperimentConfig(
        model=ModelConfig(
            norm_type="rmsnorm",
            ffn_type="gelu",
            use_rope=False,
        ),
        train=TrainConfig(
            experiment_name="rmsnorm",
        ),
    ),

    # ── Stage 2: + RoPE ───────────────────────────────────────────────────
    "rope": ExperimentConfig(
        model=ModelConfig(
            norm_type="rmsnorm",
            ffn_type="gelu",
            use_rope=True,
        ),
        train=TrainConfig(
            experiment_name="rope",
        ),
    ),

    # ── Stage 3: + SwiGLU ─────────────────────────────────────────────────
    "swiglu": ExperimentConfig(
        model=ModelConfig(
            norm_type="rmsnorm",
            ffn_type="swiglu",
            use_rope=True,
        ),
        train=TrainConfig(
            experiment_name="swiglu",
        ),
    ),

    # ── Stage 5: Full modern bundle ───────────────────────────────────────
    "modern": ExperimentConfig(
        model=ModelConfig(
            norm_type="rmsnorm",
            ffn_type="swiglu",
            use_rope=True,
            tie_weights=True,
        ),
        train=TrainConfig(
            experiment_name="modern",
            dtype="bfloat16",
            compile=True,
            lr_decay=True,
        ),
    ),
}


def get_config(name: str, **overrides) -> ExperimentConfig:
    """
    Retrieve a named experiment config, with optional field overrides.

    Args:
        name: One of "baseline", "rmsnorm", "rope", "swiglu", "modern".
        **overrides: Override any ModelConfig or TrainConfig field by name.
                     Model fields are applied first, then train fields.

    Example:
        cfg = get_config("baseline", n_layers=6, d_model=512, max_steps=10000)
    """
    if name not in _CONFIGS:
        raise ValueError(
            f"Unknown config '{name}'. Available: {list(_CONFIGS.keys())}"
        )

    # Deep copy via dataclass replacement
    base = _CONFIGS[name]
    model_fields = {f for f in ModelConfig.__dataclass_fields__}
    train_fields = {f for f in TrainConfig.__dataclass_fields__}

    model_overrides = {k: v for k, v in overrides.items() if k in model_fields}
    train_overrides = {k: v for k, v in overrides.items() if k in train_fields}

    from dataclasses import replace
    model = replace(base.model, **model_overrides)
    train = replace(base.train, **train_overrides)
    return ExperimentConfig(model=model, train=train)


def list_configs() -> list:
    return list(_CONFIGS.keys())
