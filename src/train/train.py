"""
train.py — Training Loop

Usage:
    python src/train/train.py --config baseline
    python src/train/train.py --config rope --max_steps 3000
    python src/train/train.py --config swiglu --d_model 512 --n_layers 6

Features:
  - Cosine LR schedule with linear warmup
  - Gradient clipping
  - Mixed precision (bfloat16 / float16 via torch.amp)
  - Checkpoint save/resume
  - Deterministic runs (seed)
  - Step-level logging (loss, lr, tokens/sec, grad norm)
  - Periodic validation with perplexity
  - torch.compile() support (PyTorch 2.0+)
"""

import os
import sys
import math
import time
import argparse
import json
from contextlib import nullcontext

import torch
import torch.nn as nn

# Allow running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from src.model.transformer import DecoderTransformer
from src.data.dataset import get_dataloaders
from src.train.configs import get_config, ExperimentConfig


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    """Deterministic runs: set all relevant RNG seeds."""
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_lr(step: int, cfg) -> float:
    """
    Cosine LR schedule with linear warmup.

    - Steps 0 → warmup_steps: linear ramp from 0 to learning_rate
    - Steps warmup_steps → max_steps: cosine decay to min_lr
    - After max_steps: constant min_lr
    """
    lr = cfg.train.learning_rate
    if step < cfg.train.warmup_steps:
        return lr * step / max(cfg.train.warmup_steps, 1)
    if not cfg.train.lr_decay or step > cfg.train.max_steps:
        return cfg.train.min_lr
    # Cosine decay
    progress = (step - cfg.train.warmup_steps) / max(
        cfg.train.max_steps - cfg.train.warmup_steps, 1
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.train.min_lr + coeff * (lr - cfg.train.min_lr)


def get_device(cfg) -> torch.device:
    """Resolve the best available device."""
    if cfg.train.device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif cfg.train.device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_dtype_ctx(cfg, device: torch.device):
    """Return (dtype, autocast context manager)."""
    if cfg.train.dtype == "bfloat16" and device.type in ("cuda", "cpu"):
        dtype = torch.bfloat16
        ctx = torch.amp.autocast(device_type=device.type, dtype=dtype)
    elif cfg.train.dtype == "float16" and device.type == "cuda":
        dtype = torch.float16
        ctx = torch.amp.autocast(device_type=device.type, dtype=dtype)
    else:
        dtype = torch.float32
        ctx = nullcontext()
    return dtype, ctx


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, val_loader, device, ctx, eval_iters: int) -> dict:
    """
    Estimate validation loss (and perplexity) over eval_iters batches.

    Returns:
        {"val_loss": float, "val_ppl": float}
    """
    model.eval()
    losses = []
    val_iter = iter(val_loader)
    for _ in range(eval_iters):
        try:
            x, y = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            x, y = next(val_iter)
        x, y = x.to(device), y.to(device)
        with ctx:
            _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    val_loss = sum(losses) / len(losses)
    val_ppl = math.exp(val_loss)
    return {"val_loss": val_loss, "val_ppl": val_ppl}


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, step, val_loss, cfg, out_dir):
    """Save model + optimizer state to disk."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{cfg.train.experiment_name}_step{step}.pt")
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "config": cfg.to_dict(),
        },
        path,
    )
    print(f"  ✓ Checkpoint saved: {path}")
    return path


def load_checkpoint(path, model, optimizer=None):
    """Load checkpoint. Returns the step number."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"  ✓ Resumed from checkpoint: {path} (step {ckpt['step']})")
    return ckpt["step"]


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg: ExperimentConfig):
    """
    Full training loop.

    Args:
        cfg: ExperimentConfig with model + train settings.
    """
    set_seed(cfg.train.seed)
    device = get_device(cfg)
    _, autocast_ctx = get_dtype_ctx(cfg, device)

    print(f"\n{'='*60}")
    print(f"  Experiment : {cfg.train.experiment_name}")
    print(f"  Device     : {device}")
    print(f"  dtype      : {cfg.train.dtype}")
    print(f"  Norm       : {cfg.model.norm_type}")
    print(f"  FFN        : {cfg.model.ffn_type}")
    print(f"  RoPE       : {cfg.model.use_rope}")
    print(f"{'='*60}\n")

    # ── Data ────────────────────────────────────────────────────────────────
    train_loader, val_loader, tokenizer = get_dataloaders(
        dataset=cfg.train.dataset,
        seq_len=cfg.model.max_seq_len,
        batch_size=cfg.train.batch_size,
        data_dir=cfg.train.data_dir,
    )
    # Update vocab_size from actual tokenizer
    cfg.model.vocab_size = tokenizer.vocab_size
    print(f"  Vocab size : {tokenizer.vocab_size}")
    print(f"  Train batches/epoch: {len(train_loader)}")

    # ── Model ────────────────────────────────────────────────────────────────
    model = DecoderTransformer(
        vocab_size=cfg.model.vocab_size,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        max_seq_len=cfg.model.max_seq_len,
        ffn_type=cfg.model.ffn_type,
        norm_type=cfg.model.norm_type,
        use_rope=cfg.model.use_rope,
        dropout=cfg.model.dropout,
        tie_weights=cfg.model.tie_weights,
    ).to(device)

    n_params = model.num_parameters()
    print(f"  Parameters : {n_params:,} ({n_params/1e6:.2f}M)\n")

    # Optional: torch.compile
    if cfg.train.compile and hasattr(torch, "compile"):
        print("  torch.compile() enabled — first step will be slow (compilation).")
        model = torch.compile(model)

    # ── Optimizer ────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.learning_rate,
        betas=(cfg.train.beta1, cfg.train.beta2),
        weight_decay=cfg.train.weight_decay,
    )

    # GradScaler for fp16 only
    scaler = None
    if cfg.train.dtype == "float16" and device.type == "cuda":
        scaler = torch.cuda.amp.GradScaler()

    # ── Resume ───────────────────────────────────────────────────────────────
    start_step = 0
    if cfg.train.resume_from and os.path.exists(cfg.train.resume_from):
        start_step = load_checkpoint(cfg.train.resume_from, model, optimizer)

    # Save config
    cfg.save(os.path.join(cfg.train.out_dir, f"{cfg.train.experiment_name}_config.json"))

    # ── Training loop ────────────────────────────────────────────────────────
    model.train()
    train_iter = iter(train_loader)

    log_data = []  # collect for results saving
    best_val_loss = float("inf")
    last_val_result = {}

    print(f"  Starting training for {cfg.train.max_steps} steps...\n")
    t0 = time.time()
    tokens_so_far = 0

    for step in range(start_step, cfg.train.max_steps + 1):

        # ── LR update ────────────────────────────────────────────────────────
        lr = get_lr(step, cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # ── Evaluation ───────────────────────────────────────────────────────
        if step % cfg.train.eval_interval == 0:
            metrics = evaluate(model, val_loader, device, autocast_ctx, cfg.train.eval_iters)
            last_val_result = metrics
            elapsed = time.time() - t0
            tokens_per_sec = tokens_so_far / max(elapsed, 1e-8)
            print(
                f"  Step {step:5d} | val_loss={metrics['val_loss']:.4f} | "
                f"val_ppl={metrics['val_ppl']:.2f} | "
                f"tokens/sec={tokens_per_sec:.0f} | lr={lr:.2e}"
            )
            log_data.append({"step": step, **metrics, "tokens_per_sec": tokens_per_sec, "lr": lr})

            if metrics["val_loss"] < best_val_loss:
                best_val_loss = metrics["val_loss"]
                save_checkpoint(model, optimizer, step, metrics["val_loss"], cfg, cfg.train.out_dir)

        if step == cfg.train.max_steps:
            break  # evaluation done, stop

        # ── Get batch ────────────────────────────────────────────────────────
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)
        tokens_in_batch = x.numel()
        tokens_so_far += tokens_in_batch

        # ── Forward + backward ───────────────────────────────────────────────
        optimizer.zero_grad(set_to_none=True)

        with autocast_ctx:
            _, loss = model(x, targets=y)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()

        # ── Log ──────────────────────────────────────────────────────────────
        if step % cfg.train.log_interval == 0 and step > 0:
            elapsed = time.time() - t0
            tokens_per_sec = tokens_so_far / max(elapsed, 1e-8)
            print(
                f"  Step {step:5d} | train_loss={loss.item():.4f} | "
                f"grad_norm={grad_norm:.3f} | tokens/sec={tokens_per_sec:.0f}"
            )

        # ── Checkpoint ───────────────────────────────────────────────────────
        if step > 0 and step % cfg.train.save_interval == 0:
            save_checkpoint(model, optimizer, step, last_val_result.get("val_loss", -1), cfg, cfg.train.out_dir)

    # ── Save final log ───────────────────────────────────────────────────────
    os.makedirs("results/tables", exist_ok=True)
    log_path = f"results/tables/{cfg.train.experiment_name}_log.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"\n  Training complete. Log saved to {log_path}")
    print(f"  Best val_loss={best_val_loss:.4f}  |  val_ppl={math.exp(best_val_loss):.2f}\n")

    return model, log_data


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a decoder-only Transformer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="baseline",
        help="Named config: baseline | rmsnorm | rope | swiglu | modern",
    )
    # Allow overriding any config field
    parser.add_argument("--d_model",    type=int,   default=None)
    parser.add_argument("--n_layers",   type=int,   default=None)
    parser.add_argument("--n_heads",    type=int,   default=None)
    parser.add_argument("--max_seq_len",type=int,   default=None)
    parser.add_argument("--batch_size", type=int,   default=None)
    parser.add_argument("--max_steps",  type=int,   default=None)
    parser.add_argument("--lr",         type=float, default=None, dest="learning_rate")
    parser.add_argument("--dataset",    type=str,   default=None)
    parser.add_argument("--device",     type=str,   default=None)
    parser.add_argument("--dtype",      type=str,   default=None)
    parser.add_argument("--seed",       type=int,   default=None)
    parser.add_argument("--resume_from",type=str,   default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Collect overrides — only non-None values
    overrides = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
    cfg = get_config(args.config, **overrides)
    train(cfg)
