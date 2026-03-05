"""
speed_bench.py — Training Throughput Benchmark

Measures tokens/sec during training for each model variant.
Useful for comparing the compute cost of each architectural upgrade.

Usage:
    python bench/speed_bench.py
    python bench/speed_bench.py --config baseline rope swiglu modern --steps 100

Reports:
  - tokens/sec (higher is better)
  - step time (ms)
  - GPU memory usage (if CUDA available)
"""

import os
import sys
import time
import argparse

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model.transformer import DecoderTransformer
from src.train.configs import get_config


def benchmark_training_throughput(
    config_name: str,
    n_steps: int = 100,
    warmup_steps: int = 10,
    batch_size: int = 16,
    seq_len: int = 256,
    device: torch.device = None,
) -> dict:
    """
    Benchmark training throughput (tokens/sec) for a named config.

    Args:
        config_name: "baseline" | "rmsnorm" | "rope" | "swiglu" | "modern"
        n_steps: Number of steps to time.
        warmup_steps: Steps to skip before timing (for JIT warmup).
        batch_size: Micro-batch size.
        seq_len: Sequence length.
        device: Compute device.

    Returns:
        dict with throughput metrics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = get_config(config_name)
    cfg.model.max_seq_len = seq_len

    model = DecoderTransformer(
        vocab_size=65,  # Shakespeare char vocab
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        max_seq_len=seq_len,
        ffn_type=cfg.model.ffn_type,
        norm_type=cfg.model.norm_type,
        use_rope=cfg.model.use_rope,
        dropout=0.0,  # disable dropout for benchmarking
    ).to(device)

    n_params = model.num_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Synthetic data
    x = torch.randint(0, 65, (batch_size, seq_len), device=device)
    y = torch.randint(0, 65, (batch_size, seq_len), device=device)

    model.train()

    # Warmup
    for _ in range(warmup_steps):
        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # Timed run
    t_start = time.perf_counter()

    for _ in range(n_steps):
        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t_start
    tokens_total = batch_size * seq_len * n_steps
    tokens_per_sec = tokens_total / elapsed
    ms_per_step = elapsed / n_steps * 1000

    peak_mem_mb = None
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return {
        "config": config_name,
        "device": str(device),
        "n_params": n_params,
        "tokens_per_sec": tokens_per_sec,
        "ms_per_step": ms_per_step,
        "peak_mem_mb": peak_mem_mb,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
    }


def run_all_benchmarks(configs: list, n_steps: int = 100, device: torch.device = None):
    """Run throughput benchmark for all configs and print a comparison table."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*70}")
    print(f"  Training Throughput Benchmark — device={device}")
    print(f"  steps={n_steps}  batch_size=16  seq_len=256")
    print(f"{'='*70}\n")

    results = []
    for cfg_name in configs:
        print(f"  Benchmarking '{cfg_name}'...", end=" ", flush=True)
        r = benchmark_training_throughput(cfg_name, n_steps=n_steps, device=device)
        results.append(r)
        print(
            f"  {r['tokens_per_sec']:>8,.0f} tok/s | "
            f"{r['ms_per_step']:>7.2f} ms/step | "
            f"{r['n_params']/1e6:.2f}M params"
            + (f" | {r['peak_mem_mb']:.0f} MB" if r['peak_mem_mb'] else "")
        )

    # Print table
    print(f"\n{'─'*70}")
    print(f"  {'Config':<20} {'Params':>10} {'tok/s':>12} {'ms/step':>10} {'Mem MB':>8}")
    print(f"{'─'*70}")
    for r in results:
        mem_str = f"{r['peak_mem_mb']:.0f}" if r['peak_mem_mb'] else "—"
        print(
            f"  {r['config']:<20} {r['n_params']/1e6:>9.2f}M "
            f"{r['tokens_per_sec']:>12,.0f} "
            f"{r['ms_per_step']:>10.2f} "
            f"{mem_str:>8}"
        )
    print(f"{'─'*70}\n")

    # Save results
    os.makedirs("results/tables", exist_ok=True)
    import json
    with open("results/tables/speed_bench.json", "w") as f:
        json.dump(results, f, indent=2)
    print("  Results saved to results/tables/speed_bench.json\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training speed benchmark")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["baseline", "rmsnorm", "rope", "swiglu"],
        help="Configs to benchmark",
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None
    run_all_benchmarks(args.configs, n_steps=args.steps, device=device)
