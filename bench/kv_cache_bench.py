"""
kv_cache_bench.py — KV Cache Generation Benchmark

Stage 4 deliverable: show how much faster autoregressive generation
becomes with KV cache versus the naive recompute approach.

Usage:
    python bench/kv_cache_bench.py
    python bench/kv_cache_bench.py --n_tokens 128 --prompt_len 32 --device cpu

Metrics reported:
  - ms/token (lower is better)
  - Total time for n_tokens generation
  - Peak memory
  - Speedup factor (no_cache / kv_cache)
"""

import os
import sys
import time
import argparse
import json

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model.transformer import DecoderTransformer
from src.train.configs import get_config


@torch.no_grad()
def bench_generation(
    model: DecoderTransformer,
    prompt_ids: torch.Tensor,
    n_tokens: int,
    use_kv_cache: bool,
    device: torch.device,
    n_runs: int = 3,
) -> dict:
    """
    Time autoregressive generation with or without KV cache.

    Args:
        model: Trained (or random-weight) model.
        prompt_ids: (1, prompt_len) token ids.
        n_tokens: Number of new tokens to generate.
        use_kv_cache: Whether to enable KV cache.
        device: Compute device.
        n_runs: Number of runs to average timing over.

    Returns:
        dict with timing statistics.
    """
    model.eval()
    times_ms = []

    for _ in range(n_runs):
        if device.type == "cuda":
            torch.cuda.synchronize()

        t_start = time.perf_counter()
        _ = model.generate(
            prompt_ids.clone(),
            max_new_tokens=n_tokens,
            temperature=1.0,
            top_k=None,
            use_kv_cache=use_kv_cache,
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        times_ms.append(elapsed_ms)

    avg_total_ms = sum(times_ms) / len(times_ms)
    avg_ms_per_token = avg_total_ms / n_tokens

    return {
        "use_kv_cache": use_kv_cache,
        "n_tokens": n_tokens,
        "avg_ms_per_token": avg_ms_per_token,
        "avg_total_ms": avg_total_ms,
        "all_runs_ms": times_ms,
    }


def run_kv_cache_benchmark(
    config_name: str = "swiglu",
    prompt_len: int = 32,
    n_tokens: int = 128,
    n_runs: int = 3,
    device: torch.device = None,
):
    """
    Run the full KV cache benchmark and save results.

    Args:
        config_name: Model config to use (should be a trained config).
        prompt_len: Length of the prompt (as random ids).
        n_tokens: Number of tokens to generate.
        n_runs: Timing repetitions to average.
        device: Compute device.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = get_config(config_name)

    print(f"\n{'='*60}")
    print(f"  KV Cache Generation Benchmark")
    print(f"  Config     : {config_name}")
    print(f"  Device     : {device}")
    print(f"  Prompt len : {prompt_len} tokens")
    print(f"  Gen tokens : {n_tokens}")
    print(f"  Runs       : {n_runs}")
    print(f"{'='*60}\n")

    # Build model (random weights — we're benchmarking speed, not quality)
    model = DecoderTransformer(
        vocab_size=65,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        max_seq_len=cfg.model.max_seq_len,
        ffn_type=cfg.model.ffn_type,
        norm_type=cfg.model.norm_type,
        use_rope=cfg.model.use_rope,
        dropout=0.0,
    ).to(device)

    n_params = model.num_parameters()
    print(f"  Parameters : {n_params:,} ({n_params/1e6:.2f}M)")

    # Random prompt
    prompt_ids = torch.randint(0, 65, (1, prompt_len), device=device)

    # Measure peak memory before benchmarks (CUDA only)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Warmup
    print("  Warming up...", end=" ")
    _ = model.generate(prompt_ids.clone(), max_new_tokens=10, use_kv_cache=False)
    _ = model.generate(prompt_ids.clone(), max_new_tokens=10, use_kv_cache=True)
    print("done.\n")

    # Benchmark both modes
    no_cache = bench_generation(model, prompt_ids, n_tokens, False, device, n_runs)
    kv_cache = bench_generation(model, prompt_ids, n_tokens, True,  device, n_runs)

    speedup = no_cache["avg_ms_per_token"] / kv_cache["avg_ms_per_token"]

    peak_mem_mb = None
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # Print results
    print(f"  {'Mode':<20} {'avg ms/token':>15} {'total ms':>12}")
    print(f"  {'─'*50}")
    print(f"  {'No KV Cache':<20} {no_cache['avg_ms_per_token']:>15.2f} {no_cache['avg_total_ms']:>12.1f}")
    print(f"  {'With KV Cache':<20} {kv_cache['avg_ms_per_token']:>15.2f} {kv_cache['avg_total_ms']:>12.1f}")
    print(f"  {'─'*50}")
    print(f"  Speedup: {speedup:.2f}×")
    if peak_mem_mb:
        print(f"  Peak GPU memory: {peak_mem_mb:.1f} MB")

    # Save
    results = {
        "config": config_name,
        "device": str(device),
        "prompt_len": prompt_len,
        "n_tokens": n_tokens,
        "n_params": n_params,
        "no_cache": no_cache,
        "kv_cache": kv_cache,
        "speedup": speedup,
        "peak_mem_mb": peak_mem_mb,
    }

    os.makedirs("results/tables", exist_ok=True)
    out_path = "results/tables/kv_cache_speed.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {out_path}\n")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KV Cache generation benchmark")
    parser.add_argument("--config",     type=str,  default="swiglu")
    parser.add_argument("--prompt_len", type=int,  default=32)
    parser.add_argument("--n_tokens",   type=int,  default=128)
    parser.add_argument("--n_runs",     type=int,  default=3)
    parser.add_argument("--device",     type=str,  default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None
    run_kv_cache_benchmark(
        config_name=args.config,
        prompt_len=args.prompt_len,
        n_tokens=args.n_tokens,
        n_runs=args.n_runs,
        device=device,
    )
