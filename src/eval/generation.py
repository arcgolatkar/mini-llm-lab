"""
generation.py — Text Generation & Sampling

Usage:
    python src/eval/generation.py \\
        --checkpoint results/checkpoints/baseline_final.pt \\
        --prompt "To be or not to be" \\
        --max_new_tokens 200 \\
        --temperature 0.8 \\
        --top_k 40

Demonstrates the KV cache speedup when use_kv_cache=True (Stage 4+).
"""

import os
import sys
import time
import argparse

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from src.model.transformer import DecoderTransformer
from src.data.tokenizer import CharTokenizer


def load_model_and_tokenizer(ckpt_path: str, text_corpus: str, device: torch.device):
    """
    Load model from checkpoint and reconstruct the CharTokenizer from saved config.

    Note: For character-level models we need the original corpus to rebuild the tokenizer.
    A production system would save the tokenizer vocab alongside the checkpoint.
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]["model"]
    model = DecoderTransformer(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Re-create the tokenizer from corpus
    tokenizer = CharTokenizer(text_corpus)
    return model, tokenizer


@torch.no_grad()
def generate_text(
    model: DecoderTransformer,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: int = None,
    use_kv_cache: bool = False,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Generate text from a prompt and measure generation speed.

    Args:
        model: Trained decoder-only Transformer.
        tokenizer: Tokenizer matching the model's vocabulary.
        prompt: Seed text to continue from.
        max_new_tokens: Number of tokens to generate.
        temperature: Sampling temperature. 1.0 = unmodified, <1 = more greedy.
        top_k: Top-k sampling (None = full distribution).
        use_kv_cache: Whether to use KV cache (Stage 4+ speedup).
        device: Compute device.

    Returns:
        dict with "text", "ms_per_token", "total_ms", "n_tokens"
    """
    model.eval()
    ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    t_start = time.perf_counter()
    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        use_kv_cache=use_kv_cache,
    )
    t_end = time.perf_counter()

    total_ms = (t_end - t_start) * 1000
    ms_per_token = total_ms / max_new_tokens

    # Decode only the new tokens (skip prompt)
    generated_ids = output_ids[0, len(ids):].tolist()
    generated_text = tokenizer.decode(generated_ids)

    return {
        "prompt": prompt,
        "generated": generated_text,
        "full_text": prompt + generated_text,
        "ms_per_token": ms_per_token,
        "total_ms": total_ms,
        "n_tokens": max_new_tokens,
    }


@torch.no_grad()
def benchmark_kv_cache(
    model: DecoderTransformer,
    tokenizer: CharTokenizer,
    prompt: str,
    n_tokens: int = 128,
    device: torch.device = torch.device("cpu"),
    n_runs: int = 3,
) -> dict:
    """
    Compare generation speed with and without KV cache.

    Args:
        model: Trained model (must have KV cache implemented).
        tokenizer: Matching tokenizer.
        prompt: Seed text.
        n_tokens: Number of tokens to generate per run.
        device: Compute device.
        n_runs: Number of timed runs to average.

    Returns:
        dict with timing stats for both modes.
    """
    print(f"\n  Benchmarking KV cache on device={device}")
    print(f"  Prompt length: {len(tokenizer.encode(prompt))} tokens")
    print(f"  Generating: {n_tokens} tokens × {n_runs} runs\n")

    results = {}

    for use_cache in [False, True]:
        label = "with_kv_cache" if use_cache else "no_cache"
        times = []
        for run in range(n_runs):
            r = generate_text(
                model, tokenizer, prompt,
                max_new_tokens=n_tokens,
                temperature=1.0,
                use_kv_cache=use_cache,
                device=device,
            )
            times.append(r["ms_per_token"])
            print(f"    [{label}] Run {run+1}/{n_runs}: {r['ms_per_token']:.2f} ms/token")

        avg = sum(times) / len(times)
        results[label] = {
            "avg_ms_per_token": avg,
            "runs": times,
        }

    speedup = results["no_cache"]["avg_ms_per_token"] / results["with_kv_cache"]["avg_ms_per_token"]
    results["speedup"] = speedup

    print(f"\n  ── Summary ─────────────────────────────────────")
    print(f"  No cache  :  {results['no_cache']['avg_ms_per_token']:.2f} ms/token")
    print(f"  KV cache  :  {results['with_kv_cache']['avg_ms_per_token']:.2f} ms/token")
    print(f"  Speedup   :  {speedup:.2f}×\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text from a trained model")
    parser.add_argument("--checkpoint",    type=str, required=True)
    parser.add_argument("--corpus",        type=str, default="data/shakespeare/input.txt",
                        help="Path to the training corpus (to rebuild tokenizer)")
    parser.add_argument("--prompt",        type=str, default="To be or not to be,")
    parser.add_argument("--max_new_tokens",type=int, default=200)
    parser.add_argument("--temperature",   type=float, default=0.8)
    parser.add_argument("--top_k",         type=int, default=40)
    parser.add_argument("--use_kv_cache",  action="store_true")
    parser.add_argument("--device",        type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Load corpus for tokenizer reconstruction
    with open(args.corpus, "r", encoding="utf-8") as f:
        corpus = f.read()

    model, tokenizer = load_model_and_tokenizer(args.checkpoint, corpus, device)

    print(f"\n  Generating {args.max_new_tokens} tokens from prompt:")
    print(f"  > {args.prompt}\n")

    result = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        use_kv_cache=args.use_kv_cache,
        device=device,
    )

    print("─" * 60)
    print(result["full_text"])
    print("─" * 60)
    print(f"\n  Speed: {result['ms_per_token']:.2f} ms/token  ({result['total_ms']:.0f} ms total)")
