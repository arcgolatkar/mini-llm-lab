"""
perplexity.py — Perplexity Evaluation

Usage:
    python src/eval/perplexity.py --checkpoint results/checkpoints/baseline_final.pt
    python src/eval/perplexity.py --checkpoint results/checkpoints/rope_final.pt --seq_len 512

Perplexity = exp(average cross-entropy loss) over the validation set.
Lower is better — a model with PPL=10 assigns ~10x higher probability
to the correct next token on average than PPL=100.

Evaluates at multiple sequence lengths to test length generalization (RoPE experiment).
"""

import os
import sys
import math
import argparse

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from src.model.transformer import DecoderTransformer
from src.data.dataset import get_dataloaders
from src.train.configs import ExperimentConfig


@torch.no_grad()
def compute_perplexity(
    model: DecoderTransformer,
    val_loader,
    device: torch.device,
    max_batches: int = None,
) -> dict:
    """
    Compute average cross-entropy loss and perplexity over val_loader.

    Args:
        model: Trained DecoderTransformer.
        val_loader: DataLoader for validation data.
        device: Computation device.
        max_batches: Limit number of batches (None = full validation set).

    Returns:
        {"loss": float, "ppl": float, "n_tokens": int}
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i, (x, y) in enumerate(val_loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        n_tokens = y.numel()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    return {"loss": avg_loss, "ppl": ppl, "n_tokens": total_tokens}


def evaluate_length_generalization(
    model: DecoderTransformer,
    dataset: str,
    data_dir: str,
    batch_size: int,
    seq_lens: list,
    device: torch.device,
):
    """
    Evaluate perplexity at multiple sequence lengths.

    Key experiment for Stage 2 (RoPE vs learned positional embeddings):
      Train at seq_len=256, evaluate at seq_len=256 AND seq_len=512.
      RoPE should degrade less when extrapolating beyond training length.

    Args:
        model: Trained model.
        dataset: Dataset name ("shakespeare" | "wikitext2").
        data_dir: Data directory.
        batch_size: Evaluation batch size.
        seq_lens: List of sequence lengths to evaluate at.
        device: Computation device.

    Returns:
        dict mapping seq_len → {"loss": ..., "ppl": ...}
    """
    results = {}
    for seq_len in seq_lens:
        print(f"  Evaluating at seq_len={seq_len}...", end=" ", flush=True)
        try:
            _, val_loader, _ = get_dataloaders(
                dataset=dataset,
                seq_len=seq_len,
                batch_size=batch_size,
                data_dir=data_dir,
            )
            metrics = compute_perplexity(model, val_loader, device, max_batches=100)
            results[seq_len] = metrics
            print(f"loss={metrics['loss']:.4f}, ppl={metrics['ppl']:.2f}")
        except Exception as e:
            print(f"FAILED — {e}")
            results[seq_len] = {"loss": None, "ppl": None, "error": str(e)}
    return results


def load_model_from_checkpoint(ckpt_path: str, device: torch.device) -> DecoderTransformer:
    """Load a saved checkpoint and reconstruct the model."""
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_dict = ckpt["config"]["model"]
    model = DecoderTransformer(**cfg_dict).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Loaded model from {ckpt_path}")
    print(f"  Config: {cfg_dict}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model perplexity")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset",    type=str, default="shakespeare")
    parser.add_argument("--data_dir",   type=str, default="data/")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--seq_lens",
        type=int,
        nargs="+",
        default=[256, 512],
        help="Sequence lengths to evaluate at (for length generalization test)",
    )
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model_from_checkpoint(args.checkpoint, device)

    print(f"\n  Length generalization evaluation:")
    print(f"  Dataset: {args.dataset} | seq_lens: {args.seq_lens}\n")

    results = evaluate_length_generalization(
        model=model,
        dataset=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        seq_lens=args.seq_lens,
        device=device,
    )

    print("\n  ── Results ─────────────────────────────────")
    print(f"  {'seq_len':>10}  {'loss':>10}  {'ppl':>10}")
    print(f"  {'─'*36}")
    for seq_len, m in results.items():
        if m["loss"] is not None:
            print(f"  {seq_len:>10}  {m['loss']:>10.4f}  {m['ppl']:>10.2f}")
        else:
            print(f"  {seq_len:>10}  {'N/A':>10}  {'N/A':>10}")
    print()
