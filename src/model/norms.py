"""
norms.py — Normalization layers

Implements:
  - LayerNorm  (baseline, PyTorch built-in wrapper for clarity)
  - RMSNorm    (Stage 1 upgrade — used in LLaMA, Mistral, Gemma)

Design note:
  Both modules expose the same interface: forward(x) -> x_normalized
  so they can be swapped in transformer.py via config with zero other changes.

Theory:
  LayerNorm:  y = (x - mean) / sqrt(var + eps) * gamma + beta
  RMSNorm:    y = x / RMS(x) * gamma
              where RMS(x) = sqrt(mean(x^2) + eps)

  RMSNorm drops mean subtraction + beta, making it ~10–20% faster
  while matching or exceeding LayerNorm stability in practice.
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    Standard Layer Normalization.
    Wraps nn.LayerNorm for explicit interface parity with RMSNorm.

    Args:
        d_model (int): Feature dimension to normalize over.
        eps (float): Small value to avoid division by zero.
        bias (bool): Whether to include a learned bias term (beta).
    """

    def __init__(self, d_model: int, eps: float = 1e-5, bias: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps, elementwise_affine=True)
        if not bias:
            # Zero out beta and freeze it — no bias variant
            nn.init.zeros_(self.norm.bias)
            self.norm.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    RMSNorm(x) = x / RMS(x) * gamma
    RMS(x) = sqrt( (1/d) * sum(x_i^2) + eps )

    No mean subtraction, no bias term.
    Used in: LLaMA, LLaMA-2, Mistral, Gemma, PaLM-2.

    Args:
        d_model (int): Feature dimension to normalize over.
        eps (float): Numerical stability constant.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))  # learned scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        # Compute RMS along last dimension, keep dims for broadcasting
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.gamma

    def extra_repr(self) -> str:
        return f"d_model={self.gamma.shape[0]}, eps={self.eps}"


def get_norm(norm_type: str, d_model: int) -> nn.Module:
    """
    Factory function — returns the requested norm layer.

    Args:
        norm_type: "layernorm" | "rmsnorm"
        d_model: Feature dimension.

    Returns:
        Instantiated normalization module.
    """
    norm_type = norm_type.lower()
    if norm_type == "layernorm":
        return LayerNorm(d_model)
    elif norm_type == "rmsnorm":
        return RMSNorm(d_model)
    else:
        raise ValueError(
            f"Unknown norm_type='{norm_type}'. Choose 'layernorm' or 'rmsnorm'."
        )
