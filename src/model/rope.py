"""
rope.py — Rotary Position Embeddings (RoPE)

Stage 2 upgrade: replaces learned positional embeddings.

Theory:
  Instead of adding a positional vector to token embeddings, RoPE
  *rotates* the query and key vectors by an angle proportional to
  their absolute position. Crucially, the dot product Q·K then
  encodes *relative* position naturally:

      RoPE(q, pos_i) · RoPE(k, pos_j) = f(q, k, i - j)

  This gives two major benefits:
    1. The model learns to attend based on *distance*, not absolute position.
    2. At inference, we can extend beyond the training sequence length
       (length generalization) with much smaller perplexity increase.

  Used in: RoFormer, LLaMA, LLaMA-2, Mistral, Gemma, Falcon, GPT-NeoX.

Implementation notes:
  - Frequencies: theta_i = 1 / (base^(2i / d_head))  for i in [0, d_head/2)
  - We precompute cos/sin tables and cache them per sequence length.
  - Applied only to Q and K, NOT to V.

Reference: https://arxiv.org/abs/2104.09864 (Su et al., RoFormer)
"""

import torch
import torch.nn as nn
from typing import Tuple


def precompute_rope_freqs(
    d_head: int,
    max_seq_len: int,
    base: float = 10000.0,
    device: torch.device = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cos and sin frequency tables for RoPE.

    Returns:
        cos: (max_seq_len, d_head/2) — real part
        sin: (max_seq_len, d_head/2) — imaginary part

    Both are cached and reused across forward passes.
    """
    # Frequency bands: theta_i = 1 / (base^(2i / d_head))
    # Shape: (d_head // 2,)
    i = torch.arange(0, d_head, 2, dtype=torch.float32, device=device)
    theta = 1.0 / (base ** (i / d_head))  # (d_head // 2,)

    # Position indices: 0, 1, 2, ..., max_seq_len-1
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)  # (T,)

    # Outer product: (T, d_head // 2)
    freqs = torch.outer(positions, theta)

    cos = freqs.cos()  # (T, d_head // 2)
    sin = freqs.sin()  # (T, d_head // 2)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Apply RoPE rotation to a query or key tensor.

    The rotation pairs dimensions (2i, 2i+1) together:
        x' = [x_2i * cos - x_{2i+1} * sin,
              x_2i * sin + x_{2i+1} * cos]

    Args:
        x:   (batch, heads, seq_len, d_head) — Q or K
        cos: (seq_len, d_head // 2)
        sin: (seq_len, d_head // 2)

    Returns:
        x rotated: same shape as x
    """
    # Split into even/odd dimensions
    # x_even: (..., d_head // 2), x_odd: (..., d_head // 2)
    x_even = x[..., 0::2]
    x_odd  = x[..., 1::2]

    # Reshape cos/sin for broadcasting: (1, 1, seq_len, d_head // 2)
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, d_head//2)
    sin = sin.unsqueeze(0).unsqueeze(0)  # (1, 1, T, d_head//2)

    # Apply 2D rotation
    x_rotated_even = x_even * cos - x_odd * sin
    x_rotated_odd  = x_even * sin + x_odd * cos

    # Interleave back: stack along last dim then flatten
    # Result shape: (batch, heads, seq_len, d_head)
    x_out = torch.stack([x_rotated_even, x_rotated_odd], dim=-1)
    x_out = x_out.flatten(-2)  # flatten last two dims: (d_head//2, 2) -> d_head
    return x_out


class RoPECache(nn.Module):
    """
    Module that precomputes and caches RoPE cos/sin tables.

    Keeps cos/sin as non-parameter buffers so they move with the model
    to the correct device automatically via .to(device) / .cuda().

    Usage:
        rope = RoPECache(d_head=64, max_seq_len=512)
        q_rot = rope(q, seq_len=T)   # apply to Q
        k_rot = rope(k, seq_len=T)   # apply to K

    Args:
        d_head (int): Per-head dimension size.
        max_seq_len (int): Maximum sequence length to precompute for.
        base (float): RoPE frequency base (default 10000, as in original paper).
    """

    def __init__(self, d_head: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        self.d_head = d_head
        self.max_seq_len = max_seq_len
        self.base = base

        cos, sin = precompute_rope_freqs(d_head, max_seq_len, base)
        # Register as buffers: saved in state_dict, moved with .to(device)
        self.register_buffer("cos", cos, persistent=True)
        self.register_buffer("sin", sin, persistent=True)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """
        Apply RoPE to x starting at token position `start_pos`.

        Args:
            x: (batch, heads, seq_len, d_head)
            start_pos: Starting position index (for KV cache incremental decoding).

        Returns:
            Rotated tensor of same shape.
        """
        seq_len = x.shape[2]
        cos = self.cos[start_pos : start_pos + seq_len]  # (seq_len, d_head//2)
        sin = self.sin[start_pos : start_pos + seq_len]
        return apply_rope(x, cos, sin)

    def extra_repr(self) -> str:
        return f"d_head={self.d_head}, max_seq_len={self.max_seq_len}, base={self.base}"
