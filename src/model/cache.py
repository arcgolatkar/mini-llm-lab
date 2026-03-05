"""
cache.py — KV Cache for fast autoregressive generation

Stage 4 upgrade: eliminates redundant K/V recomputation during decoding.

Problem:
  During generation, the naive approach recomputes K and V for ALL past tokens
  on every new token step. For a sequence of length n, that's O(n) work per step
  → O(n²) total for generating n tokens.

Solution:
  Cache K and V from all previous steps. On each new step, only compute K and V
  for the *new* token, then concatenate with cached values.

  Result: O(1) attention computation per new token → O(n) total.

Memory tradeoff:
  Cache size = 2 × n_layers × batch × n_heads × seq_len × d_head × dtype_bytes
  For a 4-layer model, d_model=256, 8 heads, max_seq=512, batch=1, fp32:
    = 2 × 4 × 1 × 8 × 512 × 32 × 4 bytes ≈ 8 MB (tiny; scales with model size)

Architecture diagram:
  ┌─────────────────────────────────────────────────┐
  │  KVCache (holds state for one layer)            │
  │                                                 │
  │  cache_k: (batch, heads, max_seq, d_head)       │
  │  cache_v: (batch, heads, max_seq, d_head)       │
  │  cur_pos: int  ← pointer to next free slot      │
  └─────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class KVCache(nn.Module):
    """
    Key-Value cache for one Transformer layer.

    Pre-allocates fixed-size buffers for K and V to avoid repeated
    memory allocation during generation.

    Usage:
        cache = KVCache(batch_size=1, n_heads=8, max_seq_len=512, d_head=32)
        # On first call (prefill):
        k_full, v_full = cache.update(k_new, v_new)
        # On subsequent calls (decode steps):
        k_full, v_full = cache.update(k_new, v_new)  # k_new is (B, H, 1, d_head)

    Args:
        batch_size (int): Inference batch size.
        n_heads (int): Number of attention heads.
        max_seq_len (int): Maximum total sequence length (prompt + generated tokens).
        d_head (int): Per-head dimension.
        dtype: Tensor dtype (default: torch.float32).
    """

    def __init__(
        self,
        batch_size: int,
        n_heads: int,
        max_seq_len: int,
        d_head: int,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.cur_len = 0  # current filled length

        # Pre-allocated cache buffers — not parameters, not tracked by autograd
        cache_shape = (batch_size, n_heads, max_seq_len, d_head)
        self.register_buffer("cache_k", torch.zeros(cache_shape, dtype=dtype))
        self.register_buffer("cache_v", torch.zeros(cache_shape, dtype=dtype))

    def update(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Append new K and V slices, return the full K/V so far.

        Args:
            k_new: (batch, n_heads, new_tokens, d_head) — K for new token(s)
            v_new: (batch, n_heads, new_tokens, d_head) — V for new token(s)

        Returns:
            k_full: (batch, n_heads, cur_len + new_tokens, d_head)
            v_full: (batch, n_heads, cur_len + new_tokens, d_head)
        """
        new_len = k_new.shape[2]
        assert self.cur_len + new_len <= self.max_seq_len, (
            f"KV cache overflow: cur_len={self.cur_len}, new_len={new_len}, "
            f"max_seq_len={self.max_seq_len}"
        )

        # Write new K/V into the pre-allocated buffer
        self.cache_k[:, :, self.cur_len : self.cur_len + new_len, :] = k_new
        self.cache_v[:, :, self.cur_len : self.cur_len + new_len, :] = v_new
        self.cur_len += new_len

        # Return the filled portion of the buffer
        k_full = self.cache_k[:, :, : self.cur_len, :]
        v_full = self.cache_v[:, :, : self.cur_len, :]
        return k_full, v_full

    def reset(self):
        """Clear the cache (call between independent generation requests)."""
        self.cur_len = 0
        self.cache_k.zero_()
        self.cache_v.zero_()

    @property
    def filled_len(self) -> int:
        return self.cur_len

    def extra_repr(self) -> str:
        B, H, T, D = self.cache_k.shape
        return (
            f"batch={B}, n_heads={H}, max_seq_len={T}, d_head={D}, "
            f"filled={self.cur_len}/{T}"
        )


class KVCacheManager:
    """
    Manages one KVCache per Transformer layer.

    Usage:
        manager = KVCacheManager.build(
            n_layers=4, batch_size=1, n_heads=8, max_seq_len=512, d_head=32
        )
        # In generation loop:
        cache = manager[layer_idx]
        k_full, v_full = cache.update(k_new, v_new)

    Args:
        caches (list[KVCache]): One cache per layer.
    """

    def __init__(self, caches: list):
        self.caches = caches

    def __getitem__(self, layer_idx: int) -> KVCache:
        return self.caches[layer_idx]

    def __len__(self) -> int:
        return len(self.caches)

    def reset_all(self):
        """Reset all layer caches (call between different prompts)."""
        for cache in self.caches:
            cache.reset()

    @classmethod
    def build(
        cls,
        n_layers: int,
        batch_size: int,
        n_heads: int,
        max_seq_len: int,
        d_head: int,
        device: torch.device = None,
        dtype: torch.dtype = torch.float32,
    ) -> "KVCacheManager":
        """
        Convenience constructor to allocate all layer caches at once.

        Args:
            n_layers: Number of Transformer layers.
            batch_size: Inference batch size.
            n_heads: Number of attention heads.
            max_seq_len: Max total length (prompt + generation).
            d_head: Per-head dimension.
            device: Target device.
            dtype: Cache dtype (use torch.float16 / bfloat16 to save memory).

        Returns:
            KVCacheManager with n_layers KVCache objects.
        """
        caches = [
            KVCache(batch_size, n_heads, max_seq_len, d_head, dtype).to(device)
            for _ in range(n_layers)
        ]
        return cls(caches)
