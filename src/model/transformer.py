"""
transformer.py — Decoder-Only Transformer

This is the central model file. It wires together all components:
  - Token embedding + positional encoding (learned OR RoPE)
  - Multi-Head Causal Self-Attention (with optional RoPE, optional KV cache)
  - Feed-Forward Network (GELU or SwiGLU)
  - Normalization (LayerNorm or RMSNorm)
  - LM Head (linear projection → vocab logits)

Architecture (pre-norm, decoder-only):
  ┌──────────────────────────────────────────────┐
  │  For each Decoder Block:                     │
  │    residual = x                              │
  │    x = norm1(x)          ← pre-norm         │
  │    x = CausalSelfAttn(x) ← with causal mask │
  │    x = x + residual      ← residual add      │
  │    residual = x                              │
  │    x = norm2(x)                             │
  │    x = FFN(x)                               │
  │    x = x + residual                         │
  └──────────────────────────────────────────────┘

Config-driven: swap norm/ffn/pos_enc type via ModelConfig in configs.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

from .norms import get_norm
from .mlp import get_ffn
from .rope import RoPECache
from .cache import KVCache


# ─────────────────────────────────────────────────────────────────────────────
# Causal Self-Attention
# ─────────────────────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.

    Supports:
      - Learned positional embeddings (baseline): no modification to Q/K
      - RoPE (Stage 2+): rotates Q and K before computing attention

    Causal masking is enforced with an upper-triangular boolean mask.
    Attention scores for future positions are set to -inf before softmax.

    Args:
        d_model (int): Model dimension.
        n_heads (int): Number of attention heads.
        max_seq_len (int): Max sequence length (used to pre-build mask + RoPE table).
        dropout (float): Attention dropout probability.
        use_rope (bool): Whether to apply RoPE to Q and K.
        bias (bool): Whether to use bias in Q/K/V/out projections.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        dropout: float = 0.0,
        use_rope: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = math.sqrt(self.d_head)

        # Projection matrices
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask: upper triangular = True means "mask out" (future tokens)
        # Registered as buffer → saved in state_dict, moved with .to(device)
        mask = torch.ones(max_seq_len, max_seq_len, dtype=torch.bool).triu(diagonal=1)
        self.register_buffer("causal_mask", mask)  # (T, T)

        # Optional RoPE
        self.use_rope = use_rope
        if use_rope:
            self.rope = RoPECache(self.d_head, max_seq_len)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
            kv_cache: Optional KVCache for fast generation (Stage 4+).
                      If provided, only the LAST token in x is new (seq_len=1 in decode mode).
            start_pos: Starting position for RoPE (used with KV cache).

        Returns:
            output: (batch, seq_len, d_model)
        """
        B, T, C = x.shape

        # Compute Q, K, V — shape each: (B, T, d_model)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape to (B, n_heads, T, d_head)
        def split_heads(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q = split_heads(q)  # (B, H, T, d_head)
        k = split_heads(k)
        v = split_heads(v)

        # Apply RoPE to Q and K (NOT to V)
        if self.use_rope:
            q = self.rope(q, start_pos=start_pos)
            k = self.rope(k, start_pos=start_pos)

        # KV cache: append new K/V, get full sequence K/V
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)  # k: (B, H, cache_len + T, d_head)

        # Attention: (B, H, T, d_head) × (B, H, d_head, full_T) → (B, H, T, full_T)
        full_T = k.shape[2]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale  # (B, H, T, full_T)

        # Apply causal mask — only mask within the current query positions
        # During generation with KV cache, T=1, so we attend to all cached tokens
        if kv_cache is None:
            # Training / prefill: standard causal mask
            mask = self.causal_mask[:T, :T]  # (T, T)
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))
        # else: during single-token decoding with cache, no masking needed
        #       (the new token can attend to all cached past tokens)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values
        out = torch.matmul(attn_weights, v)  # (B, H, T, d_head)

        # Merge heads: (B, H, T, d_head) → (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        out = self.resid_dropout(self.out_proj(out))
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Transformer Decoder Block
# ─────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Single decoder block: Norm → Attention → Residual → Norm → FFN → Residual

    Uses pre-norm ordering (more stable than post-norm at larger scale).

    Args:
        d_model, n_heads, max_seq_len: passed to CausalSelfAttention.
        ffn_type: "gelu" | "swiglu"
        norm_type: "layernorm" | "rmsnorm"
        dropout: Applied inside attention and after FFN.
        use_rope: RoPE flag for attention.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        ffn_type: str = "gelu",
        norm_type: str = "layernorm",
        dropout: float = 0.0,
        use_rope: bool = False,
    ):
        super().__init__()

        self.norm1 = get_norm(norm_type, d_model)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            use_rope=use_rope,
        )
        self.norm2 = get_norm(norm_type, d_model)
        self.ffn = get_ffn(ffn_type, d_model, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        # Pre-norm attention + residual
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache, start_pos=start_pos)
        # Pre-norm FFN + residual
        x = x + self.ffn(self.norm2(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Full Decoder-Only Transformer
# ─────────────────────────────────────────────────────────────────────────────

class DecoderTransformer(nn.Module):
    """
    Decoder-only Transformer language model.

    Wires together:
      - Token embedding
      - Positional encoding (learned OR RoPE — RoPE is inside attention)
      - N × TransformerBlock
      - Final normalization
      - LM head (linear → vocab logits)

    Weight tying:
      LM head shares weights with token embedding (optional, saves params,
      often improves perplexity on small models).

    Args:
        vocab_size (int): Vocabulary size.
        d_model (int): Model dimension (embedding size).
        n_heads (int): Number of attention heads.
        n_layers (int): Number of decoder blocks.
        max_seq_len (int): Max sequence length.
        ffn_type (str): "gelu" | "swiglu"
        norm_type (str): "layernorm" | "rmsnorm"
        use_rope (bool): Use RoPE instead of learned positional embeddings.
        dropout (float): Dropout rate.
        tie_weights (bool): Tie LM head to token embedding.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        max_seq_len: int = 512,
        ffn_type: str = "gelu",
        norm_type: str = "layernorm",
        use_rope: bool = False,
        dropout: float = 0.1,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.use_rope = use_rope

        # Token embedding
        self.token_emb = nn.Embedding(vocab_size, d_model)

        # Positional encoding: only used in baseline (no RoPE)
        if not use_rope:
            self.pos_emb = nn.Embedding(max_seq_len, d_model)
        else:
            self.pos_emb = None  # RoPE is handled inside each attention layer

        self.emb_dropout = nn.Dropout(dropout)

        # Decoder stack
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                max_seq_len=max_seq_len,
                ffn_type=ffn_type,
                norm_type=norm_type,
                dropout=dropout,
                use_rope=use_rope,
            )
            for _ in range(n_layers)
        ])

        # Final normalization
        self.final_norm = get_norm(norm_type, d_model)

        # LM head: projects d_model → vocab_size
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: LM head reuses token embedding matrix
        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Xavier/scaled initialization following GPT-2 convention."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[list] = None,
        start_pos: int = 0,
    ):
        """
        Args:
            input_ids: (batch, seq_len) — token indices
            targets: (batch, seq_len) — next-token targets for loss computation.
                     If None, only returns logits.
            kv_caches: list of KVCache per layer (for fast generation, Stage 4+).
                       If None, no caching (training mode).
            start_pos: Starting position for RoPE + KV cache indexing.

        Returns:
            logits: (batch, seq_len, vocab_size)
            loss: scalar cross-entropy loss (if targets provided), else None
        """
        B, T = input_ids.shape
        device = input_ids.device

        # Token embeddings
        x = self.token_emb(input_ids)  # (B, T, d_model)

        # Positional embeddings (only in baseline, not RoPE mode)
        if self.pos_emb is not None:
            positions = torch.arange(start_pos, start_pos + T, device=device)
            x = x + self.pos_emb(positions)

        x = self.emb_dropout(x)

        # Pass through all decoder blocks
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x = block(x, kv_cache=cache, start_pos=start_pos)

        # Final norm + project to vocab
        x = self.final_norm(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute cross-entropy loss for next-token prediction
        loss = None
        if targets is not None:
            # Flatten for F.cross_entropy: (B*T, vocab_size) vs (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,  # allows masking padding if needed
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = None,
        use_kv_cache: bool = False,
    ) -> torch.Tensor:
        """
        Autoregressive generation with optional KV cache.

        Args:
            input_ids: (1, prompt_len) — starting prompt token ids
            max_new_tokens: How many new tokens to generate.
            temperature: Sampling temperature (lower = more greedy).
            top_k: If set, sample from top-k logits only.
            use_kv_cache: Whether to use KV cache for fast decoding.

        Returns:
            generated: (1, prompt_len + max_new_tokens) — full sequence
        """
        from .cache import KVCacheManager

        self.eval()
        device = input_ids.device

        kv_caches = None
        if use_kv_cache:
            n_heads = self.blocks[0].attn.n_heads
            d_head = self.blocks[0].attn.d_head
            kv_caches = KVCacheManager.build(
                n_layers=self.n_layers,
                batch_size=input_ids.shape[0],
                n_heads=n_heads,
                max_seq_len=self.max_seq_len,
                d_head=d_head,
                device=device,
            )
            # Prefill: process the full prompt
            _, _ = self.forward(input_ids, kv_caches=kv_caches.caches, start_pos=0)
            start_pos = input_ids.shape[1]
            tokens = input_ids
        else:
            start_pos = 0
            tokens = input_ids

        for step in range(max_new_tokens):
            # With KV cache: only feed the last token
            if use_kv_cache:
                input_slice = tokens[:, -1:]  # (1, 1)
                cur_start = start_pos + step
            else:
                # Without KV cache: re-feed the whole sequence (crop to max_seq_len)
                input_slice = tokens[:, -self.max_seq_len:]
                cur_start = 0

            logits, _ = self.forward(
                input_slice,
                kv_caches=kv_caches.caches if use_kv_cache else None,
                start_pos=cur_start,
            )

            # Get logits at the last position
            next_logits = logits[:, -1, :] / temperature  # (1, vocab_size)

            # Top-k filtering
            if top_k is not None:
                topk_vals, _ = torch.topk(next_logits, k=top_k)
                threshold = topk_vals[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
            tokens = torch.cat([tokens, next_token], dim=1)

        return tokens

    def num_parameters(self, only_trainable: bool = True) -> int:
        """Count model parameters."""
        if only_trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
