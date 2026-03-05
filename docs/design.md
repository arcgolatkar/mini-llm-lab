# Architecture Design — mini-llm-lab

## Overview

This document explains every design choice in the mini-llm-lab Transformer implementation.
It is meant to be readable by anyone learning about LLMs, not just the author.

---

## 1. Why Decoder-Only?

Modern autoregressive LLMs (GPT, LLaMA, Mistral, Gemma) are all **decoder-only**.
They predict the next token given all previous tokens — this is called **causal language modeling**.

The original 2017 Transformer had both an encoder and decoder.
- Encoder: sees the full input (used in BERT, sentence embedding models)
- Decoder: generates output left-to-right
- Encoder-Decoder: used in translation, summarization (T5, BART)

For learning how LLMs work, decoder-only is the clearest and most relevant choice.

---

## 2. Architecture Diagram

```
Input token IDs: [w1, w2, w3, ..., wT]
         │
         ▼
  ┌─────────────────────────────────────────────────┐
  │  Token Embedding          (vocab → d_model)     │
  │  + Positional Encoding    (learned OR RoPE)     │
  │  + Embedding Dropout                            │
  └─────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────┐  ┐
  │  Pre-Norm (LayerNorm or RMSNorm)                │  │
  │       ↓                                         │  │
  │  Causal Multi-Head Self-Attention               │  │  × N layers
  │    - Q, K, V projections (d_model → d_model)   │  │
  │    - RoPE on Q and K  (Stage 2+)               │  │
  │    - Causal mask (future tokens → -∞)          │  │
  │    - Softmax attention weights                  │  │
  │    - Output projection                          │  │
  │  + Residual connection                          │  │
  │       ↓                                         │  │
  │  Pre-Norm (LayerNorm or RMSNorm)                │  │
  │       ↓                                         │  │
  │  Feed-Forward Network                           │  │
  │    - GELU: Linear → GELU → Linear  (baseline)  │  │
  │    - SwiGLU: gate × value → Linear (Stage 3+)  │  │
  │  + Residual connection                          │  │
  └─────────────────────────────────────────────────┘  ┘
         │
         ▼
  Final Norm (LayerNorm or RMSNorm)
         │
         ▼
  LM Head (d_model → vocab_size)
         │
         ▼
  Logits → Cross-Entropy Loss (training)
        OR  Softmax → Sample next token (inference)
```

---

## 3. Pre-Norm vs Post-Norm

**Post-norm** (original Transformer): `x = LayerNorm(x + sublayer(x))`
**Pre-norm** (modern LLMs): `x = x + sublayer(LayerNorm(x))`

We use **pre-norm** because:
- More stable training, especially at larger scale
- Allows higher learning rates
- Gradients flow more cleanly through the residual path
- Used in GPT-2, LLaMA, Mistral, Gemma

---

## 4. Causal Masking

The attention score matrix is (T × T) where entry [i, j] = how much token i
attends to token j. We set all entries where j > i to **−∞** before softmax,
so those positions receive 0 weight after softmax.

```
T=4 sequence, causal mask:

     j=0  j=1  j=2  j=3
i=0 [  0, -inf, -inf, -inf ]   ← token 0 sees only itself
i=1 [  0,   0,  -inf, -inf ]   ← token 1 sees 0, 1
i=2 [  0,   0,    0,  -inf ]   ← token 2 sees 0, 1, 2
i=3 [  0,   0,    0,    0  ]   ← token 3 sees all
```

---

## 5. Weight Tying

The LM head (`d_model → vocab_size`) shares weights with the token embedding
(`vocab_size → d_model`). This is the same weight matrix, transposed.

Benefits:
- Saves `vocab_size × d_model` parameters (e.g., ~3.3M for vocab=65K, d=512)
- Often improves perplexity on small models
- Used in GPT-2, most character-level models

Controlled by `tie_weights=True` in `ModelConfig`.

---

## 6. Stage-by-Stage Changes

### Baseline (Stage 0)
- LayerNorm after each sublayer
- Learned positional embeddings added to token embeddings
- Standard GELU 2-layer FFN

### Stage 1: RMSNorm
- Replace `LayerNorm` with `RMSNorm`
- No mean subtraction, no bias term in the norm
- Slightly faster; numerically similar quality

### Stage 2: RoPE
- Remove learned positional embedding table
- Apply rotation to Q and K inside each attention head
- Rotation angle ∝ position index × frequency band
- Benefit: relative position encoding → length generalization

### Stage 3: SwiGLU
- Replace `GELU FFN` with `SwiGLU`
- Three weight matrices instead of two
- Hidden dim reduced to `2/3 × 4 × d_model` to keep param count similar
- Gating allows selective information flow

### Stage 4: KV Cache
- Pre-allocate `(batch, heads, max_seq, d_head)` tensors per layer
- During generation: only compute K, V for the new token
- Append to cache, attend over full cached history
- O(n²) → O(n) total compute for generating n tokens

---

## 7. Hyperparameter Choices

| Param | Value | Why |
|---|---|---|
| d_model | 256 | Small enough to train on CPU/MPS; scales up easily |
| n_heads | 8 | d_head = 32, standard ratio |
| n_layers | 4 | Shallow model, fast iteration |
| max_seq_len | 256 | Fits in memory; 512 used for length gen test |
| FFN expansion | 4× (GELU), ~2.67× (SwiGLU) | Keeps param counts comparable |
| Dropout | 0.1 | Light regularization for small data |
| LR | 3e-4 + cosine | AdamW standard for Transformers |
| Grad clip | 1.0 | Prevents gradient explosions |

---

*Updated as each stage is implemented. See `docs/experiments.md` for per-stage results.*
