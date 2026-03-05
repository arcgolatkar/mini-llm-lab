# 🧠 mini-llm-lab — Transformer From Scratch → Modern LLM Block

> A hands-on journey from a bare-bones decoder-only Transformer to a modern LLM building block — built one upgrade at a time, with measurable experiments at every step.

---

## 🎯 What This Repo Is

This project documents my incremental implementation and study of modern Transformer internals. Starting from a minimal decoder-only architecture, each stage introduces one key component from today's LLMs (LLaMA, Mistral, GPT-4, etc.), paired with experiments showing *why* it matters.

**Stack:** Python · PyTorch · character/BPE tokenizer · Tiny Shakespeare / WikiText-2

---

## 🗺️ Upgrade Roadmap

| Stage | Change | Key Concept |
|-------|--------|-------------|
| **v0** | Baseline decoder-only Transformer | Token emb + learned pos emb + MHA + GELU FFN + LayerNorm |
| **v1** | Replace LayerNorm → RMSNorm | Simpler, faster normalization |
| **v2** | Replace learned pos emb → RoPE | Rotary position encodings for length generalization |
| **v3** | Replace GELU FFN → SwiGLU | Gated MLP used in LLaMA/PaLM |
| **v4** | KV Cache for generation | Fast autoregressive decoding |
| **v5** | Engineering bundle | Mixed precision, checkpointing, reproducibility, config system |

---

## 📊 Results Table

> Numbers from a small training run: 4 layers · d_model=256 · 8 heads · seq_len=256 · batch=32

| Model Variant | Val PPL @256 | Val PPL @512 | Tokens/sec (train) | ms/token (gen) |
|---|---|---|---|---|
| Baseline (LN + learned pos + GELU) | — | — | — | — |
| + RMSNorm | — | — | — | — |
| + RoPE | — | — | — | — |
| + SwiGLU | — | — | — | — |
| + KV Cache | — | — | — | — |

*Fill in numbers after running experiments. See [`results/tables/`](results/tables/) for detailed logs.*

---

## 🏗️ Repo Structure

```
mini-llm-lab/
├── README.md
├── requirements.txt
├── src/
│   ├── model/
│   │   ├── transformer.py    # Main decoder-only Transformer
│   │   ├── rope.py           # Rotary Position Embeddings (RoPE)
│   │   ├── norms.py          # LayerNorm + RMSNorm
│   │   ├── mlp.py            # GELU FFN + SwiGLU
│   │   └── cache.py          # KV Cache for fast generation
│   ├── data/
│   │   ├── dataset.py        # Dataset loading + batching
│   │   └── tokenizer.py      # Character-level & BPE tokenizer
│   ├── train/
│   │   ├── train.py          # Training loop
│   │   └── configs.py        # Model + training hyperparameters
│   └── eval/
│       ├── perplexity.py     # Perplexity evaluation
│       └── generation.py     # Text generation + sampling
├── bench/
│   ├── speed_bench.py        # Training throughput benchmark
│   └── kv_cache_bench.py     # KV cache generation benchmark
├── notebooks/
│   └── walkthrough.ipynb     # Interactive concept walkthrough
├── results/
│   ├── tables/
│   │   ├── baseline_metrics.md
│   │   ├── kv_cache_speed.md
│   │   └── final_comparison.md
│   └── plots/
│       └── rope_length_generalization.png  (generated after Stage 2)
└── docs/
    ├── design.md             # Architecture decisions + diagrams
    └── experiments.md        # Per-stage experiment notes
```

---

## 🚀 How to Run

### Install

```bash
git clone <your-repo-url>
cd mini-llm-lab
pip install -r requirements.txt
```

### Train — Stage 0 Baseline

```bash
python src/train/train.py --config baseline
```

### Train — With RoPE

```bash
python src/train/train.py --config rope
```

### Train — With SwiGLU

```bash
python src/train/train.py --config swiglu
```

### Run KV Cache Benchmark

```bash
python bench/kv_cache_bench.py
```

### Run Speed Benchmark

```bash
python bench/speed_bench.py
```

### Evaluate Perplexity

```bash
python src/eval/perplexity.py --checkpoint results/checkpoints/baseline_final.pt
```

### Generate Text

```bash
python src/eval/generation.py --checkpoint results/checkpoints/baseline_final.pt --prompt "To be or not to be"
```

---

## 🔬 Design Notes

### Architecture Diagram (ASCII)

```
Input Tokens
     │
     ▼
Token Embedding + Positional Encoding
     │
     ▼
┌─────────────────────────┐
│  Decoder Block × N      │
│  ┌───────────────────┐  │
│  │  Norm (LN/RMS)    │  │
│  │  Causal MHA       │  │  ← RoPE applied to Q,K (Stage 2+)
│  │  + Residual       │  │
│  ├───────────────────┤  │
│  │  Norm (LN/RMS)    │  │
│  │  FFN (GELU/SwiGLU)│  │  ← SwiGLU upgrade (Stage 3+)
│  │  + Residual       │  │
│  └───────────────────┘  │
└─────────────────────────┘
     │
     ▼
Final Norm
     │
     ▼
LM Head (linear → vocab logits)
     │
     ▼
Cross-Entropy Loss (next-token prediction)
```

### Key Design Choices

- **Pre-norm** ordering (norm before attention/FFN) — more stable than post-norm
- **Causal masking** via upper-triangular mask — decoder-only autoregressive
- **Weight tying** — LM head shares weights with token embedding (optional, Stage 5)
- **Config-driven** — all hyperparams in `src/train/configs.py`, no magic numbers in code

---

## 📐 Concepts Explained

### RMSNorm (Stage 1)
Instead of LayerNorm's `(x - mean) / std * γ + β`, RMSNorm simplifies to `x / RMS(x) * γ`.  
No mean subtraction → faster, used in LLaMA, Mistral, Gemma.

### RoPE (Stage 2)
Instead of adding a fixed/learned positional vector to embeddings, RoPE *rotates* Q and K vectors by an angle proportional to their position. The dot product Q·K naturally encodes *relative* position — giving better length generalization.

### SwiGLU (Stage 3)
`FFN(x) = (SiLU(W1·x) ⊗ W2·x) · W3`  
The gate (W2·x) controls how much information flows through, acting as a learned filter. Used in PaLM, LLaMA, Mistral.

### KV Cache (Stage 4)
During autoregressive generation, K and V tensors for all past tokens are recomputed every step in the naive approach. KV cache stores them — reducing per-token compute from O(n) to O(1) per new token.

---

## ⚠️ Limitations & Next Steps

- Small scale — this is a learning project, not a production LM
- No FlashAttention (would be Stage 6)
- No distributed training (FSDP/DeepSpeed would be Stage 7)
- Dataset is tiny — Tiny Shakespeare / WikiText-2
- No RLHF or instruction tuning

**Possible extensions:**
- Flash Attention 2 integration
- Grouped Query Attention (GQA)
- Sliding window attention
- Speculative decoding

---

## 📚 References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al.
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — SwiGLU
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- [Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT) — inspiration

---

*Built as part of my [Upskill / Transformers](https://github.com/architgolatkar/arc) learning series.*
