# Experiments Log — mini-llm-lab

All experiments use the same base model: 4 layers · d_model=256 · 8 heads · seq_len=256 · batch=32 · Tiny Shakespeare.

---

## Stage 0 — Baseline

**Config:** `baseline` (LayerNorm + learned pos emb + GELU FFN)

**Command:**
```bash
python src/train/train.py --config baseline
```

**Results:** *(fill in after running)*

| Metric | Value |
|---|---|
| Train loss (final) | — |
| Val loss | — |
| Val PPL @256 | — |
| Tokens/sec | — |
| Training time | — |
| Parameters | — |

**Sample generation:**
```
> To be or not to be,
[paste generated text here]
```

**Notes:**
- Baseline to compare all future upgrades against.

---

## Stage 1 — RMSNorm

**Config:** `rmsnorm` (RMSNorm + learned pos emb + GELU FFN)

**Command:**
```bash
python src/train/train.py --config rmsnorm
```

**Results:** *(fill in after running)*

| Metric | Baseline | + RMSNorm | Delta |
|---|---|---|---|
| Val PPL @256 | — | — | — |
| Tokens/sec | — | — | — |
| Train stability (spikes?) | — | — | — |

**Key observation:** RMSNorm removes mean subtraction and the bias term.
In practice it's numerically close to LayerNorm but slightly faster.

---

## Stage 2 — RoPE (Rotary Position Embeddings)

**Config:** `rope` (RMSNorm + RoPE + GELU FFN)

**Command:**
```bash
python src/train/train.py --config rope
```

**Length Generalization Experiment:**
```bash
# Evaluate at training length AND beyond
python src/eval/perplexity.py \
    --checkpoint results/checkpoints/baseline_final.pt \
    --seq_lens 256 512

python src/eval/perplexity.py \
    --checkpoint results/checkpoints/rope_final.pt \
    --seq_lens 256 512
```

**Results:** *(fill in after running)*

| Model | Val PPL @256 | Val PPL @512 | PPL increase |
|---|---|---|---|
| Baseline (learned pos) | — | — | — |
| + RoPE | — | — | — |

**Key observation:**
RoPE should degrade less when evaluated beyond the training sequence length.
The learned positional embeddings can't generalize to position indices they've
never seen during training. RoPE's relative encoding is more naturally
length-agnostic.

---

## Stage 3 — SwiGLU

**Config:** `swiglu` (RMSNorm + RoPE + SwiGLU)

**Command:**
```bash
python src/train/train.py --config swiglu
```

**Results:** *(fill in after running)*

| Metric | RoPE+RMSNorm | + SwiGLU | Delta |
|---|---|---|---|
| Val PPL @256 | — | — | — |
| Tokens/sec | — | — | — |
| Parameters | — | — | — |

**Key observation:**
SwiGLU uses a gating mechanism: `output = (SiLU(W1·x) ⊗ W2·x) · W3`.
The gate (W2·x) learns to suppress or amplify information selectively.
Typical observation: slight PPL improvement with similar or marginally
slower throughput (due to 3 matmuls instead of 2).

---

## Stage 4 — KV Cache

**Command:**
```bash
python bench/kv_cache_bench.py
```

**Results:** *(fill in after running)*

| Mode | ms/token | Total ms (128 tokens) | Speedup |
|---|---|---|---|
| No KV Cache | — | — | 1× |
| With KV Cache | — | — | —× |

**Key observation:**
Without KV cache, generating token n requires recomputing K and V for all
n-1 previous tokens → cost grows O(n) per step → O(n²) total.

With KV cache, only K and V for the *new* token are computed → O(1) per step
→ O(n) total. The speedup grows with sequence length.

---

## Stage 5 — Engineering Bundle

**Config:** `modern`

**Features added:**
- [ ] Mixed precision (bfloat16)
- [ ] Gradient clipping
- [ ] Checkpoint save/resume
- [ ] Config-driven reproducible runs
- [ ] torch.compile() (optional)
- [ ] Weight tying

**Commands:**
```bash
# Train modern config with bf16
python src/train/train.py --config modern --dtype bfloat16

# Resume from checkpoint
python src/train/train.py --config modern --resume_from results/checkpoints/modern_step1000.pt

# Run full benchmark
python bench/speed_bench.py --configs baseline rmsnorm rope swiglu modern
```

---

## Final Comparison Table

*(Run all experiments, then fill this in)*

| Model Variant | Val PPL @256 | Val PPL @512 | Tokens/sec (train) | ms/token (gen) |
|---|---|---|---|---|
| Baseline (LN + learned pos + GELU) | — | — | — | — |
| + RMSNorm | — | — | — | — |
| + RoPE | — | — | — | — |
| + SwiGLU | — | — | — | — |
| + KV Cache | — | — | — | — |

---

## How to Reproduce All Results

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all variants (sequential)
python src/train/train.py --config baseline
python src/train/train.py --config rmsnorm
python src/train/train.py --config rope
python src/train/train.py --config swiglu

# 3. Evaluate perplexity at multiple lengths
for config in baseline rmsnorm rope swiglu; do
  python src/eval/perplexity.py \
    --checkpoint results/checkpoints/${config}_*.pt \
    --seq_lens 256 512
done

# 4. KV cache benchmark
python bench/kv_cache_bench.py

# 5. Training speed benchmark
python bench/speed_bench.py
```

All results are saved to `results/tables/` as JSON files.
