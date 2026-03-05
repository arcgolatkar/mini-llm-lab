# Final Comparison — All Model Variants

Dataset: Tiny Shakespeare · seq_len=256 training · 5000 steps · batch=32

---

## Perplexity + Throughput

| Model Variant | Val PPL @256 | Val PPL @512 | Tokens/sec (train) | ms/token (gen) | Params |
|---|---|---|---|---|---|
| Baseline (LN + learned pos + GELU) | — | — | — | — | — |
| + RMSNorm | — | — | — | — | — |
| + RoPE | — | — | — | — | — |
| + SwiGLU | — | — | — | — | — |
| + KV Cache (gen speed) | — | — | — | — | — |

---

## Key Takeaways

*(Fill in after experiments)*

1. **RMSNorm vs LayerNorm**: PPL change __, speed change __
2. **RoPE vs learned pos**: PPL at 256 __, PPL at 512 __ (length generalization)
3. **SwiGLU vs GELU**: PPL change __, speed change __
4. **KV Cache**: __× speedup at 128 generated tokens

---

## Commands Used

```bash
python src/train/train.py --config baseline
python src/train/train.py --config rmsnorm
python src/train/train.py --config rope
python src/train/train.py --config swiglu
python bench/kv_cache_bench.py
python bench/speed_bench.py
```

---

*Fill in numbers after running all experiments. See `docs/experiments.md` for detailed notes.*
