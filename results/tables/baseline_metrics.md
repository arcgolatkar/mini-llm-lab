# Baseline Metrics

Model: Baseline (LayerNorm + Learned Positional Embeddings + GELU FFN)
Config: `baseline`
Dataset: Tiny Shakespeare
Run: `python src/train/train.py --config baseline`

---

## Model Summary

| Parameter | Value |
|---|---|
| d_model | 256 |
| n_heads | 8 |
| n_layers | 4 |
| max_seq_len | 256 |
| ffn_type | gelu |
| norm_type | layernorm |
| use_rope | False |
| tie_weights | True |
| Total parameters | — |

---

## Training Results

| Step | Train Loss | Val Loss | Val PPL | Tokens/sec | LR |
|---|---|---|---|---|---|
| 200 | — | — | — | — | — |
| 500 | — | — | — | — | — |
| 1000 | — | — | — | — | — |
| 2000 | — | — | — | — | — |
| 5000 | — | — | — | — | — |

---

## Final Metrics

| Metric | Value |
|---|---|
| Best Val Loss | — |
| Best Val PPL @256 | — |
| Val PPL @512 (length gen) | — |
| Training time | — |
| Tokens/sec (avg) | — |

---

## Sample Generation

Prompt: `To be or not to be,`

```
[Paste generated text here after running generation.py]
```

---

*Fill in numbers after running: `python src/train/train.py --config baseline`*
