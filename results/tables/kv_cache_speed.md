# KV Cache Speed Benchmark Results

Benchmark: `python bench/kv_cache_bench.py`

---

## Setup

| Parameter | Value |
|---|---|
| Model config | swiglu (modern block) |
| d_model | 256 |
| n_heads | 8 |
| n_layers | 4 |
| Prompt length | 32 tokens |
| Generated tokens | 128 |
| Device | — |
| dtype | float32 |

---

## Results

| Mode | avg ms/token | Total ms (128 tokens) | Peak Memory |
|---|---|---|---|
| No KV Cache (naive recompute) | — | — | — |
| With KV Cache | — | — | — |
| **Speedup** | **—×** | | |

---

## Why KV Cache Helps

**Without KV cache:**
- At step t, recompute K and V for tokens 0…t
- Cost per step: O(t)
- Total cost for T tokens: O(T²)

**With KV cache:**
- Pre-allocate `(batch, heads, max_seq, d_head)` buffer
- At step t, compute K, V only for token t
- Append to buffer, attend over full buffer
- Cost per step: O(1)
- Total cost for T tokens: O(T)

Expected speedup grows with sequence length — much more dramatic at
seq_len=512, 1024 than at 128.

---

*Fill in numbers after running: `python bench/kv_cache_bench.py`*
