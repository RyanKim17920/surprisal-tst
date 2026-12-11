# Why Smart Token Splitting Loses to Fixed-Size Bags in Token-Superposition Training

A controlled 24-run empirical & mechanistic study of **content-aware splitting** and **teacher-weighted superposition** for Nous Research's *Token-Superposition Training* ([TST, arXiv:2605.06546](https://arxiv.org/abs/2605.06546)).

### TL;DR
Everyone reading the TST paper immediately asks: *"Slicing text blindly every $s=6$ tokens feels hacky — wouldn't merging words, predictable phrases, or high-surprisal/semantic boundaries work better?"*

Across **24 controlled GPU runs** (64M modernized dense Transformer, 500M compute tokens, 30%/70% Phase-1/Phase-2 split, exact matched FLOPs, disjoint unseen Phase-2 FineWeb-Edu stream, 2.1M-token standard NTP eval):
1. **Every variable-length splitting strategy lost to fixed-$s$ TST** — including GPT-2 surprisal packing (`Cut-BEFORE` and `Cut-AFTER`), GPT-2 Layer-6 hidden-state cosine cuts (`Hidden-Cos AFTER`), zero-teacher word + PMI phrase merging, and histogram-matched random variable-$s$.
2. **Teacher-weighted *fixed-$s$* superposition also failed to beat uniform averaging** — backward surprisal weighting ($w_t = I_t^\beta$) hurt by `+0.013` to `+0.020` nats, and teacher forward-attention weighting ($w_t = \sum_{q \in \text{next } K} \text{Attn}(q \to t)$) tied uniform (`3.5465` vs. `3.5470`).
3. **Zero-teacher Bidirectional Power-Law TST** — adding symmetric input recency decay $w_k^{\text{in}} \propto (s-k)^{-0.75}$ alongside Nous's output power-law decay $w_j^{\text{out}} \propto j^{-1.25}$ — achieved the best loss across all 24 runs (`3.5429` vs. `3.5470`, `-0.0041` nats at 0% overhead), though the margin is small.

---

### Results

![Summary Comparison](assets/summary_comparison.png)

| Category | Run | `avg_s ± std` | P1 Train | **Final NTP Val** | vs. NTP (`3.5902`) |
|---|---|---:|---:|---:|---:|
| **Baseline** | Standard NTP (`s=1`) | `1.00 ± 0.00` | — | `3.5902` | `0.0000` |
| **Fixed-$s$** | Vanilla Fixed `s=6` (uniform MCE) | `6.00 ± 0.00` | `6.18` | `3.6081` | `+0.0179` |
| **Fixed-$s$** | Vanilla Fixed `s=3` (uniform MCE) | `3.00 ± 0.00` | `5.73` | `3.5527` | `-0.0375` |
| **Fixed-$s$** | Power-Law Fixed `s=12` ($\alpha=1.25$) | `12.00 ± 0.00` | `6.14` | `3.5902` | `0.0000` |
| **Fixed-$s$** | Power-Law Fixed `s=6` ($\alpha=1.25$, Nous) | `6.00 ± 0.00` | `5.69` | `3.5470` | `-0.0432` |
| **Fixed-$s$** | Power-Law Fixed `s=3` ($\alpha=1.25$) | `3.00 ± 0.00` | `5.27` | `3.5442` | `-0.0460` |
| **Variable Split** | Random Variable-$s$ ($\bar{s}=3$, `sqrt`+`tok`) | `2.95 ± 1.61` | `5.97` | `3.5687` | `-0.0215` |
| **Variable Split** | Teacher `Cut-BEFORE` ($\bar{s}=3$, power-law) | `2.94 ± 1.53` | `6.46` | `3.5721` | `-0.0181` |
| **Variable Split** | Teacher `Cut-BEFORE` ($\bar{s}=6$, power-law) | `5.89 ± 2.34` | `6.72` | `3.5780` | `-0.0122` |
| **Variable Split** | Teacher `Cut-AFTER` ($\bar{s}=3$, step 5334) | `2.95 ± 1.53` | `5.26` | `3.6490`* | `+0.0073` vs `fixed_s3`* |
| **Variable Split** | Hidden-Cos `AFTER` ($\bar{s}=3$, step 5334) | `3.04 ± 2.92` | `5.27` | `3.6669`* | `+0.0252` vs `fixed_s3`* |
| **Variable Split** | PMI Phrase (0-teacher, $\bar{s}=3$, step 5334) | `2.99 ± 2.27` | `6.05` | `3.7045`* | `+0.0539` vs `fixed_s3`* |
| **Weighted Fixed-$s$** | Surprisal Weight $\beta=0.5$ (`s=6`) | `6.00 ± 0.00` | `5.77` | `3.5692` | `-0.0210` |
| **Weighted Fixed-$s$** | Teacher Forward-Attn Weight (`s=6`) | `6.00 ± 0.00` | `5.47` | `3.5465` | `-0.0437` |
| **Weighted Fixed-$s$** | **Bidirectional Power-Law (`s=6`, $\gamma=0.75$)** | `6.00 ± 0.00` | `5.51` | **`3.5429`** | **`-0.0473`** |

*\*Matched step-5334 comparison against `fixed_s3_clean` (`3.6417` at step 5334). Full logs and JSONs are in `results_*/`.*

---

### Four Mechanistic Takeaways

![Mechanistic Diagnosis](assets/mechanistic_diagnosis.png)

1. **Conservation of Cross-Boundary Mutual Information (`Cut-BEFORE` vs. `Cut-AFTER`):**
   Packing predictable phrases *inside* bags (`pmi_phrase` or `Cut-BEFORE` surprisal) maximizes intra-bag cohesion, which necessarily minimizes **cross-bag mutual information** $I(B_i; B_{i+1})$ — placing every bag boundary right before an unguessable ~9-bit jump. Simply shifting the cut by 1 token (`Cut-AFTER`, so the surprising pivot *closes* bag $i$) slashed cross-boundary difficulty from `9.34 -> 5.23` bits and recovered **75% of the gap (`-0.0245` nats)** — yet still trailed `fixed` (`std = 0`).
2. **Jensen's Inequality on Variable-Bag MCE:**
   Under variable-bag MCE, the irreducible entropy floor across $N$ tokens is $\sum_i s_i \log s_i$, which by convexity is uniquely minimized at $s_1 = \dots = s_M = \bar{s}$ (fixed $s$). Switching to fixed-horizon power-law targets eliminates Jensen's penalty, but variable $s_i$ still introduces uneven token coverage (skipping tokens when $s_i > K$, double-supervising when $s_i < K$) and monotonic loss degradation with `std(s_i)`.
3. **Backward Surprisal $\neq$ Forward Predictive Value:**
   Weighting fixed-$s$ bags by backward surprisal $I_t = -\log_2 p(x_t \mid x_{<t})$ hurts (`+0.013` to `+0.020` nats) because low-surprisal syntactic tokens (`the`, `of`, `in`, `=`, `(`) carry critical *forward* predictive cues $I(x_t; x_{>t})$. Pure recency weighting $(s-k)^{-\gamma}$ captures that forward decay cleanly (`3.5429`) without teacher noise.
4. **Why Dynamic Chunking Works in BLT / H-Net, Not TST:**
   BLT and H-Net pair dynamic chunking with a learned **local encoder** (preserving intra-chunk order) and **local decoder** (supervising every intra-chunk token autoregressively). Once TST removes both to preserve zero-overhead Phase-2 BPE transfer, fixed-$s$ becomes structurally optimal for the bag-of-embeddings objective.

---

### Repository Structure & Reproduction

- `model.py` — Modernized dense Transformer (RoPE, QK-Norm, SwiGLU, Pre-RMSNorm, $1/\sqrt{2L}$ residual scaling) with vectorized ragged bag pooling, L2-normalized weighted superposition, true-token-position RoPE, and fixed-horizon power-law MCE.
- `bagger.py` — Pluggable baggers (`fixed`, `random`, `ngram`, `pmi_phrase`, `lm_full`, `lm_clause`, `lm_after`, `hidden_cos_after`) with vectorized O(V) word/clause LUTs and multiprocess packing.
- `train_pilot.py` — Matched-FLOPs 30%/70% Phase-1 $\to$ Phase-2 trainer parameterized in invariant physical token units.
- `score_4gpu.py`, `score_h6_4gpu.py`, `score_fwd_attn_4gpu.py` — Multi-GPU offline GPT-2 surprisal, layer-6 hidden cosine shift, and forward-attention scorers.
- `make_charts.py` — Reproduces both PNG figures directly from `results_*/`.
- `THEORY.md` — Information-weighted superposition distortion derivation and GPT-2 embedding SNR sweep.

```bash
# Quick CPU smoke test (runs in ~0.3s)
python3 train_pilot.py --smoke_test --mode fixed --target_s 6 --s_max 6 --fixed_horizon_k 6 --recency_gamma 0.75

# Reproduce charts from saved JSONs/logs
python3 make_charts.py

# Full 4-GPU Wave 6 run (FineWeb-Edu, 64M dense, 500M compute tokens)
bash run_wave6_fwd_attn.sh
```
