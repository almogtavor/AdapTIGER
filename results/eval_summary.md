# AdapTIGER 12-model evaluation snapshot

Eval job **276670** (running on n-205) is re-evaluating all 12 AdapTIGER variants with the `pos_bias_scale` fix at [audio_test.py:229-233](../audio_test.py#L229-L233) (sets `model._current_epoch = 10**6` so `schedule_epoch` reaches end-of-schedule on every forward).

Order: 6 Conv2d+GELU first (current `sfc.py`), then sfc.py is swapped to `sfc_v19.py` and the 6 Conv1d models are evaluated.

Source: `results/table_test.csv` and `results/table_validation.csv` (overwritten in-place by `audio_test.py`).

## Current results

"Epoch" = epoch of the checkpoint inside `best_model.pth` (lowest val_loss seen across the full chained training, from `best_k_models.json`). The eval CSV's `epochs` column is misleading because it parses only the first SLURM job's log — it caps at the first 24h slot rather than the full chain.

Params / MACs / ckpt size come from the eval CSV (`audio_test.py` computes MACs per second of audio via ptflops on a 1-channel 16 kHz input).

| # | Variant | Seed | Exp dir | Params | MACs (G/s) | Ckpt (MB) | Epoch | Eff rank / 67 | TEST SI-SDRi (dB) | TEST SDRi (dB) | VAL SI-SDRi (dB) | VAL SDRi (dB) | Eval status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0a | Baseline TIGER (3s) | 1337 | TIGER-Baseline-3s-209593 | 821,932 | 15.48 | 3.4 | 46 | — (no SFC) | 11.64 ± 2.53 | 12.17 ± 2.32 | 12.34 ± 2.48 | 12.84 ± 2.28 | N/A |
| 0b | Baseline TIGER (3s) | 1338 | TIGER-Baseline-3s-197127 | 821,932 | 15.48 | 3.4 | 74 | — (no SFC) | **13.14 ± 2.24** | 13.64 ± 2.05 | **13.85 ± 2.25** | 14.30 ± 2.05 | N/A |
| 0c | Baseline TIGER (3s) | 1339 | TIGER-Baseline-3s-214894 | 821,932 | 15.48 | 3.4 | 26 | — (no SFC) | 11.56 ± 2.52 | 12.09 ± 2.29 | 12.21 ± 2.50 | 12.70 ± 2.31 | N/A |
| 1 | clean-2dGELU | 1337 | AdapTIGER-clean-2dGELU-237381 | 702,417 | 16.28 | 2.8 | 53 | 3.42 | **12.32 ± 2.34** | 12.86 ± 2.07 | **12.99 ± 2.35** | 13.47 ± 2.11 | ✅ FIXED |
| 2 | clean-2dGELU | 1338 | AdapTIGER-clean-2dGELU-237382 | 702,417 | 16.28 | 2.8 | 53 | 3.80 | **12.97 ± 2.33** | 13.45 ± 2.09 | **13.66 ± 2.31** | 14.09 ± 2.08 | ✅ FIXED |
| 3 | clean-2dGELU | 1339 | AdapTIGER-clean-2dGELU-237383 | 702,417 | 16.28 | 2.8 | 53 | 3.40 | **12.26 ± 2.32** | 12.80 ± 2.05 | **12.90 ± 2.38** | 13.39 ± 2.12 | ✅ FIXED |
| 4 | reg-2dGELU   | 1337 | AdapTIGER-reg-2dGELU-237387   | 702,417 | 16.28 | 4.8 | 26 | 16.99 | **11.39 ± 2.47** | 12.00 ± 2.19 | **12.08 ± 2.48** | 12.64 ± 2.21 | ✅ FIXED |
| 5 | reg-2dGELU   | 1338 | AdapTIGER-reg-2dGELU-237384   | 702,417 | 16.28 | 4.8 | 25 | 19.00 | **10.74 ± 2.48** | 11.38 ± 2.19 | **11.34 ± 2.53** | 11.92 ± 2.27 | ✅ FIXED |
| 6 | reg-2dGELU   | 1339 | AdapTIGER-reg-2dGELU-237385   | 702,417 | 16.28 | 4.8 | 25 | 20.19 | **10.95 ± 2.35** | 11.55 ± 2.13 | **11.55 ± 2.52** | 12.10 ± 2.28 | ✅ FIXED |
| 7 | clean (Conv1d) | 1337 | AdapTIGER-clean-v2-219484 | 695,889 | 16.07 | 2.8 | 124 | 3.81 | **13.36 ± 2.35** | 13.87 ± 2.07 | **14.08 ± 2.30** | 14.52 ± 2.06 | ✅ FIXED |
| 8 | clean (Conv2d single) | 1338 | AdapTIGER-clean-v2-221252 | 693,169 | 15.98 | 2.8 | 52 | 2.10 | **12.18 ± 2.49** | 12.79 ± 2.13 | **12.89 ± 2.48** | 13.42 ± 2.15 | ✅ FIXED |
| 9 | clean (Conv2d single) | 1339 | AdapTIGER-clean-v2-225108 | ~695K | ~16.0 | 2.8 | 15 (last.ckpt) | 2.06 | **10.25 ± 2.54** | 10.92 ± 2.31 | **10.87 ± 2.68** | 11.50 ± 2.43 | ✅ FIXED (low-train) |
| 10 | reg (Conv1d) | 1337 | TIGER-SFC-v19-3s-219188 | 695,889 | 16.07 | 4.8 | 79 | 24.10 | **12.91 ± 2.41** | 13.47 ± 2.09 | **13.60 ± 2.38** | 14.10 ± 2.09 | ✅ FIXED |
| 11 | reg (Conv1d) | 1338 | TIGER-SFC-v19-3s-219189 | 695,889 | 16.07 | 4.8 | 80 | 24.61 | **12.73 ± 2.31** | 13.24 ± 2.07 | **13.40 ± 2.30** | 13.86 ± 2.09 | ✅ FIXED |
| 12 | reg (Conv1d) | 1339 | TIGER-SFC-v19-3s-219190 | 695,889 | 16.07 | 4.8 | 76 | 25.73 | **12.65 ± 2.36** | 13.16 ± 2.13 | **13.38 ± 2.28** | 13.83 ± 2.10 | ✅ FIXED |

(*) row 9 has only `last.ckpt` at epoch 15 — never produced a `best_k_models.json`. The eval12 script will build a synthetic `best_model.pth` from it; params/MACs values pending eval.

### Param / MAC summary (per architecture)

| Architecture | Params | MACs (G/s) | Ckpt (MB clean / reg) |
|---|---|---|---|
| Baseline TIGER | 821,932 | 15.48 | 3.4 |
| AdapTIGER Conv1d | 695,889 (≈ −15.3%) | 16.07 (+3.8%) | 2.8 / 4.8 |
| AdapTIGER 2dGELU | 702,417 (≈ −14.5%) | 16.28 (+5.2%) | 2.8 / 4.8 |

The +3–5% MACs comes from the SFC encoder/decoder cross-attention; the −15% params comes from collapsing 134 per-band modules into shared cross-attention. The 2.8 vs 4.8 MB ckpt gap between `clean` and `reg` is because reg checkpoints store auxiliary buffers (adaptivity buffer of 12 attention snapshots, SIGReg projection vectors).

Std after `±` is the std across the 4604 val / 2650 test samples (per-sample dispersion), not seed std.

"Eff rank / 67" is the entropy effective rank of the 67 × d_inner post-FFN band feature matrix (SVD singular-value entropy), taken at the best epoch from the training log's `band_eff_rank_epoch` field. Max is 67 (one independent feature per band); lower = more band collapse. Clean variants collapse to ~2–4 without the aux losses; reg variants are pushed to ~17–26 by the collapse/SIGReg/smoothness terms. Baseline TIGER has no SFC so this metric doesn't apply (paper reported 56.3/67 via a separate offline analysis on baseline per-band outputs).

## Per-variant aggregates (where all 3 seeds have FIXED numbers)

| Variant | Mean TEST SI-SDRi | Mean VAL SI-SDRi |
|---|---|---|
| Baseline TIGER (3 seeds) | **12.11** | **12.80** |
| clean-2dGELU (3 seeds) | **12.52** | **13.18** |
| reg-2dGELU (3 seeds) | **11.03** | **11.66** |
| clean old (3 seeds, mixed Conv1d/Conv2d-single) | **11.93** | **12.61** |
| ↳ clean-Conv1d s1337 (ep 124) | 13.36 | 14.08 |
| ↳ clean-Conv2d-single s1338 (ep 52) | 12.18 | 12.89 |
| ↳ clean-Conv2d-single s1339 (ep 15, undertrained) | 10.25 | 10.87 |
| reg-Conv1d (3 seeds, ep 76–80) | **12.76** | **13.46** |

## Notes

- All 4 training jobs (`276248–276251`) are still running — the eval uses `best_model.pth`, which is rewritten only when training finishes via `audio_train.py:408-409`. So even after eval12 completes, the **clean-2dGELU and reg-2dGELU rows here reflect the previous completed training run, not the in-flight one**. The current jobs (now at clean ep ≈58, reg ep ≈33) will produce a new best_model.pth at job end.
- Pre-fix eval consistently underestimated by ~3–4 dB SI-SDRi (verified for clean-2dGELU-1337: 8.97 → 12.99 VAL SI-SDRi). Other "stale" rows in this table are still using pre-fix numbers and will be replaced as eval12 progresses.

This file is a snapshot — re-run after eval12 finishes for the complete fixed numbers.
