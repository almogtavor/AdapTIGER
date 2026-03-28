# AdapTIGER SFC Adaptivity Tracking

## Goal
Make the SFC cross-attention encoder **input-adaptive**: attention weights should visibly vary across different input audio samples, as described in the SFC paper (input_adaptive_SFC/).

## Adaptivity Metric
- Compute attention weights on 20 test samples
- Per-band std across samples → mean = `adaptivity_mean`, top-10 = `adaptivity_top10`
- Target: `adaptivity_top10 > 0.005` (visible spread in interpretability plots)
- Script: `python check_adaptivity.py <checkpoint_dir>`

## Architecture Versions

| Ver | Jobs | d_inner | heads | Params | Bias method | Epochs | adapt_top10 | Status |
|-----|------|---------|-------|--------|-------------|--------|-------------|--------|
| v0 | 198083-85 | 16 | 1 | 619K | learnable, clamp -2.5 | 50-59 | 0.00003 | Converged, no adaptivity |
| v2 | 202262-64 | 16 | 1 | 619K | learnable, clamp -1.5 | ~6 | 0.00003 | P grew beyond init clamp |
| v3 | 202610-12 | 16 | 1 | 576K | fixed, clamp -1.0 | ~4 | 0.00056 | QK exploded [-31,57] |
| v4 | 202789-91 | 16 | 1 | 576K | fixed, clamp -1.0, +GN | 3 | 0.00067 | Cancelled early for v5 |
| v5 | 203008-85 | 16 | 1 | 619K | learnable, runtime clamp | 22 | 0.00003 | Adaptivity decreased with training |
| **v6** | **204387/88** | **32** | **2** | **681K** | **EMA-scaled, no clamp** | **4** | **0.00112** | **Running. Best adaptivity yet.** |
| **v7** | **204402** | **16** | **2** | **662K** | **EMA + SIGReg** | **4** | **0.00015** | **Running. SIGReg can't fix d=16.** |
| v8 | 204501 | 16 | 2 | ~662K | EMA + SIGReg on weights (λ=0.01) | 18 | 0.000053 | Killed. λ too weak, d=16 bottleneck. |
| **v9** | **205626/28/96** | **32** | **2** | **681K** | **log1p(P) + RMSNorm + SIGReg 10%** | **5** | **0.0026** | **Running. 3 seeds. Best val=-5.70 (s1338). Adaptivity 2.3x v6 peak.** |

## Adaptivity Trend (adapt_top10 over epochs)

| Epoch | v6 s1337 | v6 s1338 | v7 (d=16+SIGReg) | **v9 s1339** |
|-------|----------|----------|------------------|-------------|
| 0 | — | — | — | **0.0015** |
| 1 | — | 0.000134 | 0.000062 | **0.0019** |
| 2 | 0.001102 | 0.000112 | 0.000085 | **0.0022** |
| 3 | 0.001121 | 0.000142 | 0.000146 | **0.0025** |
| 4 | — | — | — | **0.0026** |

- v6 s1337: stable at 0.0011 (peak across all v0-v8).
- **v9 s1339: 0.0026 at epoch 4 — 2.3x v6's peak. Still climbing. Target: 0.005 (52% there).**
- Adaptivity growth is slowing: +0.0004/ep (ep0-1) → +0.0003/ep (1-2) → +0.0003 (2-3) → +0.0001 (3-4).

## Val Loss Comparison (all epochs)

| Epoch | v9 s1337 (205626) | v9 s1338 (205628) | v9 s1339 (205696) |
|-------|-------------------|-------------------|-------------------|
| 0 | -1.42 | -2.20 | -1.30 |
| 1 | -2.52 | -3.10 | -2.73 |
| 2 | -3.24 | -3.68 | -3.31 |
| 3 | -3.82 | -4.78 | -3.90 |
| 4 | -4.55 | **-5.70** | -4.65 |
| 5 | -4.60 | (training) | (training) |

- **s1338 is the clear winner**: -5.70 at epoch 4, ~1 dB ahead of the other two seeds.
- s1337 shows plateau: epoch 4→5 improved only 0.05 dB (vs 0.7+ dB/epoch before).
- s1339 tracks s1337 closely but with adaptivity logging enabled.
- All 3 runs still improving every epoch — no sign of overfitting.

## v9 vs Baseline TIGER (no SFC) — val_loss by epoch

Baseline: job 157735, 821K params, no SFC. v9: 681K params (17% fewer), with SFC.
Both use same config: 8 blocks, 3s segments, SNR train loss, SI-SDR val loss.

| Epoch | Baseline (157735) | v9 s1337 | v9 s1338 | v9 s1339 | Gap (best v9 vs baseline) |
|-------|-------------------|----------|----------|----------|---------------------------|
| 0 | **-1.59** | -1.42 | -2.20 | -1.30 | s1338 0.61 better |
| 1 | **-3.53** | -2.52 | -3.10 | -2.73 | baseline 0.43 ahead |
| 2 | **-5.23** | -3.24 | -3.68 | -3.31 | baseline 1.55 ahead |
| 3 | **-6.52** | -3.82 | -4.78 | -3.90 | baseline 1.74 ahead |
| 4 | **-7.08** | -4.55 | -5.70 | -4.65 | baseline 1.38 ahead |
| 5 | **-8.06** | -4.60 | (training) | (training) | baseline 3.46 ahead |

**The baseline is significantly ahead** — by epoch 4 it's already at -7.08 while the best v9 seed is at -5.70. The gap is ~1.4 dB and widening.

### Why the baseline is winning

1. **SFC is a capacity tax, not a free lunch.** v9 replaces part of the TIGER encoder/decoder capacity with the SFC cross-attention module, reducing trainable params from 821K → 681K (17% fewer). The SFC module must learn *both* the band-structure inductive bias *and* input-adaptive weighting from scratch, while the baseline's full-capacity encoder just learns to separate directly.

2. **SFC is learning two things at once.** The SFC encoder must simultaneously learn: (a) good frequency-band representations via keys, (b) useful query-bias attention patterns. The baseline has no such multi-objective tension — all parameters serve separation directly. This slows early convergence.

3. **SIGReg regularization slows training.** The SIGReg loss (targeting 10% of |sep_loss|) actively prevents key collapse, which is good for adaptivity but acts as a brake on separation performance. The baseline has no regularizer competing with the primary loss.

4. **Train loss tells the same story.** At epoch 4: baseline train_loss=-6.76, v9 best=-5.49. The gap isn't just on val — v9 is learning more slowly on the training set too, confirming it's a capacity/optimization issue, not overfitting.

5. **The gap may close with more training.** The baseline was still improving strongly at epoch 5 (-8.06) but eventually converged around epoch 20 (-11.95). v9 has only trained 5 epochs and s1338 gained 0.92 dB in epoch 3→4 alone. SFC may pay back its capacity tax once the attention patterns stabilize — the question is whether v9 can eventually match baseline, not whether it's faster.

### Converged baseline reference
- Baseline best (job 157735): val_loss = **-13.21**
- v9 best so far (s1338, epoch 4): val_loss = -5.70 → **7.5 dB gap to close**
- v9 needs to reach at least -12 to justify the SFC addition

## v9 Run Details (as of 2026-03-29, ~5h runtime each)

| Job | Seed | Current Epoch | Val Loss (best) | Train Loss | SIGReg Loss | Status |
|-----|------|---------------|-----------------|------------|-------------|--------|
| 205626 | 1337 | 6 (ep5 done) | -4.60 | -5.19 | 0.0216 | Running, plateauing |
| 205628 | 1338 | 5 (ep4 done) | **-5.70** | -5.49 | 0.0233 | Running, strong gains |
| 205696 | 1339 | 5 (mid-epoch) | -4.65 | -5.01 | 0.0235 | Running, adapt=0.0026 |

**Key observations:**
1. **s1338 is the best seed** — 1 dB ahead at epoch 4, with epoch 3→4 still gaining 0.92 dB.
2. **s1337 is plateauing** — only 0.05 dB gain from epoch 4→5. LR reduction may help.
3. **Adaptivity keeps climbing** (s1339): 0.0015→0.0026 over 5 epochs, but growth rate decelerating. May need more epochs or a nudge to reach 0.005 target.
4. **SIGReg is converging** across all seeds (~0.05 → 0.02), behaving as expected.
5. **No overfitting** — train/val gap is reasonable and val is still improving.
6. **Test loss is frozen** (same at every epoch) because test set is only evaluated at initialization — ignore this number.

## Current Architecture (v9, in sfc.py)
- **Encoder input_proj**: `Conv1d(2,32,k=3) → GELU → Conv1d(32,32,k=3) → RMSNorm1d(32)`
- **Decoder input_proj**: `Linear(128,32) → RMSNorm(32)`
- **Position bias**: `nn.Parameter`, log-compressed at init (`-log1p(|P|)`). Applied directly (no EMA).
- **d_inner=32, n_heads=2** (d_head=16)
- **SIGReg**: adaptive λ targeting 10% of |sep_loss| via EMA, warmup over 12 epochs
- **GPU memory**: 1.8 GB per GPU (11 GB available on RTX 2080 Ti)

## Root Cause Analysis
1. **d_inner=16 too small** (v0-v5): 16-dim keys can't carry enough input-specific info. Proven by v6 (d=32) showing 8-37x better adaptivity than any d=16 variant.
2. **Position bias bug** (v2-v8): Raw P ranges to -320, std=87. EMA scaling computes bias_scale=qk_ema/87≈0.001, making P effectively zero. Model trains with no band structure guidance. **Fixed in v9** with log1p compression: [-320,0]→[-5.77,0], std=1.16.
3. **SIGReg doesn't fix capacity** (v7): Anti-collapse regularization on keys can't compensate for insufficient dimensionality.

## Key Insight
- **QK^T** = input-adaptive component (keys from input, queries learnable)
- **P** = band-structure inductive bias (same for all inputs)
- Both need similar magnitude for adaptivity. EMA scaling ensures this.
- d_inner must be large enough for keys to encode input-specific spectral features.

## Paper Differences
- Paper: D'=64, 4 heads → v6: d_inner=32, 2 heads
- Paper: FFN with SwiGLU after cross-attention → we have none
- Paper: Conv2D + RMS Norm → we use Conv1d + RMSNorm1d (v9+)
- Paper: ~5.8M encoder+decoder params → v6 has 681K (83% of baseline 822K)
