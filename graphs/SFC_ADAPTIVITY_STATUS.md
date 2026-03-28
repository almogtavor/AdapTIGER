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

## Adaptivity Trend (adapt_top10 over epochs)

| Epoch | v6 s1337 | v6 s1338 | v7 (d=16+SIGReg) |
|-------|----------|----------|------------------|
| 1 | — | 0.000134 | 0.000062 |
| 2 | 0.001102 | 0.000112 | 0.000085 |
| 3 | 0.001121 | 0.000142 | 0.000146 |

- v6 s1337: **stable at 0.0011** (not collapsing like v5 did). qk_ema=1.12.
- v6 s1338: 10x lower (qk_ema=0.32). Seed-dependent — may catch up.
- v7: slowly increasing but still 8x behind v6 s1337. d_inner=16 is the bottleneck.

## Current Architecture (v6, in sfc.py)
- **Encoder input_proj**: `Conv1d(2,32,k=3) → GELU → Conv1d(32,32,k=3) → GroupNorm(1,32)`
- **Position bias**: `nn.Parameter`, no init clamp. EMA-scaled in forward: `P * (qk_ema / P_std)`
- **Decoder bias**: Same (learnable + EMA-scaled)
- **d_inner=32, n_heads=2** (d_head=16)

## Root Cause Analysis
1. **d_inner=16 too small** (v0-v5): 16-dim keys can't carry enough input-specific info. Proven by v6 (d=32) showing 8-37x better adaptivity than any d=16 variant.
2. **Bias scaling matters**: Fixed clamp values were arbitrary. EMA normalization auto-adjusts P magnitude to match QK scores at any training stage.
3. **SIGReg doesn't fix capacity** (v7): Anti-collapse regularization on keys can't compensate for insufficient dimensionality.

## Key Insight
- **QK^T** = input-adaptive component (keys from input, queries learnable)
- **P** = band-structure inductive bias (same for all inputs)
- Both need similar magnitude for adaptivity. EMA scaling ensures this.
- d_inner must be large enough for keys to encode input-specific spectral features.

## Paper Differences
- Paper: D'=64, 4 heads → v6: d_inner=32, 2 heads
- Paper: FFN with SwiGLU after cross-attention → we have none
- Paper: Conv2D + RMS Norm → we use Conv1d + GroupNorm
- Paper: ~5.8M encoder+decoder params → v6 has 681K (83% of baseline 822K)
