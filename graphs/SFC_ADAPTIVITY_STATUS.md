# AdapTIGER SFC Adaptivity Tracking

## Goal
Make the SFC cross-attention encoder **input-adaptive**: attention weights should visibly vary across different input audio samples, as described in the SFC paper (input_adaptive_SFC/).

## Adaptivity Metric
- Compute attention weights on 20 test samples
- Per-band std across samples → mean = `adaptivity_mean`, top-10 = `adaptivity_top10`
- Target: `adaptivity_top10 > 0.005` (visible spread in interpretability plots)
- Script: `python check_adaptivity.py <checkpoint_dir>`

## Architecture Versions

| Ver | Jobs | Changes vs previous | Epochs | adapt_top10 | Status |
|-----|------|---------------------|--------|-------------|--------|
| v0 | 198083/84/85 | Linear(2,16), learnable P, clamp -2.5 | 50/51/59 | ~0.00003 | Bias dominates. Ran to convergence but zero adaptivity. |
| v2 | 202262/63/64 | +Conv1d(2→16→16), learnable P, clamp -1.5 | ~6 | 0.00003 | P grew beyond init clamp to -2.95 during training. |
| v3 | 202610/11/12 | Conv1d, **fixed** P (buffer), clamp -1.0 | ~4 | 0.00056 | 17x better but QK exploded [-31,57], softmax saturated. |
| v4 | 202789/90/91 | Conv1d, fixed P, clamp -1.0, **+GroupNorm** | 3 | 0.00067 | QK bounded (std=0.28). Cancelled early for v5. |
| **v5** | **203008/09/85** | Conv1d+GroupNorm, **learnable P with runtime clamp [-1,0]** | ep22: 0.00003 | 0.000032 | Adaptivity DECREASED during training. d_inner=16 too small for input-dependent features. |
| **v6** | **204029/33** | d_inner=32, n_heads=2, **EMA bias scaling** (no clamp) | running | TBD | Tests capacity hypothesis. 681K params (83% of baseline). |

## v5 Architecture (current, in sfc.py)
- **Encoder input_proj**: `Conv1d(2,16,k=3) → GELU → Conv1d(16,16,k=3) → GroupNorm(1,16)`
- **Position bias**: `nn.Parameter` initialized from band structure, **clamped to [-1.0, 0.0] in forward()**
- **Decoder bias**: Same (learnable + runtime clamp)
- **d_inner=16, n_heads=1** (paper uses D'=64, 4 heads — potential future improvement)

## Root Cause Analysis
The original implementation had zero adaptivity because:
1. **Weak input features**: `nn.Linear(2, d_inner)` gave keys only 2 raw features (real+imag). Paper uses Conv2D preprocessing.
2. **Bias dominated QK scores**: Learnable bias grew unbounded, QK scores too small to compete.
3. **No feature normalization**: Without GroupNorm, Conv1d features produced QK scores with range [-31, +57], saturating softmax.

## Key Insight
Adaptivity comes from **QK content scores** (keys depend on input), NOT from P (same for all inputs). P provides band-structure inductive bias. The fix is ensuring QK scores are:
- Rich enough (Conv1d features instead of raw 2-channel)
- Bounded (GroupNorm)
- Competitive with P (runtime clamp on P)

## Next Step: v6
The fundamental issue across v0-v5 is **d_inner=16, n_heads=1 is too small**. With 16-dim features, key vectors for different inputs are too similar to produce different attention patterns. The paper uses D'=64, n_heads=4.

**v6 plan**: increase `sfc_d_inner: 64, sfc_n_heads: 4` in configs. This is a config-only change (no code changes needed). Adds ~100K params (from ~576K to ~676K, still smaller than baseline 822K).

## Paper Differences
- Paper: D'=64, 4 heads → our: d_inner=16, 1 head **(v6 will fix this)**
- Paper: FFN with SwiGLU after cross-attention → we have none
- Paper: Conv2D + RMS Norm → we use Conv1d + GroupNorm
- Paper: ~5.8M encoder+decoder params → we have ~576K
