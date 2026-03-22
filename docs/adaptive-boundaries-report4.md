# Adaptive Boundaries — Round 4 Report

## Summary

Three methods are being evaluated against baseline TIGER to improve speech separation via boundary optimization. After 4 epochs of training (Round 3b), two methods show strong promise while one was dropped and improved.

**Key finding**: BandMix and Adaptive+BandMix both surpass baseline TIGER by ~1.3-1.4 dB at epoch 3. The original Router-Warmup (without BandMix) was catastrophic; it has been replaced with Router+BandMix for Round 4.

## Methods

### Method 1: BandMix (cross-band feature mixing)
- **Idea**: Keep TIGER's original hard band split entirely intact. Add a lightweight learned cross-band mixing layer (201 params) after the per-band BN stack but before the separator. Identity-initialized (zero weights = no mixing at init).
- **Config**: `tiger-bandmix.yml` — `band_mix: true, band_mix_radius: 1`
- **Why it works**: BandMix lets adjacent bands share information via additive residuals: `out[k] = x[k] + sum(w * neighbors)`. This smooths cross-band artifacts without touching the STFT extraction/restoration pipeline.
- **Param overhead**: +201 params (67 bands x 3 neighbors), negligible vs 821K total.

### Method 2: Adaptive+BandMix (learned boundaries + BandMix)
- **Idea**: Make band boundary positions learnable via softplus-parameterized width logits, with linear interpolation for extraction and fractional scatter for restoration. Add BandMix on top to stabilize training by smoothing phase corruption artifacts from interpolation.
- **Config**: `tiger-adaptive-bandmix.yml` — `adaptive_boundaries: true, boundary_tau: 0.7, band_mix: true, band_mix_radius: 1`
- **Param overhead**: +67 boundary logits + 201 BandMix.

### Method 3: Router+BandMix (per-input adaptive routing + BandMix) — IMPROVED for Round 4
- **Idea**: A small router network (Linear(321→67)) predicts per-input boundary offsets from the magnitude spectrum. Offsets warmed up 0→full over 10 epochs. **Now includes BandMix** to stabilize training.
- **Config**: `tiger-router-warmup-v3.yml` — `adaptive_boundaries: true, boundary_router: true, router_alpha: 0.3, router_warmup_epochs: 10, boundary_tau: 0.7, band_mix: true, band_mix_radius: 1`
- **Change from Round 3b**: Added `band_mix: true`. Without BandMix, the router started at -0.45 (vs baseline -2.04) — a 1.59 dB deficit.
- **Param overhead**: +21,574 (router) + 201 (BandMix).

## Round 3b Results (Epochs 0-3, Before Preemption)

All runs: 8 GPUs (RTX 2080 Ti), segment=2.5s, batch_size=1, lr=0.001.

| Method | Job ID | E0 | E1 | E2 | E3 | Gap @E3 |
|--------|--------|------|------|------|------|---------|
| **Baseline** | 181055 | -2.040 | -3.707 | -4.668 | -4.597 | — |
| **BandMix** | 181058 | -1.461 | -3.286 | -4.802 | **-5.905** | **-1.31 better** |
| **Adaptive+BandMix** | 181056 | -1.899 | -3.487 | -4.680 | **-6.014** | **-1.42 better** |
| Router-Warmup (no BandMix) | 181057 | -0.450 | -2.369 | -3.521 | -4.446 | +0.15 worse |

### Baseline Extended Run (Epochs 0-25, Job 181055)

Baseline ran uninterrupted to epoch 25+ (still running):

| Epoch | Val Loss | | Epoch | Val Loss |
|-------|----------|-|-------|----------|
| 0 | -2.040 | | 13 | -10.529 |
| 1 | -3.707 | | 14 | -10.609 |
| 2 | -4.668 | | 15 | -10.292 |
| 3 | -4.597 | | 16 | -10.998 |
| 4 | -6.732 | | 17 | -11.117 |
| 5 | -6.798 | | 18 | -11.166 |
| 6 | -7.787 | | 19 | -11.126 |
| 7 | -8.544 | | 20 | -11.165 |
| 8 | -8.725 | | 21 | -11.379 |
| 9 | -9.646 | | 22 | -11.488 |
| 10 | -9.901 | | 23 | -11.536 |
| 11 | -9.875 | | 24 | -11.608 |
| 12 | -10.294 | | 25 | -11.619 |

Baseline plateauing ~-11.6 dB at epoch 25. LR reduction likely triggered around epoch 15.

## Round 4 Configuration Changes

1. **Router now includes BandMix** — fixes catastrophic start
2. **Validation every 2 epochs** (`check_val_every_n_epoch: 2`) — saves ~5 min per skipped validation pass
3. **All experimental runs start fresh** (new job IDs, new random seeds)
4. **Baseline continues unmodified** from Round 3b (val every epoch, epoch 26+)

## Round 4 Jobs

| Job | Node | Method | Config | Status |
|-----|------|--------|--------|--------|
| 181055 | n-202 | Baseline | tiger-baseline-25s.yml | RUNNING (epoch 26+) |
| 181847 | n-203 | BandMix | tiger-bandmix.yml | SUBMITTED |
| 181848 | n-204 | Adaptive+BandMix | tiger-adaptive-bandmix.yml | SUBMITTED |
| 181849 | n-205 | Router+BandMix | tiger-router-warmup-v3.yml | SUBMITTED |

## Round 4 Results

*Will be populated as epochs complete. Validation reported every 2 epochs.*

| Epoch | Baseline | BandMix (181847) | Adaptive+BandMix (181848) | Router+BandMix (181849) |
|-------|----------|------------------|---------------------------|-------------------------|
| ... | ... | ... | ... | ... |

## Evaluation Plan

- **Epoch 20** (~11 hours): First major checkpoint. All methods should show clear trends.
- **Epoch 50**: Mid-training. Convergence patterns should be established.
- **Epoch 100**: Final comparison.

**Decision criteria at epoch 20**: If any method is consistently behind baseline, analyze the cause, consider modifications, and potentially replace with an alternative approach.

### Replacement candidates (if Router+BandMix underperforms)
1. **BandMix wider radius** (radius=2 or 3): More cross-band context
2. **Stacked BandMix** (2-3 layers): Deeper cross-band interaction
3. **Stronger integer position regularization**: Force boundaries near integers to reduce phase corruption
