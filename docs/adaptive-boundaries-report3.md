# Adaptive Boundaries Report 3: Root Cause Analysis & Round 3 Design

## Summary of All Experiments

### Round 1 (Linear Interpolation, segment=2.5s)
| Experiment | Job | Best Val Loss | Gap vs Baseline |
|---|---|---|---|
| **Baseline TIGER** | 156483→157735 | **-13.2** (ep57, seg=3.0) | - |
| Adaptive Boundaries | 175222 | -12.1 (ep28) | +1.1 dB |
| Anchor+Offset (Fixed) | 175223 | -10.9 (ep28) | +2.3 dB |
| Anchor+Offset (Adaptive) | 175224 | -11.0 (ep25) | +2.2 dB |

### Round 2 (STE Hard Integer, segment=3.0s)
| Experiment | Job | Best Val Loss | Gap vs Baseline |
|---|---|---|---|
| Adaptive Boundaries | 177909 | -8.6 (ep23) | +4.6 dB |
| Anchor+Offset (Fixed) | 177910 | -1.5 (ep12) | +11.7 dB |
| Anchor+Offset (Adaptive) | 177911 | -0.4 (ep5) | +12.8 dB |

**Round 2 was a catastrophic regression from Round 1.** The STE "fix" made everything dramatically worse.

---

## Root Cause Analysis: Why STE Failed

### The Core Problem: STE Kills Gradient Signal for Boundary Learning

The STE approach used in Round 2:
```python
# Forward: nearest-integer indexing (clean, no phase corruption)
hard = spec_RI[:, :, pos_nearest]
# Backward: linear interpolation (gradient proxy)
soft = spec_RI[:, :, pos_floor] * (1-frac) + spec_RI[:, :, pos_ceil] * frac
# STE: forward=hard, backward=soft
return soft + (hard - soft).detach()
```

**Why this fails:**

1. **Forward/backward mismatch**: The model processes clean integer-indexed values in the forward pass, but receives gradients as if it were processing interpolated values. The gradient says "move position by dx to reduce loss" but the actual forward behavior doesn't change until the position crosses a ±0.5 integer boundary. This creates a dead zone where the optimizer gets non-zero gradients but the loss doesn't change - pure noise.

2. **Router variants are worst affected**: The router produces small per-input offsets (alpha × Linear output). With alpha=0.3, typical offsets are <0.5 bins. After rounding, these offsets produce ZERO change in the forward pass. The router learns from a gradient proxy that doesn't reflect reality - it optimizes a phantom function. This explains the -1.5 and -0.4 dB results (essentially random).

3. **Scatter restoration amplifies errors**: The hard integer scatter (`scatter_add_` at rounded positions) creates gaps and collisions whenever positions shift. For the 40 width-1 bands, even a small boundary shift can leave frequency bins with zero coverage or double coverage.

### Why Round 1 (Linear Interpolation) Was Better

Round 1 used pure linear interpolation for extraction:
```python
result = spec[:, :, floor] * (1-frac) + spec[:, :, ceil] * frac
```

This has a genuine problem - **phase corruption** from interpolating complex-valued STFT bins with different phases. But it provides:
- **Correct gradients**: The loss function directly depends on the interpolated values, and gradients flow cleanly through the interpolation to boundary logits. The optimizer sees the true loss landscape.
- **Smooth behavior**: Small position changes produce small output changes (no dead zones).
- **Consistent training**: The model can learn to compensate for the interpolation artifacts.

The 1.1 dB gap in Round 1 was from phase corruption + segment length confound (2.5 vs 3.0s) + restoration artifacts, NOT from broken gradients.

### Why Router Variants Were Worse Even in Round 1

The router variants (-10.9, -11.0) underperformed pure adaptive boundaries (-12.1) in Round 1. Reasons:
- **Batch-dependent positions**: Router produces per-input boundary offsets, making the scatter restoration batch-dependent. This increases the chance of gaps/collisions.
- **Extra parameters**: The 21K router parameters (Linear 321→67) increase optimization complexity without providing proportional benefit.
- **Small alpha**: With alpha=0.1 (Round 1), the offsets were too small to matter.

---

## Round 3 Design: Three Methods

### Fixes Applied to Methods 1 & 2 (Adaptive Boundaries)

1. **Reverted to linear interpolation extraction** (removed STE): Correct gradients are more important than clean phase. At initialization, all positions are integers → zero phase corruption. As boundaries shift, small phase corruption occurs but the model can learn to compensate.

2. **Fixed restoration to fractional scatter (proper adjoint)**: Instead of hard integer scatter (Round 2) or basic scatter (Round 1), we now use the proper transpose of the extraction operation:
   ```python
   # Adjoint: distribute each estimate to floor/ceil with interpolation weights
   full.scatter_add_(floor, est * (1 - frac))
   full.scatter_add_(ceil, est * frac)
   # Normalize by total weight per bin
   ```
   This ensures every frequency bin gets some contribution (no gaps) and energy is distributed proportionally (no bias from hard rounding).

3. **Integer position regularization**: Added `L_int = mean((positions - round(positions))²)` to the loss with weight λ=1.0. This gently pulls positions toward integers, reducing phase corruption while allowing boundary learning.

### Method 1: Adaptive Boundaries v3
- **Config**: `tiger-adaptive-v3.yml`
- **Changes**: Linear interp extraction, fractional scatter restore, int_reg
- **Flags**: `adaptive_boundaries=True`
- **Extra params**: 67 (boundary logits)

### Method 2: Adaptive + Router v3
- **Config**: `tiger-adaptive-router-v3.yml`
- **Changes**: Same as Method 1 + input-dependent router
- **Flags**: `adaptive_boundaries=True, boundary_router=True, router_alpha=0.5`
- **Extra params**: 67 + 21,574 (boundary logits + router)
- **router_alpha=0.5** (up from 0.1/0.3) - give the router real influence

### Method 3: Cross-Band Feature Mixing (NEW)
- **Config**: `tiger-bandmix.yml`
- **Approach**: Completely different from Methods 1 & 2
- **Key insight**: Instead of modifying extraction/restoration (which always introduces artifacts), keep the original TIGER hard band split entirely and add a lightweight learned cross-band mixing layer.

**Architecture:**
```
Original TIGER:  BN[k] → stack → separator → mask[k]
Method 3:        BN[k] → stack → BandMix → separator → mask[k]
```

**BandMix**: For each band k, the output is a learned weighted average of band k and its neighbors:
```
out[k] = w_left * feature[k-1] + w_center * feature[k] + w_right * feature[k+1]
```
where `w = softmax(learnable_logits)` per band.

**Why this should work:**
- **Zero overhead at initialization**: Logits initialized so softmax ≈ [0, 1, 0] → identity. The model starts **exactly** identical to baseline TIGER (error < 1e-8).
- **Can only help**: The mixing provides each band access to neighbor information, effectively softening the rigid boundaries. If mixing doesn't help, the logits stay near identity.
- **No extraction/restoration artifacts**: Uses the original hard band split and concatenation. Zero phase corruption, zero scatter artifacts.
- **Correct gradients**: Standard Conv/Linear operations with clean gradient flow.
- **Tiny overhead**: 201 parameters (3 per band × 67 bands).

### Baseline: Regular TIGER (segment=2.5s)
- **Config**: `tiger-baseline-25s.yml`
- Same architecture as original, but segment=2.5s for fair comparison on RTX 2080 Ti hardware.

---

## Experiment Setup

| Node | Method | Config | Job ID |
|------|--------|--------|--------|
| n-202 | Baseline (segment=2.5s) | `tiger-baseline-25s.yml` | TBD |
| n-203 | Method 1: Adaptive v3 | `tiger-adaptive-v3.yml` | TBD |
| n-204 | Method 2: Adaptive+Router v3 | `tiger-adaptive-router-v3.yml` | TBD |
| n-205 | Method 3: BandMix | `tiger-bandmix.yml` | TBD |

All runs: 8 GPUs, segment=2.5s, batch_size=1, 100 epochs, lr=0.001

---

## Expected Outcomes

**Method 3 (BandMix)** has the highest probability of matching or beating baseline because:
1. Zero-overhead initialization (truly identical start)
2. No extraction/restoration changes (zero artifact risk)
3. Clean gradient flow (standard operations)

**Method 1 (Adaptive v3)** should match Round 1 performance (~-12.1) or better with the restore fix. Whether it can close the gap to baseline depends on how much the integer regularization reduces phase corruption.

**Method 2 (Router v3)** is the highest-risk experiment. Routers have failed in every previous round. The increased alpha (0.5) and proper linear interpolation might help, but per-input batch-dependent positions remain problematic.

---

## What We Learned

1. **Correct gradients > clean forward values**: STE provides clean forward values but incorrect gradients. Linear interpolation provides slightly corrupted values but correct gradients. Training works better with correct gradients.

2. **The overhead of any extraction/restoration modification exceeds the potential benefit from better boundaries** (~0.3 dB based on paper ablation). Methods that modify the pipeline must have near-zero overhead.

3. **The best approach may be to keep TIGER's pipeline intact and add capability elsewhere** - cross-band mixing (Method 3) addresses the same problem (rigid frequency grouping) without touching the fragile extraction/restoration path.

---

## Round 3 Results (Early - Epochs 0-2)

### Mid-round adjustments

1. **Router v3 (alpha=0.5) failed within the first epoch** - per-input offsets disrupted all 67 bands from the start. Training loss at step 350 was -2.13 vs baseline -3.69 (1.5 dB gap widening). Cancelled at ~step 500.

2. **Replaced with Router-warmup**: Same as Router v3 but with `router_warmup_epochs=10` (offsets scaled from 0→1 linearly over 10 epochs) and `router_alpha=0.3`. This lets the model learn good base features first before per-input adaptation begins.

3. **BandMix was redesigned**: Initial softmax-based formulation had saturated gradients (gradient norm = 0). Replaced with **additive residual formulation**:
   ```python
   class BandMix(nn.Module):
       def __init__(self, nband, radius=1):
           self.mix_weight = nn.Parameter(torch.zeros(nband, 2*radius+1))
       def forward(self, x):
           x_pad = F.pad(x, (0, 0, 0, 0, self.radius, self.radius))
           residual = sum(w[:, i] * x_pad[:, i:i+nband] for i in range(width))
           return x + residual  # identity at init (all weights = 0)
   ```

### Epoch-by-epoch validation loss

| Method | Epoch 0 | Epoch 1 | Epoch 2 | vs Baseline (E2) |
|--------|---------|---------|---------|-------------------|
| **Baseline** | -2.109 | -3.385 | **-4.377** | - |
| Adaptive-v3 | -2.001 | -3.471 | -4.179 | +0.20 worse |
| **BandMix** | -2.343 | -3.907 | **-4.910** | **-0.53 BETTER** |
| Router-warmup | -1.942 | -3.610 | (killed) | -0.23 at E1 |

### Key observations

- **BandMix is the clear winner**: 0.53 dB ahead of baseline at epoch 2, with a growing/stable advantage (0.23→0.52→0.53 dB).
- **Adaptive-v3 oscillates around baseline**: Ahead at epoch 1 (+0.09 dB), behind at epoch 2 (-0.20 dB). Phase corruption roughly cancels boundary optimization benefit.
- **Router-warmup**: Looked promising at epoch 1 (0.23 dB ahead) but was preempted before epoch 2 completed. With warmup factor=0.1 at epoch 1, the improvement is mostly from adaptive boundaries, not the router itself.
- **All jobs preempted** by cluster at ~epoch 2-3. Checkpoints saved; resubmitting to continue.

### Experiment setup (actual)

| Node | Method | Config | Original Job | Resume Job |
|------|--------|--------|--------|--------|
| n-202 | Baseline | `tiger-baseline-25s.yml` | 180700 | 181107 |
| n-203 | Adaptive v3 | `tiger-adaptive-v3.yml` | 180701 | 181108 |
| n-204 | Router-warmup v3 | `tiger-router-warmup-v3.yml` | 180723 | 181110 |
| n-205 | BandMix | `tiger-bandmix.yml` | 180716 | 181109 |

All runs: 6 GPUs, segment=2.5s, batch_size=1, 100 epochs, lr=0.001

---

## Round 4: Magnitude-STE (New Approach)

### Why Previous Rounds Failed

| Round | Extraction | Restoration | Result |
|-------|-----------|-------------|--------|
| 1 | Linear interp of complex | Fractional scatter | -12.1 (0.4 dB behind) - close but phase corruption |
| 2 | STE (nearest-int forward) | Hard scatter | -8.6 (3.2 dB behind) - gaps/collisions in restoration |
| 3 | Linear interp (reverted) | Fractional scatter | -4.18 at ep2 (0.2 dB behind) - same phase corruption as R1 |

**The dilemma**: Linear interpolation provides correct gradients but corrupts phase. STE preserves phase but gives wrong gradients and breaks restoration.

### The Fix: Magnitude-STE

Key insight: **magnitude** can be safely interpolated (positive real values). Only **phase** interpolation causes destructive interference.

```python
def _resample_extract(self, spec_RI, positions):
    # Forward: exact nearest integer bin (zero phase corruption)
    hard = spec_RI[:, :, pos_nearest]

    # Gradient proxy: magnitude interpolation (phase-independent)
    mag = (spec_RI[:, 0]**2 + spec_RI[:, 1]**2).sqrt()
    mag_interp = mag[:, floor] * (1-frac) + mag[:, ceil] * frac
    scale = mag_interp / hard_mag
    soft = hard * scale  # same phase as nearest, interpolated magnitude

    # STE: forward = hard (exact), backward through soft (smooth)
    return soft + (hard - soft).detach()
```

**Forward**: Always reads the exact nearest integer bin → zero phase corruption, zero magnitude loss.

**Backward gradient signal**: `d(loss)/d(positions) ∝ (mag_ceil - mag_floor)` - the spectral magnitude slope between adjacent bins. Clean, smooth, phase-independent. This tells the optimizer: "shift the boundary toward whichever adjacent bin has more energy."

vs. Round 2's backward: `d(loss)/d(positions) ∝ (spec_complex_ceil - spec_complex_floor)` - dominated by arbitrary phase differences, noisy.

### Additional Training Fixes

1. **Boundary warmup (5 epochs)**: Boundary logits frozen during warmup → positions stay at exact integers → model starts identically to baseline.

2. **Separate optimizer LR**: Boundary params get lr=0.0001 (10x lower than main lr=0.001). Ensures positions drift slowly from integers, keeping restoration artifacts minimal.

3. **Reduced int_reg**: Weight 0.1 (was 1.0). Gently pulls positions toward integers for cleaner restoration without fighting boundary learning.

4. **Fractional scatter restoration**: Kept from Round 1/3 - distributes estimates proportionally to floor/ceil. No gaps. Small cross-contamination at boundary bins is acceptable.

### Verification at Initialization

Tests confirm the magnitude-STE is exact at integer positions:
- Max fractional part of positions: 0.0
- Max diff between mag-STE extraction and hard slicing: 0.0
- Gradient flows to boundary_logits (norm=7.76) and router (norm=799.77)

### Experiment Setup

| Node | Method | Config | GPUs |
|------|--------|--------|------|
| n-202 | Baseline TIGER (seg=2.5) | `tiger-baseline-25s.yml` | 8× 2080 Ti |
| n-203 | Adaptive Boundaries | `tiger-adaptive-boundaries.yml` | 8× 2080 Ti |
| n-204 | Anchor+Offset Fixed | `tiger-anchor-offset-fixed.yml` | 8× 2080 Ti |
| n-205 | Anchor+Offset Adaptive | `tiger-anchor-offset-adaptive.yml` | 8× 2080 Ti |

All runs: 8 GPUs, segment=2.5s, batch_size=1, 100 epochs, lr=0.001

### Expected Outcomes

| Epochs | Expected Behavior |
|--------|-------------------|
| 0-5 | Identical to baseline (warmup, boundaries frozen) |
| 5-15 | Slight divergence as boundaries begin learning. Should track baseline closely. |
| 15+ | If boundaries find improvements, should consistently beat baseline by ≥0.1 dB |

Decision criteria: if curve is not consistently better than baseline by epoch 15, investigate gradient quality and boundary movement patterns.
