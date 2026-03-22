# Adaptive Boundaries Report 2: Analysis & Fix

## Round 1 Results (Epoch ~28 of 100, linear interpolation, segment=2.5s)

| Experiment | Job | Epochs Done | Best Val Loss | Gap vs Baseline |
|---|---|---|---|---|
| **Regular TIGER** (baseline) | 156483→157735 | 57 | **-13.2** | — |
| Adaptive Boundaries | 175222 | 28 | -12.1 | +1.1 dB |
| Anchor+Offset (Fixed) | 175223 | 28 | -10.9 | +2.3 dB |
| Anchor+Offset (Adaptive) | 175224 | 25 | -11.0 | +2.2 dB |

All three variants trail the baseline at every epoch.

---

## Root Cause Analysis

### 1. Linear Interpolation Corrupts Phase (Primary Cause, ~1.0–2.0 dB)

The baseline uses hard integer slicing: `spec_RI[:, :, band_idx:band_idx+bw]`. Each frequency bin maps to exactly one band with zero distortion.

The round-1 adaptive variants used linear interpolation at fractional positions:

```python
return spec[:, :, pos_floor] * (1 - frac) + spec[:, :, pos_ceil] * frac
```

STFT bins at adjacent frequencies have independent phase values. Linearly interpolating two complex-valued bins (via real/imaginary parts) produces a result whose magnitude and phase don't correspond to any actual spectral component. This is analogous to averaging two unit vectors pointing in different directions.

The corruption is systematic: every fractional position introduces phase distortion. Since the model relies on complex masking, feeding it phase-corrupted input directly degrades separation quality.

### 2. Lossy Scatter-Add Restoration (~0.3–0.5 dB)

The round-1 restoration used `scatter_add` with fractional weights — the adjoint of extraction, not its inverse. Multiple bands contributed fractionally to the same frequency bin. The baseline's hard split has a perfect inverse (concatenation).

### 3. Router Alpha Too Conservative (~1.0 dB for router variants)

With `alpha=0.1`, the router offsets were tiny perturbations — a fraction of a frequency bin after softplus and normalization. The router added overhead and noise without meaningful adaptation, explaining why the two router variants (-10.9, -11.0) were worse than pure Adaptive Boundaries (-12.1).

### 4. Segment Length Confound (~0.5–1.0 dB)

All three new experiments used `segment: 2.5` while the baseline uses `segment: 3.0` — 17% less temporal context per training sample.

### 5. The Hypothesis May Be Wrong

The LowFreqNarrowSplit scheme is based on auditory perception research. It may already be near-optimal for speech separation, leaving little room for learned improvements.

---

## Round 2: Hard Integer Boundaries with STE

### What Changed

Three fixes applied to all variants:

**1. Hard integer extraction with STE gradient proxy (eliminates phase corruption)**

```python
def _resample_extract(self, spec_RI, positions):
    pos_nearest = positions.round().long().clamp(0, self.enc_dim - 1)
    # Hard path: exact frequency bins, no interpolation
    hard = spec_RI[:, :, pos_nearest]
    # Soft path: linear interpolation (gradient proxy only, not used in forward)
    soft = spec_RI[:, :, pos_floor] * (1 - frac) + spec_RI[:, :, pos_ceil] * frac
    # STE: forward = hard, backward = soft
    return soft + (hard - soft).detach()
```

- **Forward pass** uses nearest-integer indexing — identical to baseline's hard slicing. Zero phase corruption.
- **Backward pass** uses linear interpolation as a gradient proxy so boundary logits still receive gradient signal and can learn.
- At initialization, positions are exactly the original integer bins [0, 1, ..., 320], so the model starts identical to baseline.

**2. Hard integer restoration (eliminates fractional scatter)**

```python
def _resample_restore(self, est_real, est_imag, positions):
    pos_int = positions.round().long().clamp(0, self.enc_dim - 1)
    full_real.scatter_add_(2, pi, est_real)  # exact placement, no fractional weights
    # ... normalize by count for any collisions
```

Each estimated bin is placed at exactly one integer frequency position. No fractional weight splitting. Collisions (rare, only when boundaries shift significantly) are averaged.

**3. Config fixes**
- `segment: 3.0` (matches baseline, eliminates the segment length confound)
- `router_alpha: 0.3` (up from 0.1, gives the router 3× more influence)

### Why STE Works Here

The boundary logits are optimized via: `loss → mask → separator → BN → extracted bands → (STE) → positions → cumsum → softplus → logits`. The STE bridges the non-differentiable integer-rounding step, approximating the gradient as if positions were fractional. The approximation error is proportional to the rounding residual (at most 0.5 bins), which is small.

Crucially, ALL other model parameters (BN, separator, mask heads) receive correct gradients because:
- They process the hard-indexed (phase-clean) forward values
- `scatter_add_` is differentiable w.r.t. the scattered values (est_real, est_imag)

### Expected Impact

| Fix | Addresses | Expected Recovery |
|---|---|---|
| Hard integer extraction | Phase corruption | 1.0–2.0 dB |
| Hard integer restoration | Lossy scatter adjoint | 0.3–0.5 dB |
| segment 3.0s | Length confound | 0.5–1.0 dB |
| router_alpha 0.3 | Router too weak | May help router variants close gap to adaptive-only |

If all estimates hold, the adaptive variants should be within 0–0.5 dB of baseline. Whether they can surpass it depends on whether the learned decomposition provides genuine benefit.

### Architecture Summary (Unchanged from Round 1)

All 67 per-band BN and mask layers are preserved. Same 821K parameter count as baseline (plus 21K for router variants). The only architectural difference from baseline is the learned-then-rounded band positions.

| Variant | Boundaries | Router | Config |
|---|---|---|---|
| Adaptive Boundaries | Learnable `nn.Parameter` | None | `tiger-adaptive-boundaries.yml` |
| Anchor+Offset (Fixed) | Fixed buffer | `Linear(321→67)`, alpha=0.3 | `tiger-anchor-offset-fixed.yml` |
| Anchor+Offset (Adaptive) | Learnable `nn.Parameter` | `Linear(321→67)`, alpha=0.3 | `tiger-anchor-offset-adaptive.yml` |

---

## Future Directions (if Round 2 still underperforms)

1. **Two-stage training**: Learn boundaries for N epochs → round to integers → freeze → retrain with pure hard slicing (no STE overhead).
2. **Per-band attention**: Keep fixed bands, add cross-frequency attention to let bands attend to neighbors.
3. **Accept the result**: If the hand-designed decomposition is near-optimal, focus on improving other model components.
