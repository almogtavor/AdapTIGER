# Adaptive Band Boundaries for TIGER: Implementation & Empirical Report

## Background: TIGER's Fixed Band Split (LowFreqNarrowSplit)

The original TIGER model splits the STFT spectrum into **67 fixed subbands** using a hand-designed scheme called **LowFreqNarrowSplit**, inspired by auditory perception: narrow bands at low frequencies (where speech formants lie) and progressively wider bands at higher frequencies:

| Frequency Range | Band Width | Count | Motivation |
|----------------|-----------|-------|------------|
| 0 – 1 kHz     | 25 Hz     | 40    | Fine resolution for F0/F1/F2 formants |
| 1 – 2 kHz     | 100 Hz    | 10    | Medium resolution for higher formants |
| 2 – 4 kHz     | 250 Hz    | 8     | Coarser - consonant energy |
| 4 – 8 kHz     | 500 Hz    | 8 + 1 | Coarsest - fricatives, residual |

Each band has its own dedicated **band-split** layer (GroupNorm + Conv1d) and **band-restoration** layer (mask head), meaning the number of parameters scales with band count and individual band widths. With 67 bands, the original model has **821K parameters**.

The hypothesis behind our three variants: these fixed boundaries may be suboptimal. Letting the model learn its own frequency decomposition - either globally or conditioned on the input - could improve separation quality. All three variants keep the same 67 subbands and initialize their band widths to the original LowFreqNarrowSplit values, so training starts from the known-good decomposition and can drift from there.

---

## Variant 1: Adaptive Boundaries (Learnable Band Widths)

**Config:** `tiger-adaptive-boundaries.yml` | **Flag:** `adaptive_boundaries=True, boundary_router=False`

### Idea
Replace the 67 fixed band widths with **67 learnable width parameters**, initialized to the original LowFreqNarrowSplit values. During training, the model can shift band boundaries to find the optimal frequency decomposition.

### Implementation

Instead of hard-slicing the spectrum, we compute a **soft assignment matrix** `A` of shape `(F, K)` where `F=321` frequency bins and `K=67` bands. Each frequency bin has a soft membership weight for each band.

**Learnable widths via softplus-parameterized logits:**

```python
# In TIGER.__init__():
init_widths = torch.tensor(self.band_width, dtype=torch.float32)
init_logits = torch.log(torch.expm1(init_widths.clamp(min=0.5)))
if adaptive_boundaries:
    self.boundary_logits = nn.Parameter(init_logits)  # <-- learnable
else:
    self.register_buffer('boundary_logits', init_logits)  # <-- fixed (for router variant)
```

**Soft assignment via differentiable sigmoid windows:**

```python
def _compute_soft_assignment(self, offsets=None):
    widths = F.softplus(logits)                                    # positive widths
    widths_norm = self.enc_dim * widths / widths.sum(-1, keepdim=True)  # sum to F
    boundaries = torch.cat([zeros, torch.cumsum(widths_norm, -1)], -1)  # [0, b1, b2, ..., F]
    f_idx = torch.arange(self.enc_dim, ...)
    # Sigmoid window: smooth indicator for f in [lo, hi)
    A = sigmoid((f - lo) / tau) - sigmoid((f - hi) / tau)  # (F, K)
    return A
```

**Band pooling and unpooling replace hard slicing:**

```python
# Forward: pool spectrum into bands
band_pooled = torch.einsum('bcft,fk->bckt', spec_RI, A)  # (B, 2, K, T)

# ... separator processes bands ...

# Inverse: unpool masks back to frequency domain
mask_real_f = torch.einsum('bkst,fk->bfst', mask_real, A)
mask_imag_f = torch.einsum('bkst,fk->bfst', mask_imag, A)
```

**Shared band-split and band-restoration layers** - since bands now have variable widths and soft assignment, we can't use per-band layers with width-specific dimensions. Instead, the soft-pooled representation is always 2-channel (real/imag) per band, processed by a single shared band-split layer and band-restoration head:

```python
self.BN_adaptive = nn.Sequential(
    nn.GroupNorm(1, 2, self.eps),
    nn.Conv1d(2, self.feature_dim, 1),
)
self.mask_adaptive = nn.Sequential(
    nn.PReLU(),
    nn.Conv1d(self.feature_dim, 4 * num_sources, 1),
)
```

This reduces the model from **821K to ~586K parameters** (28% reduction).

### Key Design Choices
- **Temperature `tau=1.0`**: Controls sigmoid sharpness. Lower tau → harder assignment (approaching original hard split). Higher tau → smoother blending across bands.
- **Initialization**: Logits initialized so that `softplus(logit) = original_width`, ensuring the model starts from the known-good LowFreqNarrowSplit decomposition.
- **Normalization**: Widths are normalized to sum to `enc_dim` (321), ensuring full spectral coverage.

---

## Variant 2: Anchor + Offset with Fixed Boundaries (Boundary Router)

**Config:** `tiger-anchor-offset-fixed.yml` | **Flags:** `adaptive_boundaries=False, boundary_router=True`

### Idea
Keep the LowFreqNarrowSplit boundaries as a fixed **anchor**, but add a lightweight **router network** that predicts **input-dependent offsets** to the band widths. The intuition: different mixtures may benefit from different frequency decompositions (e.g., a mixture of a bass voice + soprano might want narrower low-frequency bands).

### Implementation

The anchor boundaries are fixed (registered as a buffer, not a parameter):

```python
if adaptive_boundaries:
    self.boundary_logits = nn.Parameter(init_logits)
else:
    self.register_buffer('boundary_logits', init_logits)  # fixed anchor
```

The router is a simple linear layer mapping the mean spectral magnitude to per-band offsets:

```python
if boundary_router:
    self.router_alpha = router_alpha  # 0.1 - controls offset scale
    self.router = nn.Linear(self.enc_dim, self.nband)  # F=321 -> K=67
    nn.init.zeros_(self.router.weight)  # start with zero offset
    nn.init.zeros_(self.router.bias)
```

In the forward pass, the router sees the **mean spectral magnitude** and produces offsets:

```python
mag = spec.abs().mean(dim=-1)    # B*nch, F - average magnitude across time
offsets = self.router(mag)        # B*nch, K - per-band offset
```

Offsets are added to the anchor logits with a small scaling factor `alpha=0.1`:

```python
def _compute_soft_assignment(self, offsets=None):
    logits = self.boundary_logits
    if offsets is not None:
        logits = logits.unsqueeze(0) + self.router_alpha * offsets  # (B, K)
    ...
```

This makes the assignment matrix **batch-dependent** - different inputs get different band boundaries:

```python
# With router: batch-dependent einsum
band_pooled = torch.einsum('bcft,bfk->bckt', spec_RI, A)  # note 'b' in A
mask_real_f = torch.einsum('bkst,bfk->bfst', mask_real, A)
```

### Key Design Choices
- **Alpha=0.1**: Small scaling factor prevents the router from dominating the anchor. The offsets are perturbations, not wholesale redesigns.
- **Zero initialization**: Router starts with zero output, so initial behavior is identical to hard-coded boundaries.
- **Mean magnitude as input**: Simple, cheap feature. Captures the overall spectral shape of the mixture.

---

## Variant 3: Anchor + Offset with Adaptive Boundaries (Combined)

**Config:** `tiger-anchor-offset-adaptive.yml` | **Flags:** `adaptive_boundaries=True, boundary_router=True`

### Idea
Combine both mechanisms: the band boundaries are **learnable parameters** (like Variant 1), AND the router provides **input-dependent offsets** on top (like Variant 2). The learnable anchor can find a globally better decomposition, while the router fine-tunes it per input.

The code is identical - both flags are simply turned on:

```yaml
adaptive_boundaries: true
boundary_router: true
router_alpha: 0.1
boundary_tau: 1.0
```

The effective logits become: `learned_anchor + 0.1 * router(mean_magnitude)`.

---

## Architecture Comparison: Band-Split & Band-Restoration Details

|  | **Baseline TIGER** | **V1: Adaptive Boundaries** | **V2: Anchor+Offset Fixed** | **V3: Anchor+Offset Adaptive** |
|--|--------------------|-----------------------------|----------------------------|-------------------------------|
| **Boundaries** | Hard-coded (fixed) | Learnable `nn.Parameter` | Fixed buffer | Learnable `nn.Parameter` |
| **Router** | None | None | `nn.Linear(321→67)` | `nn.Linear(321→67)` |
| **Band assignment** | Hard slice (binary) | Soft sigmoid matrix `(F,K)` | Soft sigmoid matrix `(B,F,K)` | Soft sigmoid matrix `(B,F,K)` |
| **# Band-split layers** | 67 (one per band) | 1 shared | 1 shared | 1 shared |
| **Band-split input channels** | 2 to 40 (varies by band width) | 2 (always) | 2 (always) | 2 (always) |
| **Band-split + restoration params** | 259,023 | 1,421 | 1,421 | 1,421 |
| **Router params** | 0 | 0 | 21,574 | 21,574 |
| **# Band-restoration heads** | 67 (one per band) | 1 shared | 1 shared | 1 shared |
| **Restoration output per band** | 8–160 (= `bw * 4 * num_src`) | 8 (flat) | 8 (flat) | 8 (flat) |
| **Total restoration outputs (all bands)** | 3,016 values | 536 values (8 × 67) | 536 values (8 × 67) | 536 values (8 × 67) |
| **Mask granularity** | Per-frequency-bin | Per-band (1 scalar → unpooled) | Per-band (1 scalar → unpooled) | Per-band (1 scalar → unpooled) |
| **Total params** | 821K | ~586K | ~586K | ~586K |
| **Input-dependent bands** | No | No | Yes (router offsets) | Yes (router offsets) |
| `adaptive_boundaries` | - | `true` | `false` | `true` |
| `boundary_router` | - | `false` | `true` | `true` |
| `boundary_tau` | - | 1.0 | 1.0 | 1.0 |
| `router_alpha` | - | - | 0.1 | 0.1 |

**Key takeaway:** The 67→1 collapse in band-split/band-restoration layers drops **259K params → 1.4K params** - a 182× reduction in the exact components responsible for per-frequency spectral detail. The adaptive variants trade spectral resolution for boundary flexibility, and so far spectral resolution wins.

---

## Empirical Results

### Completed Evaluations

| Model | Params | Epochs | Val SI-SDRi | Test SI-SDRi | Val SDRi | Test SDRi |
|-------|--------|--------|-------------|-------------|----------|----------|
| **Baseline TIGER** | 821K | 58 | **13.41 dB** | **12.67 dB** | **13.83 dB** | **13.19 dB** |
| Anchor+Offset Fixed (172163) | 586K | 56 | 10.45 dB | 9.76 dB | 11.08 dB | 10.48 dB |

**Gap: -2.96 dB SI-SDRi** on validation, **-2.91 dB** on test.

### In-Progress Training Runs

| Model | Job | GPUs | Current Epoch | Best Val Loss | Trend |
|-------|-----|------|--------------|---------------|-------|
| Anchor+Offset Adaptive (V3) | 172164 | 6 | 20/100 | -7.40 (ep19) | Steady improvement every epoch |
| Adaptive Boundaries (V1) | 172172 | 8 | 25/100 | -6.53 (ep24) | Volatile, recovering |

For reference, the baseline TIGER reached val_loss ~ -13.4 at epoch 58.

### Val Loss Trajectories

**Anchor+Offset Adaptive (172164)** - smooth, monotonic improvement:
```
ep10: -5.52  ep11: -6.08  ep12: -6.32  ep13: -6.54  ep14: -6.58
ep15: -6.85  ep16: -6.97  ep17: -7.01  ep18: -7.31  ep19: -7.40
```

**Adaptive Boundaries (172172)** - volatile with dips:
```
ep7: -4.77   ep8: -4.78   ep9: -5.22   ep10: -4.97  ep11: -4.66
ep12: -4.29  ep13: -5.61  ep14: -5.54  ep15: -5.31  ep16: -5.53
ep17: -5.47  ep18: -5.97  ep19: -6.23  ep20: -6.25  ep21: -5.56
ep22: -6.31  ep23: -6.21  ep24: -6.53
```

---

## Analysis: Why Hasn't It Improved Over Baseline TIGER Yet?

### 1. Shared Band-Split/Band-Restoration Layers Are a Severe Information Bottleneck

This is likely the **dominant factor**. The original TIGER has **67 independent band-split layers and 67 independent band-restoration heads**, each tailored to its specific band width. The narrow 25 Hz bands (40 of them) get a band-split layer that maps `25*2=50` channels to 128, while the wide 500 Hz bands map `500*2=1000` to 128. Each band-restoration head outputs exactly `band_width * 4 * num_sources` channels.

Our adaptive variants replace all of this with a **single shared band-split layer (2 → 128) and a single shared band-restoration head (128 → 8)**. This means:
- The 25 Hz band and the 500 Hz band are processed by the exact same weights.
- The band-split layer receives only 2 channels (pooled real + pooled imag) per band, regardless of the band's spectral richness. The original model sees the full fine-grained spectral detail within each band.
- **The shared band-restoration head outputs only 4*num_sources=8 values per band**, whereas the original outputs `band_width * 4 * num_sources` values - it predicts a separate complex mask for every frequency bin within the band. Our variant predicts one scalar mask per band and relies on the soft assignment matrix to spread it back.

This is a massive information loss. The model went from 821K → 586K params, but the lost parameters were exactly the ones that give per-frequency-bin resolution in the mask.

### 2. Soft Assignment Blurs Spectral Detail

The sigmoid-based soft assignment with `tau=1.0` creates overlapping, smooth windows. At band boundaries, frequency bins contribute to multiple bands simultaneously. This blurring:
- Reduces the effective spectral resolution the separator sees.
- Makes the inverse (unpooling) imprecise - mask values "leak" across band boundaries.
- The original hard split has zero leakage: each frequency bin belongs to exactly one band.

### 3. The Learnable Boundaries May Not Have Enough Gradient Signal

The boundary logits are optimized end-to-end through the separation loss, but the gradient path is indirect: `loss → band-restoration → separator → band-split → soft_assignment → boundary_logits`. With 67 bands and a shared band-split layer, individual boundary adjustments produce small, noisy gradients. This explains the volatile training of Variant 1 (adaptive boundaries alone).

### 4. Router Offset Scale May Be Too Conservative

With `alpha=0.1`, the router offsets are small perturbations. If the optimal per-input adaptation requires significant boundary shifts, the router is too constrained. Conversely, if the input-dependent signal is weak (all speech mixtures have similar spectral profiles), the router adds noise.

### 5. Training Has Not Converged

The in-progress runs are at epoch 20-25 out of 100. The baseline reached its best at epoch 58. The adaptive variants may catch up, especially V3 (anchor+offset adaptive) which shows steady improvement. However, given the architectural information loss (point 1), convergence to a lower ceiling is likely.

---

## How It Might Still Improve

### Near-term (no code changes, just training)

1. **Let the runs finish** - V3 (anchor+offset adaptive) shows monotonic improvement at epoch 20. Extrapolating the trend, it could reach val_loss ~ -9 to -10 by epoch 60, which would correspond to ~10.5-11 dB SI-SDRi. Still below baseline but a meaningful result for a 586K model.

2. **Lower tau** - reducing `boundary_tau` from 1.0 to 0.3-0.5 would make the soft assignment sharper, closer to the original hard split, reducing blurring while keeping differentiability.

3. **Increase router_alpha** to 0.3-0.5 for V2/V3, giving the router more influence.

### Medium-term (architectural fixes)

4. **Per-band band-split with adaptive width handling** - instead of a single shared band-split layer, use a small set of band-split groups (e.g., 4 groups for the 4 frequency regions) or use a hypernetwork that generates per-band weights conditioned on the learned band width. This would restore some of the per-band specialization.

5. **Per-frequency-bin mask prediction** - instead of predicting one scalar mask per band and unpooling, predict masks at full frequency resolution. Use the soft assignment only for the **analysis** (band-split) side, but have the separator output a full `(F, T)` mask. This would eliminate the unpooling information loss.

6. **Hybrid approach: keep hard split, add boundary fine-tuning** - use the original per-band architecture but add small learnable offsets to the integer boundary positions. Apply straight-through estimator (STE) to keep hard boundaries while allowing gradient flow. This preserves the full parameter count and per-band specialization.

7. **Multi-resolution soft assignment** - instead of one assignment matrix, use multiple with different tau values and let the model learn to combine them. This gives both sharp and smooth views of the spectrum.

### Long-term (research directions)

8. **Frequency-domain attention** - replace the fixed/learned band split entirely with a cross-attention mechanism where the model attends to relevant frequency regions dynamically. This is more expressive but significantly more expensive.

9. **Two-stage training** - first train with adaptive boundaries to find optimal band positions, then freeze boundaries and switch back to the original per-band architecture with the discovered widths. Use the adaptive mechanism as an architecture search tool rather than a runtime component.
