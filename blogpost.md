# AdapTIGER: Making a Tiny Speech Separation Model Listen Differently to Every Speaker

*How we replaced 134 hand-crafted modules with two cross-attention layers, discovered representation collapse, built a four-part regularizer to fight it, and learned that sometimes the simpler model wins anyway.*

---

## The Problem: Fixed Ears in a Variable World

Speech separation --- extracting individual voices from a mixture of overlapping speakers --- is one of audio's oldest challenges. Modern models like TIGER (ICLR 2025) solve it remarkably well with only 822K parameters by splitting the frequency spectrum into 67 sub-bands and processing each one independently.

But here's the catch: those 67 sub-bands are **fixed**. Band 15 always reads frequency bins 40--43, whether the input is a deep male voice or a high-pitched child. A low-pitched speaker's fundamental frequency (F0) might sit at 100 Hz, while a high-pitched speaker's might be at 300 Hz --- yet the model processes both through the exact same rigid frequency partitioning.

We asked: *what if the model could decide, for each input, which frequency bins each band should attend to?*

![Fixed vs Adaptive routing](analysis_outputs/sfc_interpretability/sfc_fixed_vs_adaptive_row.png)
*Left: Baseline TIGER's fixed band-to-frequency routing (hard diagonal blocks). Right: AdapTIGER learns soft, input-dependent attention that spreads beyond band boundaries.*

## The Idea: Cross-Attention Instead of Hard Splits

We took inspiration from **Spectral Feature Compression (SFC)**, a recent framework for music source separation, and adapted it for speech. The core change is simple:

- **Before (TIGER):** 67 separate encoder modules + 67 separate decoder modules = 134 independent modules, each hardwired to specific frequency bins.
- **After (AdapTIGER):** 1 shared cross-attention encoder + 1 shared cross-attention decoder. Each band is a *learnable query* that softly attends to all 321 frequency bins, weighted by a positional bias that encodes the original band structure.

The positional bias gives the model a warm start --- "band 15 should mostly care about bins 40--43" --- but the attention weights are free to adapt based on the input spectrogram. We added **G1 gated attention** to break a rank bottleneck (mapping 321 frequency features through 16-dimensional heads to 67 bands), and initialized the queries via **SVD of the positional bias matrix** to avoid seed-dependent training instability.

The result: **696K parameters** (15% fewer than baseline) with a shared architecture that can, in principle, route spectral information adaptively.

## The First Surprise: Representation Collapse

We trained AdapTIGER and immediately hit a wall. The attention weights looked adaptive during training, but when we measured cross-input variability on held-out test samples, the standard deviation was essentially zero ($< 3 \times 10^{-5}$). The model had learned to produce **the same attention pattern regardless of input** --- effectively collapsing back to a fixed linear projection.

This makes sense in hindsight: with a small embedding dimension ($d=32$), the positional bias dominates the learned QK scores, and the model finds it easier to memorize one good attention pattern than to learn input-dependent routing.

![Cosine similarity matrices](analysis_outputs/sfc_interpretability/sfc_band_cosine_similarity.png)
*Band feature cosine similarity. Left: Baseline TIGER has diverse, structured band features. Middle/Right: Early AdapTIGER versions show near-complete collapse (everything correlated with everything). The regularized version recovers block structure.*

## Fighting Collapse: A Four-Part Regularizer

We designed **AdapTIGER-reg** with four auxiliary losses, each targeting a different failure mode:

1. **Cosine-similarity log-barrier:** Penalizes pairwise band feature similarity approaching $\pm 1$. A soft wall that prevents any two bands from becoming identical.

2. **Smoothness penalty:** Penalizes sharp jumps in the similarity matrix via discrete second derivatives. Adjacent bands should have gradually varying similarity profiles, not chaotic transitions.

3. **SIGReg (from self-supervised learning):** Projects band features onto random directions and penalizes deviation from an isotropic Gaussian. Encourages the 67 band embeddings to spread out in $\mathbb{R}^d$ rather than collapsing to a low-dimensional subspace.

4. **Cross-input adaptivity reward:** Maintains a small FIFO buffer of recent attention signatures and rewards the current input for differing from the buffer mean. This directly fights the "same attention for every input" collapse.

The total loss:

$$\mathcal{L} = \mathcal{L}_\text{sep} + \lambda_\text{SR}\mathcal{L}_\text{SIGReg} + \lambda_\text{col}\mathcal{L}_\text{collapse} + \lambda_\text{sm}\mathcal{L}_\text{smooth} - \lambda_\text{ad}\, r_\text{adapt}$$

The adaptivity reward is intentionally weak (2% of separation loss magnitude) --- we don't want random attention maps, just non-degenerate ones.

## The Second Surprise: Clean Beats Regularized

We trained three configurations on EchoSet (20K training mixtures, 2-speaker separation):

| Model | Params | Test SI-SDRi | Band Diversity |
|-------|--------|-------------|----------------|
| Baseline TIGER | 822K | **13.14 dB** | Eff. Rank 56.3/67 |
| AdapTIGER-clean | 696K | 11.45 dB | Eff. Rank 2.5/67 |
| AdapTIGER-reg (3 seeds) | 696K | 10.47 ± 0.29 dB | Eff. Rank 20.4/67 |

The regularizer works exactly as intended: it increases effective rank from 2.5 to 20.4 and drops band similarity from 0.71 to 0.08. But **it hurts separation quality**. AdapTIGER-clean, trained with separation loss only, outperforms the regularized variant by ~1.0 dB.

The interpretation: the auxiliary losses successfully prevent collapse and force diverse band representations, but they overconstrain optimization. The model spends capacity satisfying the regularizer instead of minimizing separation error. The clean model, despite having collapsed band features (effective rank 2.5), learns a separation-optimal solution within that collapsed subspace.

Both AdapTIGER variants trail the baseline by 1.7--2.7 dB. Replacing 67 independent modules with shared cross-attention is fundamentally harder --- the shared encoder must learn to distinguish all bands through soft attention, while the baseline has dedicated parameters for each band.

![Training dynamics](analysis_outputs/sfc_interpretability/sfc_val_loss_trajectory.png)
*Training dynamics. Left: Validation SI-SDR over epochs. The baseline (green) converges higher. AdapTIGER-reg seeds (purple) are more consistent than clean seeds (teal), but both plateau below baseline. Right: Gap to baseline over training --- it narrows but never closes.*

## What the Model Actually Learns

Despite the SI-SDRi gap, AdapTIGER's attention patterns reveal something genuinely interesting. The model learns **input-adaptive spectral routing**:

![Attention tracks input](analysis_outputs/sfc_interpretability/sfc_attention_spectrogram.png)
*Top: Input spectrograms (log magnitude) for three different test mixtures. Bottom: Corresponding attention-weight spectrograms. The attention patterns mirror the harmonic structure of the input --- brighter regions track the speaker's harmonics and formant transitions.*

The attention weight spectrogram visually mirrors the input's harmonic structure. Where the input has strong harmonics, the attention focuses; where it's quiet, the attention diffuses. This is exactly the input-adaptive behavior we wanted.

Even more telling: when we subtract attention maps from two different inputs, the difference is large exactly where the spectrograms differ:

![Attention difference](analysis_outputs/sfc_interpretability/sfc_attention_difference.png)
*Attention difference maps between pairs of test samples. The difference is concentrated where the two inputs have different spectral content --- confirming that the attention genuinely adapts to input-specific features rather than learning a fixed pattern.*

![Input adaptivity analysis](analysis_outputs/sfc_interpretability/sfc_input_adaptivity.png)
*Top-left: Cross-input attention variability heatmap (brighter = more adaptive). Highest adaptivity is along the diagonal (each band adapting within its own region) and in the low-frequency F0 zone for mid-frequency bands. Top-right: Per-band adaptivity scores. Bottom-left: Sample spread for the most adaptive band. Bottom-right: Attention entropy vs. hard band-split baseline.*

## Key Takeaways

**1. Shared cross-attention can replace per-band modules**, cutting parameters by 15% while learning meaningful input-dependent spectral routing. But the separation quality gap suggests that for very small models ($<$1M params), dedicated per-band parameters are still hard to beat.

**2. Representation collapse is real and severe** in lightweight cross-attention. With $d=32$ embeddings, the positional bias dominates and the model defaults to static attention. This wasn't reported in the original SFC work, which uses larger models ($d=64$, $H=4$).

**3. Anti-collapse regularization works but has a cost.** Our four-part regularizer successfully prevents collapse (effective rank 2.5 $\to$ 20.4), but the diversity pressure competes with the separation objective. For this model size, the unconstrained optimum appears to be a partially collapsed but separation-effective solution.

**4. SVD query initialization eliminates seed sensitivity.** Random query initialization caused up to 3 dB variance across seeds. Initializing from the SVD of the positional bias matrix provides a deterministic, structurally informed starting point that produces consistent training across all seeds.

**5. The attention patterns are genuinely interpretable.** Unlike the baseline's opaque per-band modules, AdapTIGER's cross-attention weights can be visualized and analyzed, revealing that the model learns to condition band processing on speaker-specific spectral features like F0 and harmonics.

## What's Next

The attention analysis reveals that narrow bands (width 1, covering individual frequency bins) can't benefit from soft attention --- they always attend to a single bin, collapsing to baseline behavior. A promising direction is a **hybrid architecture** that uses hard band-split for narrow bands and SFC only for wide bands, getting the best of both worlds. Additionally, the learned attention patterns could guide **automatic band-width discovery**, potentially reducing the 67-band count.

---

*This work was done as part of the Advanced Practical Deep Learning course at Tel Aviv University. The full paper and code are available in the project repository.*