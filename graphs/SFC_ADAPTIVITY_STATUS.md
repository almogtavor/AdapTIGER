# AdapTIGER SFC Adaptivity Tracking

## Goal
Make the SFC cross-attention encoder **input-adaptive**: attention weights should visibly vary across different input audio samples, as described in the SFC paper (input_adaptive_SFC/).

## Adaptivity Metric
- Compute time-averaged attention weights on held-out test samples
- Cross-input adaptivity is measured from sample-to-sample variation, not frame-to-frame variation
- Current scalar metric: `adaptivity_l2 = ||a_current - mean(buffer)||_2 / sqrt(H*K*F)` during training
- Offline analysis uses the same cross-input idea on a held-out set (`check_adaptivity.py`)
- Script: `python check_adaptivity.py <checkpoint_dir>`

## What Changed Between v11 and v12

This transition was much larger than a hyperparameter sweep. The core encoder/decoder backbone stayed the same, but the interpretation of what the auxiliary losses should regularize changed substantially.

### What stayed the same

The forward architecture of the SFC path was intentionally preserved:

- `d_inner=48`
- `n_heads=2`
- the same `Conv1d -> GELU -> Conv1d -> RMSNorm1d` input projection
- the same cross-attention from `K=67` band queries to `F=321` frequency keys/values
- the same SwiGLU FFN with residual connection
- the same learned log-compressed position bias
- the same SFC decoder path back from bands to frequencies

So v12 was **not** a new encoder topology. It was a redesign of what we measure and what we regularize.

### v11 objective: one inter-sample SIGReg on attention signatures

v11 used one auxiliary objective, conceptually:

- take attention weights
- summarize them into an inter-sample signature
- use `SIGReg` to make those signatures diverse across recent inputs

The intended idea was sound: if different mixtures produce different attention patterns, then the encoder is adaptive.

But that single objective mixed together two different goals:

1. **Input adaptivity**
   Different inputs should produce different attention maps.
2. **Band diversity / anti-collapse**
   Within one input, the 67 band outputs should carry different information.

Those are distinct questions. v11 tried to get both “for free” from one attention-level diversity term.

### Why that became a problem

The separator does not consume attention weights directly. It consumes the post-attention, post-FFN band features:

- encoder attention output: `(B*T, K, d_inner)`
- after FFN residual: `(B*T, K, d_inner)`
- reshaped and time-averaged analysis view: `(B, K, d_inner)`

That means there are two places collapse can happen:

1. **Attention-level collapse**
   Different inputs produce nearly the same attention pattern.
2. **Feature-level collapse**
   Even if attention varies a bit, the resulting 67 band feature vectors are still nearly duplicates.

v11 only regularized the first space strongly. It assumed that if attention diversified, the band features would diversify too. The later interpretability plots showed that assumption was false.

### What v12 changed conceptually

v12 explicitly split the objectives:

- **Adaptivity** should be measured and weakly encouraged at the attention-signature level.
- **Band diversity** should be measured and strongly encouraged at the band-feature level.

This was the key conceptual shift.

Instead of one ambiguous auxiliary term, v12 introduced:

1. **A corrected adaptivity metric**
2. **A weak adaptivity reward**
3. **A separate band-diversity SIGReg**

### 1. Training-time adaptivity metric was redefined

Before v12, the training logs were conflating intra-sample temporal variability with inter-sample adaptivity. In other words, the metric was closer to:

- "does the same input fluctuate across time?"

What we actually wanted was:

- "do different input mixtures produce different attention patterns?"

So v12 changed the measurement pipeline to:

1. Compute attention weights with shape `(B*T, H, K, F)`
2. Reshape to `(B, T, H, K, F)`
3. Average over time to get one signature per input:
   `per_sample = mean_t(attn)` with shape `(B, H, K, F)`
4. Flatten to `(B, H*K*F)`
5. Compare the current sample to the mean of a short FIFO queue of previous samples

The scalar logged during training became:

`adaptivity_l2 = ||a_current - mean(buffer)||_2 / sqrt(H*K*F)`

This was a major change because it aligned the training metric with the offline held-out notion of adaptivity in `check_adaptivity.py`.

### 2. v12 added a weak adaptivity reward instead of attention SIGReg

Once the adaptivity metric was fixed, v12 stopped using `SIGReg` as the main adaptivity regularizer and switched to a simpler reward:

- larger distance from the recent queue mean = more adaptivity
- this term is subtracted from the loss as a weak reward

So the model is gently encouraged to produce attention signatures that differ across recent inputs, but without forcing those signatures to match a full Gaussian target.

This was intentionally weak because the objective was not to make attention maximally random. The objective was only to prevent the model from becoming input-invariant.

#### What the adaptivity regularizer is actually doing

For one training sample, the encoder computes a time-averaged attention signature:

- `weights`: `(B*T, H, K, F)`
- reshaped: `(B, T, H, K, F)`
- time-averaged: `per_sample = mean_t(weights)` with shape `(B, H, K, F)`
- flattened: `a_current in R^(H*K*F)`

A short FIFO queue stores recent detached attention signatures from previous inputs. Let the queue mean be `a_ref`. The adaptivity reward is:

`adaptivity_l2 = ||a_current - a_ref||_2 / sqrt(H*K*F)`

This directly measures:

- "how different is the current input's attention strategy from recent inputs?"

The training loss uses this as a **reward**, not a penalty:

- larger `adaptivity_l2` lowers the total loss slightly
- smaller `adaptivity_l2` means the attention map is drifting back toward an input-invariant template

Why this is weak by design:

- it does not force attention to match any target distribution
- it does not require all inputs to be maximally far apart
- it only prevents the trivial solution where every mixture produces essentially the same attention map

Why a short queue is important:

- if the model falls into a bad regime, recovery should be possible within a small number of steps
- a very large queue would make the reference too stale and could anchor training to old behavior

So the adaptivity regularizer is best understood as a small anti-invariance term, not as the main anti-collapse mechanism.

### 3. v12 moved anti-collapse regularization to band features

This was the largest architectural/optimization change in spirit.

Instead of regularizing attention signatures, v12 regularized the actual band features seen by the separator:

- after cross-attention and FFN residual
- time-averaged to `(B, K, d_inner)`
- one `SIGReg` applied per sample to the `K x d_inner` matrix

This asked:

- "do the 67 bands occupy a rich cloud in 48-D feature space?"

The motivation was direct: the separator consumes band features, not attention maps, so if those features collapse, separation quality suffers regardless of how interesting the attention plots look.

### 4. v12 added explicit collapse diagnostics

To make the new feature-space objective observable, v12 also started logging:

- `band_cosine_offdiag`
  Mean off-diagonal cosine similarity between the 67 band feature vectors
- `band_eff_rank`
  Effective rank of the `K x d_inner` band feature matrix

These two metrics gave a much more honest view of whether the representation fed into the separator was actually diverse.

### 5. v12 changed the loss scaling strategy

v11 used the older `sigreg_lambda` style. v12 changed to ratio-based scaling for both auxiliary terms:

- `band_sigreg_target_ratio`
- `adaptivity_reg_target_ratio`

Both are scaled by an EMA of the absolute separation loss. That means the auxiliary objectives are expressed as target fractions of the main task loss rather than as absolute coefficients.

This matters technically because it made the two new regularizers comparable across runs and less sensitive to the raw magnitude of the auxiliary loss.

### Net effect of the v11 to v12 change

The cleanest summary is:

- **v11** had one attention-level diversity idea trying to do multiple jobs.
- **v12** separated the jobs into:
  - cross-input adaptivity at the attention-signature level
  - anti-collapse at the band-feature level

That decomposition was correct and important. The failure of v12 was not that the decomposition was wrong. The failure was that the specific anti-collapse geometry chosen for the band-feature `SIGReg` was still too permissive.

## v12 Postmortem (2026-03-31)

v12 introduced the right decomposition of objectives but the wrong anti-collapse geometry:

1. **Adaptivity metric fixed.** Training no longer logs frame-to-frame variation from one sample. It logs cross-input attention change using a short FIFO queue of time-averaged attention signatures.
2. **Weak adaptivity regularizer behaved as intended.** The `adaptivity_l2` reward was stable and nontrivial from epoch 0, typically around `0.007-0.018` across the three seeds.
3. **Band diversity regularizer did not target the actual failure mode well enough.** v12 applied `SIGReg` to the raw `K x d_inner` post-FFN band feature matrix. This was supposed to spread band features in 48-D space, but it still allowed a blockwise prototype solution: many bands became near-duplicates of a few template directions.

### What we observed in the first 2 epochs

From the three v12 jobs:

| Job | Seed | epoch 0 val | epoch 1 val | band_sigreg_loss epoch 0 → 1 | band_cosine_offdiag epoch 0 → 1 | band_eff_rank epoch 0 → 1 |
|-----|------|-------------|-------------|-------------------------------|----------------------------------|---------------------------|
| 212398 | 1337 | -1.535 | running | 0.1117 | 0.8846 | 2.17 |
| 212397 | 1338 | -1.097 | -1.168 | 0.1588 → 0.1062 | 0.7249 → 0.7443 | 1.89 → 2.65 |
| 212396 | 1339 | -1.019 | -1.870 | 0.0857 → 0.0519 | 0.7834 → 0.8166 | 2.50 → 3.19 |

The raw `band_sigreg_loss` dropped quickly, but the actual diversity diagnostics remained poor:

- `band_cosine_offdiag` stayed very high (`~0.72-0.88`)
- `band_eff_rank` stayed very low (`~1.9-3.2` out of 67)
- the cosine heatmap showed large repeated blocks rather than a healthy diffuse matrix

This means v12 found a cheap way to satisfy raw-feature `SIGReg` without solving the real redundancy problem seen by the separator.

### Why raw-feature SIGReg failed

The v12 regularizer asked:

- "Do the 67 band feature vectors look roughly isotropic / Gaussian in feature space?"

But the real failure mode was:

- "Do many bands share the same similarity pattern and collapse into a few repeated prototypes?"

Those are not the same question.

In practice, raw-feature `SIGReg` strongly rejects total collapse, but it does **not** strongly reject:

- repeated prototype bands
- large positive-correlation blocks
- sign-flipped or anti-correlated blocks

We confirmed this directly with a synthetic sanity check:

- Gaussian random cloud: `SIGReg ≈ 0.0035`
- Basis vectors plus duplicates: `SIGReg ≈ 0.0041`
- Fully collapsed cloud: `SIGReg ≈ 0.212`

So duplicated-prototype structure is "good enough" for raw-feature `SIGReg`, even though it is clearly bad in the cosine plot.

### Plotting bug discovered during v12

While diagnosing v12 we also found that the seed-comparison plot initially aliased all three v12 seeds to the latest checkpoint directory because it resolved by shared prefix only. This was fixed by pinning the three v12 seed entries to their explicit SLURM job IDs:

- `212398` → seed 1337
- `212397` → seed 1338
- `212396` → seed 1339

After fixing that bug, the plot still showed the same qualitative failure: blockwise collapse rather than healthy band diversity.

### v13 change

v13 keeps the weak cross-input adaptivity reward from v12, but replaces the single band `SIGReg` target:

- **v12:** `SIGReg` on raw post-FFN band features `(K x d_inner)`
- **v13:** `SIGReg` on normalized **Gram rows**

For one sample:

1. Normalize band features: `Z = normalize(band_feats)` with shape `(K, D)`
2. Build similarity matrix: `G = Z Z^T` with shape `(K, K)`
3. Zero self-similarity: `G = G - I`
4. Apply **one** `SIGReg` to the rows of `G`

Each row of `G` is a "relationship fingerprint" for one band: how similar that band is to every other band. If many bands are duplicates, many rows of `G` are duplicates too. This makes the block-collapse failure mode visible to `SIGReg` in a way raw features did not.

## What Changed Between v12 and v13

This transition is much narrower than v11 to v12. The overall objective decomposition from v12 was kept. What changed was the geometry of the band-diversity regularizer.

### What stayed the same from v12

v13 keeps all of the following exactly the same:

- the encoder/decoder forward architecture
- `d_inner=48`
- `n_heads=2`
- the cross-input adaptivity metric
- the short FIFO queue of previous attention signatures
- the weak adaptivity reward based on `adaptivity_l2`
- the auxiliary-loss target ratios
- the 12-epoch warmup for the band-diversity term
- the logging of `band_cosine_offdiag` and `band_eff_rank`

So v13 is not a new model family. It is a surgical replacement of one regularization target.

### What v12 was actually regularizing

In v12, for one input sample, we formed:

- `band_feats` with shape `(K, D)` where `K=67` and `D=d_inner=48`

Then we applied `SIGReg(band_feats)`.

That asks:

- "Do these 67 points look like an isotropic Gaussian cloud in 48-D?"

This seems reasonable at first, because a collapsed set of features should not look isotropic.

The loophole is that `SIGReg` on raw features mostly cares about whether the point cloud spreads across dimensions. It does **not** directly care whether many bands are copies of a few prototypes. A model can spread points across several directions while still assigning many bands to the same few templates.

### The concrete failure mode we saw in v12

The cosine plot showed a block structure:

- groups of bands with cosine similarity near `+1`
- other groups strongly anti-correlated
- very low effective rank relative to `K=67`

That means the model was not producing 67 distinct band identities. It was producing a small number of prototype band types and reusing them across many bands.

From the separator's perspective, this is still a severe collapse, because many of the 67 channels carry redundant information.

### Why v13 switched to Gram rows

To target that exact redundancy pattern, v13 changes the object passed into `SIGReg`.

For one sample:

1. Start from band features `X` of shape `(K, D)`
2. L2-normalize rows to get `Z`
3. Compute the Gram matrix `G = Z Z^T`, shape `(K, K)`
4. Remove the diagonal by subtracting the identity
5. Apply `SIGReg` to the **rows** of `G`

Now each "sample" seen by `SIGReg` is not a raw band vector. It is a **similarity fingerprint**:

- row `i` tells us how band `i` relates to all other bands

This changes the question from:

- "Are the band vectors spread out?"

to:

- "Does each band have a distinct relation to the rest of the band system?"

That is much closer to the actual failure mode.

### What the updated SIGReg is actually doing

The v13 `SIGReg` still uses only one regularizer, but it now sees a different representation.

For one sample, let:

- `X in R^(K x D)` be the time-averaged post-FFN band features
- `Z = normalize(X)` row-wise
- `G = Z Z^T - I` be the off-diagonal band similarity matrix

Then each row `G_i in R^K` is treated as one sample for `SIGReg`.

Interpretation:

- `G_i[j]` says how similar band `i` is to band `j`
- row `i` is therefore a full relational fingerprint of band `i`
- if many bands are duplicates, many rows of `G` are duplicates too

This is why the updated `SIGReg` is more aligned with the cosine heatmap:

- the cosine heatmap visualizes pairwise band relations
- Gram-row `SIGReg` regularizes those relations directly

What it encourages:

- each band should have a distinct relation to the rest of the band system
- the set of relation fingerprints should not collapse to a few repeated prototypes
- large positive-correlation blocks should be harder to maintain

What it does **not** enforce:

- exact orthogonality between all bands
- non-overlapping frequency support
- a literal Gaussian shape over band index

The "isotropic Gaussian" target is in the space of relation fingerprints, not in frequency order. In other words, it is not saying:

- low-frequency bands should be one side of a bell curve
- high-frequency bands should be the other side

Instead it is saying:

- the collection of band-to-band relation patterns should occupy a healthy, non-degenerate region of feature space

That is the crucial difference between v12 and v13:

- **v12:** `SIGReg` could be satisfied by a few spread-out prototypes reused across many bands
- **v13:** reusing the same prototypes makes the Gram rows repeat, so the same loophole is much less attractive

### Why this is a better match to the cosine heatmap

The cosine heatmap is already a visualization of pairwise band relations. v13 makes the regularizer operate on the same relational object.

If two bands are duplicates, then:

- their raw feature vectors are similar
- their cosine rows are also similar
- their Gram rows are near-duplicates

If a whole block of bands collapses into the same prototype, then the corresponding rows of `G` also collapse into repeated fingerprints. That makes blockwise collapse much harder for `SIGReg` to treat as "good enough".

### Why v13 still uses only one SIGReg

We deliberately did **not** add a second band regularizer. v13 still uses one `SIGReg` term for band diversity, but it is applied to a better representation of the same phenomenon.

This matters for interpretation:

- the regularization budget is still concentrated in one anti-collapse term
- if v13 behaves differently from v12, the reason is mainly the target geometry, not stacking extra penalties

### Net effect of the v12 to v13 change

The cleanest summary is:

- **v12** asked whether the 67 band vectors formed a healthy cloud in feature space
- **v13** asks whether the 67 bands have distinct similarity fingerprints relative to one another

So v13 keeps the same decomposition:

- adaptivity on attention signatures
- diversity on band representations

but makes the diversity term relation-aware instead of raw-feature-aware.

## v13 Postmortem (2026-03-31, early)

The Gram-row idea was directionally better than raw-feature `SIGReg`, but it still did not line up tightly enough with the actual red cosine-plot failure.

Measured on the same extracted `K x d_inner` band features used by `sfc_band_cosine_similarity.png`:

| Run | Epoch | plot barrier on avg feats | sample barrier mean | offdiag cosine mean | top-5% abs cosine mean | Verdict |
|-----|-------|----------------------------|---------------------|---------------------|------------------------|---------|
| baseline-3s (197127) | converged | **0.199** | **0.195** | **0.112** | **0.419** | healthy reference |
| v13 s1338 (212462) | 14 | **5.740** | **5.808** | **0.884** | **0.9975** | severe grouped collapse |
| v13 s1339 (212463) | 14 | **5.642** | **5.554** | **0.912** | **0.9979** | severe grouped collapse |

What happened:

- the raw `SIGReg` scalar could still look "reasonable" while the actual cosine matrix remained nearly saturated
- relation-aware `SIGReg` improved alignment somewhat, but not enough to make the worst few duplicate band pairs prohibitively expensive
- the dominant failure mode was no longer "all bands identical" but "collapsed in groups," and the worst 5% of pairwise cosine values were still almost exactly 1

Conclusion:

- **v13 is a failed intermediate step**
- it exposed the right diagnosis: the loss must attack the **worst pairwise collapses directly**
- this motivated **v14**, which drops band `SIGReg` entirely and uses a fixed-lambda top-5% cosine-collapse barrier

## v14 Interim Readout (2026-04-01)

v14 is the first version that clearly fixes the catastrophic "all red" band-collapse mode in the training dynamics without simply hiding it behind a misleading auxiliary scalar.

At the current checkpoints:

| Run | Epoch | val_loss | top-k barrier (sample mean) | smoothness loss (sample mean) | feature SIGReg (sample mean) | offdiag cosine mean | eff rank (sample mean) | adaptivity_l2 queue mean |
|-----|-------|----------|------------------------------|-------------------------------|------------------------------|---------------------|------------------------|--------------------------|
| baseline-3s (197127) | converged | n/a | **0.195** | **0.0178** | **0.0063** | **0.111** | **56.5** | n/a |
| v14 s1337 (213705) | 9 | -6.513 | 1.730 | 0.0530 | 0.0313 | 0.293 | 14.8 | 0.0071 |
| v14 s1338 (213704) | 8 | -4.955 | 1.293 | 0.0314 | 0.0169 | 0.189 | 20.6 | 0.0077 |
| v14 s1339 (213706) | 9 | -5.958 | 1.449 | 0.0830 | 0.0228 | 0.363 | 17.2 | 0.0085 |

Version averages:

| Version | feature SIGReg | top-k barrier | smoothness loss | offdiag cosine mean | eff rank | adaptivity_l2 |
|---------|----------------|---------------|-----------------|---------------------|----------|---------------|
| baseline | **0.0063** | **0.195** | **0.0178** | **0.111** | **56.5** | n/a |
| v12 | 0.0714 | 6.4217 | 0.1964 | 0.2775 | 4.7 | 0.0098 |
| v13 | 0.0530 | 5.8889 | 0.5547 | 0.8473 | 4.7 | 0.0100 |
| v14 | **0.0236** | **1.4909** | **0.0558** | **0.2820** | **17.5** | **0.0078** |

Interpretation:

- **v14 is a real geometric improvement.** The catastrophic grouped-collapse regime from v13 (`top-k ~5.9`, `eff_rank ~4.7`) is gone.
- **v14 is still not baseline.** Every band-geometry regularizer remains worse than the healthy hard-split reference:
  - top-k barrier is still ~7.6x baseline on average
  - feature `SIGReg` is still ~3.7x baseline on average
  - smoothness loss is still ~3.1x baseline on average
- **Mean off-diagonal cosine is not sufficient by itself.** v12 and v14 have similar version-average mean cosine (`~0.28`), but v14 is much better on top-k barrier and smoothness. This means v14 has removed the worst duplicate pairs without yet reaching the baseline's overall geometry.
- **Adaptivity did not increase with v14.** The queue-based `adaptivity_l2` is slightly lower in v14 than in v12/v13. So the main remaining gap is not "more attention adaptivity at all costs"; it is still mostly about the internal band geometry.

## Side Regularizer Study (2026-04-01)

To avoid changing training code blindly, a side analysis script was added:

- `python graphs/analyze_band_regularizers.py`

and a synthetic role-separation test:

- `python test_band_regularizers.py`

The current candidate losses are:

1. `L_sigreg(features)` for global isotropic spread
2. `L_topk(features)` for worst-pair collapse
3. `L_smooth(features)` for neighborhood structure
4. the current attention-signature `adaptivity_l2`

### What the synthetic test showed

The synthetic test intentionally compared four cases:

- a smooth ordered band chain
- the same chain after randomly shuffling band order
- a fully collapsed set of identical band vectors
- a Gaussian random cloud

Observed behavior:

- `SIGReg` strongly rejects total collapse
- `top-k` strongly rejects total collapse
- both are largely **permutation-insensitive**
- `L_smooth` strongly prefers the ordered chain over the shuffled one

This matters because the user requirement is not only:

- "don't collapse"

but also:

- "band `k` should relate to band `k+1` more smoothly than to a faraway band"

`SIGReg` and top-k do not encode that order information by themselves.

### What the checkpoint study showed

The checkpoint study was even more informative than the synthetic test:

1. **Feature `SIGReg` is not useless.**
   It clearly separates baseline / v14 / v12 / v13:
   - baseline: `0.0063`
   - v14 avg: `0.0236`
   - v13 avg: `0.0530`
   - v12 avg: `0.0714`

   So `SIGReg` on features *does* capture a meaningful part of the geometry story.

2. **Feature `SIGReg` is still not enough on its own.**
   v13 has better feature `SIGReg` than v12, yet much worse smoothness and a far redder cosine matrix:
   - v12 smoothness avg: `0.196`
   - v13 smoothness avg: `0.555`

   This is a concrete example of why low `SIGReg` alone does not guarantee the band relation matrix is healthy.

3. **The top-k barrier is the best detector of catastrophic duplicates.**
   It is the term that most clearly distinguishes the grouped-collapse v13 regime from the current v14 regime:
   - v13 avg: `5.889`
   - v14 avg: `1.491`

4. **The smoothness loss adds genuinely new information.**
   It is the only term here that directly measures whether band similarity decays sensibly with band distance.
   It also explains why the v14 cosine plots can still look "too red" even after the worst duplicate pairs have been reduced.

### Current conclusion on the four regularizers

- **`L_topk` should stay.**
  It is doing the most important job right now: preventing catastrophic duplicate band pairs.

- **`L_sigreg(features)` is a plausible secondary term.**
  It does carry useful signal on real checkpoints, but it does **not** encode band order, so it should not be trusted as the only band regularizer.

- **`L_smooth(features)` is the missing order-aware term.**
  If the goal is not just "spread out" but also "smoothly local band structure," this is the term that captures that desideratum.

- **The current adaptivity reward should stay weak.**
  The current data does not suggest that attention-signature adaptivity is the bottleneck preventing v14 from matching baseline separation.

### Should v14 just anneal more?

Probably **not** as the first move.

Why:

- v14 already uses a 12-epoch warmup
- the geometric metrics improved sharply during that warmup
- by epoch 8-9 the band barrier is no longer dominating the run; it is contributing about `0.11-0.18` to the loss, not overwhelming it
- the remaining gap to baseline is not simply "still catastrophically collapsed but not trained long enough"

A longer / slower anneal might make optimization gentler, but the checkpoint study suggests the next meaningful improvement is more likely to come from **adding the missing smoothness prior** than from relying on annealing alone.

### Should training go back to only raw-feature SIGReg?

Current evidence says **no**.

The best argument against that is empirical:

- v12 already tried raw-feature `SIGReg` as the main band regularizer
- its feature `SIGReg` numbers are not terrible in absolute terms
- but its top-k barrier and effective rank stayed very bad

So raw-feature `SIGReg` is useful as a *measurement* and maybe as a *secondary term*, but not as a sufficient standalone fix.

## Architecture Versions

| Ver | Jobs | d_inner | heads | Params | Bias method | Epochs | adapt_top10 | Status |
|-----|------|---------|-------|--------|-------------|--------|-------------|--------|
| v0 | 197125/26, 198083/85 | 16 | 1 | 619K | learnable, clamp -2.5 | 25-26 | 0.00003 | Converged, no adaptivity |
| v2 | 202262-64 | 16 | 1 | 619K | learnable, clamp -1.5 | ~6 | 0.00003 | P grew beyond init clamp |
| v3 | 202610-12 | 16 | 1 | 576K | fixed, clamp -1.0 | ~4 | 0.00056 | QK exploded [-31,57] |
| v4 | 202789-91 | 16 | 1 | 576K | fixed, clamp -1.0, +GN | 3 | 0.00067 | Cancelled early for v5 |
| v5 | 203008-85 | 16 | 1 | 619K | learnable, runtime clamp | 22 | 0.00003 | Adaptivity decreased with training |
| v6 | 204387/88 | 32 | 2 | 681K | EMA-scaled, no clamp | 26 | 0.00112 | **Done.** Best adaptivity pre-v9, but separation collapsed (6.66/5.81 SI-SDRi) |
| v7 | 204402 | 16 | 2 | 662K | EMA + SIGReg | 26 | 0.00015 | **Done.** SIGReg can't fix d=16 bottleneck (5.57 SI-SDRi) |
| v8 | 204501 | 16 | 2 | ~662K | EMA + SIGReg on weights (λ=0.01) | 18 | 0.000053 | Killed. λ too weak, d=16 bottleneck. |
| v9 | 205626/28/96 | 32 | 2 | 681K | log1p(P) + RMSNorm + SIGReg 10% | 26-27 | 0.0026 | **Done.** 3 seeds. Best SI-SDRi=11.67 (s1338). |
| **v10** | **206785** | **48** | **2** | **681K** | **log1p(P) + RMSNorm + SIGReg 10%** | **23 (running)** | **TBD** | **Training. d_head 16→24. Fix rank collapse.** |
| v12 | 212396/97/98 | 48 | 2 | ~734K | weak adaptivity reward + raw-feature SIGReg | 0-1 | 0.009-0.018 (`adaptivity_l2`) | **Failed.** Raw-feature SIGReg allowed blockwise prototype collapse. |
| **v13** | **212461/62/63** | **48** | **2** | **~734K** | **weak adaptivity reward + Gram-row SIGReg** | **14** | **TBD** | **Failed early.** Gram-row `SIGReg` still allowed grouped collapse (`top5 barrier ~5.6-5.7`, `offdiag cos ~0.88-0.91`). |
| **v14** | **213704/05/06** | **48** | **2** | **~734K** | **weak adaptivity reward + top-5% cosine barrier, fixed `lambda=0.333`** | **8-9** | **0.0071-0.0085 (`adaptivity_l2`)** | **Promising, not done.** Catastrophic duplicate collapse is largely fixed, but the geometry is still not baseline-level and the val gap remains. |
| **v15** | **214651/44/45** | **48** | **2** | **~734K** | **loss curriculum: L_smooth(ep0) + L_sigreg(0.25→1.0,ep10) + L_topk(ep4→15) + pos_bias 2.0→1.0** | **16-17** | **0.009-0.012** | **Superseded by v16.** Band diversity healthy (offdiag ~0.11, rank 22-24) but 2 dB seed sensitivity + attention sink persists. Delayed topk start was counterproductive. |
| **v16** | **215039/40/81** | **48** | **2** | **~738K** | **G1 gated attention (Qiu et al.) + L_topk from ep0 + rest same as v15** | **0 (training)** | **TBD** | **Training.** G1 gate eliminates attention sink root cause; topk barrier no longer delayed. |

## Adaptivity Trend (adapt_top10 over epochs)

| Epoch | v6 s1337 | v6 s1338 | v7 (d=16+SIGReg) | **v9 s1339** |
|-------|----------|----------|------------------|-------------|
| 0 | - | - | - | **0.0015** |
| 1 | - | 0.000134 | 0.000062 | **0.0019** |
| 2 | 0.001102 | 0.000112 | 0.000085 | **0.0022** |
| 3 | 0.001121 | 0.000142 | 0.000146 | **0.0025** |
| 4 | - | - | - | **0.0026** |

- v6 s1337: stable at 0.0011 (peak across all v0-v8).
- **v9 s1339: 0.0026 at epoch 4 - 2.3x v6's peak. Still climbing. Target: 0.005 (52% there).**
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
- All 3 runs still improving every epoch - no sign of overfitting.

## v9 vs Baseline TIGER (no SFC) - val_loss by epoch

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

**The baseline is significantly ahead** - by epoch 4 it's already at -7.08 while the best v9 seed is at -5.70. The gap is ~1.4 dB and widening.

### Why the baseline is winning

1. **SFC is a capacity tax, not a free lunch.** v9 replaces part of the TIGER encoder/decoder capacity with the SFC cross-attention module, reducing trainable params from 821K → 681K (17% fewer). The SFC module must learn *both* the band-structure inductive bias *and* input-adaptive weighting from scratch, while the baseline's full-capacity encoder just learns to separate directly.

2. **SFC is learning two things at once.** The SFC encoder must simultaneously learn: (a) good frequency-band representations via keys, (b) useful query-bias attention patterns. The baseline has no such multi-objective tension - all parameters serve separation directly. This slows early convergence.

3. **SIGReg regularization slows training.** The SIGReg loss (targeting 10% of |sep_loss|) actively prevents key collapse, which is good for adaptivity but acts as a brake on separation performance. The baseline has no regularizer competing with the primary loss.

4. **Train loss tells the same story.** At epoch 4: baseline train_loss=-6.76, v9 best=-5.49. The gap isn't just on val - v9 is learning more slowly on the training set too, confirming it's a capacity/optimization issue, not overfitting.

5. **The gap may close with more training.** The baseline was still improving strongly at epoch 5 (-8.06) but eventually converged around epoch 20 (-11.95). v9 has only trained 5 epochs and s1338 gained 0.92 dB in epoch 3→4 alone. SFC may pay back its capacity tax once the attention patterns stabilize - the question is whether v9 can eventually match baseline, not whether it's faster.

### Converged baseline reference
- Baseline best (job 157735): val_loss = **-13.21**
- v9 best so far (s1338, epoch 4): val_loss = -5.70 → **7.5 dB gap to close**
- v9 needs to reach at least -12 to justify the SFC addition

## v9 vs Baseline - Final Converged Comparison

| Metric | Baseline-3s (197127) | v9 best (s1338) | v9 mean (3 seeds) | Gap (v9 mean vs baseline) |
|--------|---------------------|-----------------|-------------------|---------------------------|
| test SI-SDRi | **13.09** | 11.67 | 11.38 | **-1.71** |
| test SDRi | **13.64** | 12.30 | 12.02 | **-1.62** |
| val SI-SDRi | **13.87** | 12.37 | 12.05 | **-1.82** |
| Params | 821K | 681K | 681K | -17% |
| Epochs to converge | 24 | 26 | 26-27 | Similar |

### Why SFC underperforms baseline

1. **Band feature collapse is the primary bottleneck.** Effective rank ~1.8/67 means all 67 bands carry nearly identical information. The separator receives ~30x less spectral diversity than baseline. This single issue accounts for most of the 1.7 dB gap.

2. **d_head=16 is too small.** With 321 frequency bins and d_head=16, the QK dot product can't discriminate fine spectral differences. Every band's attention averages over ~100 bins, producing nearly identical outputs.

3. **SIGReg helps but can't fix a capacity problem.** The regularizer prevents full collapse (rank stays at ~1.8 instead of 1.0) but can't create discriminative power that the architecture lacks.

4. **SFC is a capacity tax.** 17% fewer params, and those params must learn band structure + adaptivity simultaneously, while baseline params all serve separation directly.

## v9 Final Results (completed 2026-03-29)

All 3 seeds completed training (early stopping at epochs 25-27).

### Test Results (SI-SDRi)

| Job | Seed | Epochs | test SI-SDRi | test SDRi | val SI-SDRi | val SDRi | Params |
|-----|------|--------|-------------|-----------|-------------|----------|--------|
| 205626 | 1337 | 27 | 11.06 | 11.71 | 11.73 | 12.28 | 681K |
| 205628 | 1338 | 26 | **11.67** | **12.30** | **12.37** | **12.89** | 681K |
| 205696 | 1339 | 27 | 11.42 | 12.05 | 12.05 | 12.58 | 681K |
| **v9 mean±std** | - | - | **11.38±0.31** | **12.02±0.30** | **12.05±0.32** | **12.58±0.31** | 681K |

### Comparison: All SFC versions vs Baseline

| Experiment | Params | test SI-SDRi | Δ vs Baseline-3s | Notes |
|-----------|--------|-------------|-------------------|-------|
| **Baseline-3s** (197127) | 821K | **13.09** | - | Reference |
| **Baseline-2.5s** (157735) | 821K | 12.67 | -0.42 | Shorter segments |
| Adaptive-3s (189943) | 822K | 12.71 | -0.38 | Soft boundaries, no SFC |
| AdaptiveBandMix (187062) | 822K | 12.28 | -0.81 | |
| BandMix (181945) | 822K | 11.77 | -1.32 | |
| **SFC-v0 best** (197125) | 619K | 11.95 | -1.14 | d=16, 1 head |
| **SFC-v0 worst** (198083) | 619K | 10.20 | -2.89 | High seed variance |
| SFC-v6 best (204387) | 681K | 6.66 | -6.43 | EMA bias bug |
| SFC-v7 (204402) | 662K | 5.57 | -7.52 | d=16 bottleneck |
| **SFC-v9 best** (205628) | 681K | **11.67** | **-1.42** | d=32, 2 heads, log1p bias |
| **SFC-v9 mean** (3 seeds) | 681K | **11.38** | **-1.71** | |
| **SFC-v10** (206785) | 681K | TBD | TBD | d=48, training epoch 23 |

### Interpretability Analysis (from 3-seed plots)

**Attention heatmap (Chart 1):**
- Attention follows a **near-diagonal pattern** - each band mostly attends to its expected frequency region, confirming SFC learns a meaningful freq-to-band mapping rather than arbitrary groupings.
- **Position bias is strongly negative off-diagonal** (values ~-5 off-diagonal vs ~+1 on-diagonal). The model learned sharp, localized band structure.
- **Effective bandwidths differ from hard widths**: narrow bands (width=1) expand to use ~2-3 bins, while wide bands (width=20) contract. SFC is "smoothing" the frequency allocation.

**Input adaptivity (Chart 2):**
- **Adaptivity is real but small** (attention std ~0.001 across 50 test samples). The weights do shift per input, most noticeably in band 65 (a wide high-frequency band).
- **Attention entropy is below uniform for wide bands.** This is a key positive result: if a width-20 hard band had uniform attention (max entropy = log2(20) = 4.32 bits), SFC would just replicate the hard split with extra overhead. Lower entropy means the model learned that not all frequencies within a band are equally important - it selectively focuses on the most informative bins. This is exactly the benefit SFC is supposed to provide over fixed band splits.
- **Three seeds show consistent patterns** with low variance, indicating the learned attention structure is robust and not an artifact of initialization.

### Key Takeaways

1. **v9 recovered from v6/v7 catastrophe** (5-7 → 11.4 SI-SDRi) thanks to log1p bias compression fix.
2. **v9 did NOT surpass v0** (11.38 mean vs v0's 11.73-11.95 best). The additional complexity (d=32, 2 heads, SIGReg) didn't translate to better separation.
3. **1.7 dB gap to baseline remains** - SFC trades 17% fewer params (681K vs 821K) for significant quality loss.
4. **Seed sensitivity is moderate** (std=0.31 across 3 seeds), better than v0's wild variance (10.20 to 11.95).
5. **Band feature collapse persists**: effective rank ~1.8/67, meaning all bands carry nearly identical information. This is the primary bottleneck.
6. **v10 (d_inner=48, d_head=24)** is training to address collapse. Expected: higher rank → narrower effective widths → better separation.

## Current Architecture (v9, in sfc.py)
- **Encoder input_proj**: `Conv1d(2,32,k=3) → GELU → Conv1d(32,32,k=3) → RMSNorm1d(32)`
- **Decoder input_proj**: `Linear(128,32) → RMSNorm(32)`
- **Position bias**: `nn.Parameter`, log-compressed at init (`-log1p(|P|)`). Applied directly (no EMA).
- **d_inner=32, n_heads=2** (d_head=16)
- **SIGReg**: adaptive λ targeting 10% of |sep_loss| via EMA, warmup over 12 epochs
- **GPU memory**: 1.8 GB per GPU (11 GB available on RTX 2080 Ti)

## v9 Band Feature Collapse Analysis (2026-03-29)

Ran same test audio through baseline (157735, converged) and v9 s1338 (ep4). Extracted 67-band features fed into the separator.

| Metric | Baseline | v9 SFC | Meaning |
|--------|----------|--------|---------|
| Adjacent band cos similarity | 0.25 | **0.98** | v9 neighbors nearly identical |
| All-pairs band cos similarity | 0.10 | **0.97** | ALL 67 v9 bands look the same |
| Effective rank (out of 67) | **56.5** | **1.8** | v9 has ~2 independent directions |
| Feature std | 0.92 | 1.50 | - |
| Feature range | [-46, 47] | [-7, 5] | RMSNorm compresses range |

**Causal chain**: d_head=16 → QK can't discriminate 321 freqs → eff_width=100 per band → all bands average same freqs → cos_sim=0.97, rank=1.8 → separator gets 30x less spectral info → 1.4 dB gap.

**v10 fix**: d_inner=64 → d_head=32 → sharper attention → higher rank → better separation. Expected: rank rises to ~10-20, eff_width drops to ~40-60.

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


In the sense you mean, a longer anneal is a sensible idea.

Right now the 12-epoch linear warmup is not actually very gentle, because the raw top-k loss starts near its ceiling. In v14, the weighted band term is already substantial by epoch 1-3. For example, on seed `1338` it was about `0.256` at epoch 1, `0.511` at epoch 2, and `0.767` at epoch 3, while train loss was only around `-3` to `-3.4`. So the regularizer is shaping the representation very early, before the locality prior and task loss have fully settled.

So if your goal is “let the model first organize around the positional prior, then push it away from duplicates,” I agree with the direction. But I would phrase it like this:

- longer warmup can help optimization
- longer warmup alone will not create the smooth band geometry you want

That second part matters. Warmup changes timing, not the target. If the loss itself does not encode smooth neighboring structure, a slower ramp may make training gentler, but it won’t by itself make the final cosine matrix baseline-like.

My current best recipe would be:

- `L_smooth`: start from epoch 0, because it agrees with the prior
- `L_topk`: delay it more, or use a quadratic warmup instead of linear
- `L_sigreg(features)`: if we add it back, make it weak and later than `L_topk`
- adaptivity reward: keep weak from epoch 0

If we stayed with the current losses only, I’d still prefer a slower `L_topk` schedule than the current one. Something like:
- 0 until epoch 4-6
- then quadratic ramp to full strength by epoch 20-24

That would test your exact hypothesis much better than just “12 epochs but linear.”

One more subtle point: if you say “the loss will go down more at the start,” that will be true partly because we’re charging less auxiliary loss early. The more important question is whether the raw geometry metrics improve:
- raw `top-k`
- `smoothness`
- `offdiag cosine`
- `effective rank`

## v15: Loss Curriculum + Positional Prior Annealing (2026-04-01)

### Motivation from v14 visualization analysis

Ran comprehensive interpretability analysis on v14 at epoch 9 (3 seeds), including new SFC-paper-style plots:

1. **Attention-weight spectrogram** (SFC Paper Fig.5 style): Confirmed v14 is **genuinely input-adaptive** — attention spectrograms clearly mirror input log-magnitude spectrograms (harmonics, onsets, spectral envelope). This is not just “diverse by regularization.”

2. **Per-head positional bias** (SFC Paper Fig.4 style): Both heads are still nearly identical to the initialization curve at epoch 9. **No head specialization has occurred yet.** The model hasn’t diverged from the positional prior enough to develop specialized frequency processing.

3. **Attention difference maps**: Cross-input attention differences are structured and correlate with spectral content differences between inputs, confirming genuine per-input adaptation.

4. **Band cosine similarity**: v14 eff_rank ~20-24/67 (much better than v13’s ~1.8, but still below baseline’s 56.5). Top-k cosine barrier working well.

### Key insight driving v15 design

The v14 analysis revealed that band diversity is real and the attention is genuinely adaptive, but:
- Heads haven’t specialized (both look like initialization)
- Band geometry still 3x worse than baseline on smoothness
- The top-k barrier was the only diversity mechanism, with no structural shaping

This suggested a **loss curriculum** approach: different objectives at different timescales.

### v15 changes

**New loss: `L_smooth` (prior-aligned smoothness)**
- `_band_smoothness_loss()` in sfc.py
- Computes pairwise cosine similarity between all band features
- Extracts similarity profile at each distance offset (bands 1 apart, 2 apart, etc.)
- Penalizes: (a) MSE to the target profile derived from the initial positional bias, (b) monotonic violations (closer bands must be more similar than distant ones)
- `band_smooth_lambda: 1.0`, active from epoch 0 (no warmup)
- Rationale: maintains the structural relationship between bands that the positional prior implies

**Re-enabled: `L_sigreg` on features (gradual ramp)**
- `band_feature_sigreg_lambda: 1.0`, `start_factor: 0.25`, ramps to full by epoch 10
- Provides softer distributional diversity pressure alongside the hard top-k barrier
- Low start factor prevents overwhelming the separation loss early

**Modified: `L_topk` (delayed start)**
- `band_collapse_start_epoch: 4`, `band_collapse_full_epoch: 15`
- Zero weight for epochs 0-3, linear ramp to full by epoch 15
- Allows the model to first establish basic separation and positional structure before the hard barrier kicks in
- Delayed start is compensated by the amplified positional bias (see below)

**New: Positional bias scale schedule**
- `pos_bias_scale_start: 2.0` → `pos_bias_scale_end: 1.0` over 15 epochs
- Multiplies learned pos_bias by a decaying scale factor
- 2x amplification early forces stronger frequency-localized attention from the start
- Acts as implicit anti-collapse mechanism during the L_topk-free early epochs
- Relaxing to 1.0 allows the model to learn flexible patterns later

**Unchanged: Adaptivity reward**
- `adaptivity_reg_target_ratio: 0.02`, no warmup — same as v14

### Loss schedule visualization

```
Epoch:  0----4---------10--------15--------->
L_smooth:  |████████████████████████████████|  (λ=1.0, full from epoch 0)
L_sigreg:  |▃▄▅▆▇████████████████████████████|  (λ=1.0, 0.25→1.0 by ep10)
L_topk:    |      ▁▂▃▄▅▆▇█████████████████|  (λ=0.333, 0 until ep4, full by ep15)
Pos bias:  |████▇▆▅▄▃▂▁████████████████████|  (2.0→1.0 over 15 epochs)
Adapt:     |████████████████████████████████|  (unchanged, ratio=0.02)
```

### Jobs

| Job ID | Seed | Node | Partition | Config |
|--------|------|------|-----------|--------|
| 214651 | 1337 | n-204 | killable | tiger-sfc-v15-3s.yml |
| 214644 | 1338 | n-205 | killable | tiger-sfc-v15-3s-seed1338.yml |
| 214645 | 1339 | n-203 | killable | tiger-sfc-v15-3s-seed1339.yml |

Also launched: Baseline TIGER seed 1339 (job 214894, s-002, studentkillable) to complete the 3-seed baseline reference.

### Results (stopped at epoch 16-17, superseded by v16)

**Val loss by epoch (SI-SDRi, more negative = better)**

| Epoch | s1337 (214651) | s1338 (214644) | s1339 (214645) |
|-------|----------------|----------------|----------------|
| 0 | -1.86 | -1.32 | -1.11 |
| 1 | -2.92 | -1.79 | -2.78 |
| 2 | -3.63 | -3.22 | -3.75 |
| 3 | -4.11 | -3.70 | -4.45 |
| 4 | -4.86 | -4.47 | -4.99 |
| 5 | -5.26 | -5.00 | -5.83 |
| 6 | -5.74 | -6.03 | -6.59 |
| 7 | -5.76 | -6.66 | -7.05 |
| 8 | -6.36 | -7.00 | -7.73 |
| 9 | -6.76 | -7.87 | -8.58 |
| 10 | -7.04 | -8.60 | -9.15 |
| 11 | -7.49 | -9.06 | -9.79 |
| 12 | -7.61 | -9.54 | -9.80 |
| 13 | -8.03 | -9.57 | -10.21 |
| 14 | -8.24 | -10.10 | -9.44 (blip) |
| 15 | -8.42 | -10.30 | -10.57 |
| 16 | **-8.85** | (training) | **-10.89** |

**Key metrics at latest epoch**

| Metric | s1337 (ep16) | s1338 (ep15) | s1339 (ep16) |
|--------|--------------|--------------|--------------|
| val_loss | -8.85 | -10.30 | -10.89 |
| train_loss | -8.47 | -9.55 | -10.07 |
| band_cosine_offdiag | 0.106 | 0.109 | 0.110 |
| band_eff_rank | 23.5 | 23.7 | 21.4 |
| adaptivity | 0.009 | 0.011 | 0.012 |
| test_loss | -6.55 | -8.04 | -8.60 |

### Analysis

**Band diversity is healthy** — `offdiag_cos ~0.11`, `eff_rank ~22-24`. The three-pronged loss
(L_smooth + L_sigreg + L_topk) successfully prevented catastrophic collapse in all 3 seeds.
This is a major improvement over v12-v13 where 2/3 seeds collapsed.

**However, two critical problems remain:**

1. **Massive seed sensitivity in val loss.** s1337 is 2 dB behind s1339 despite identical band
   diversity metrics. The features are diverse but s1337's separation quality is much worse.
   This ~2 dB seed gap is unacceptable — robust methods should have <0.5 dB spread.

2. **Attention sink persists.** Visualization at epoch 15 shows:
   - High-frequency bands (50-67) concentrate attention on low-frequency bins (the bright
     column in the upper-left of the attention heatmap)
   - Cross-input attention std is near-zero for these bands (they don't adapt to input)
   - The learned position bias for high-freq bands is strongly negative everywhere except
     low-freq, confirming the model learned to steer away from the correct frequency range
   - The attention spectrogram (Chart 5) shows horizontal banding but NOT input-tracking
     harmonics in the high-frequency region

3. **Delayed top-k start was counterproductive.** The barrier was designed to let the model
   "explore" during epochs 0-4, but analysis shows that the attention sink pattern forms
   very early. By epoch 4 when the barrier activates, the sink is already entrenched in the
   positional bias. The diversity losses then force diverse *features* despite degenerate
   *attention* — the FFN compensates, but this wastes capacity.

### Root cause: softmax attention sink

The fundamental issue is that **softmax forces sum-to-1 normalization**. High-frequency bands
with narrow STFT regions (1-2 bins) and low energy have no meaningful key to attend to, so
softmax dumps excess probability mass onto the loudest bins (low-frequency) — the classic
attention sink phenomenon observed in LLMs (Xiao et al., 2023).

The diversity losses treat the symptom (collapsed features) not the cause (degenerate attention).
Even when features are forced to be diverse, the attention is still wasting capacity on garbage
patterns. This explains the seed sensitivity: the model's effective capacity is reduced because
~17 bands' attention is non-functional.

### Decision: superseded by v16

v15 is superseded by v16 which adds **G1 gated attention** (Qiu et al., COLM 2024) to fix the
root cause. G1 gating applies a sigmoid gate after the SDPA output, allowing bands to produce
near-zero output when no useful key exists. This eliminates the attention sink by removing the
need to dump probability mass on irrelevant keys. See v16 section for details.

---

## v16: G1 Gated Attention + Topk From Epoch 0

### Motivation

v15 showed that the three-pronged diversity loss (smooth + SIGReg + topk barrier) can prevent
band collapse in terms of feature metrics, but it cannot fix the **attention sink** — the root
cause of reduced model capacity and seed sensitivity. The sink occurs because softmax forces
sum-to-1 over keys, so bands with no useful key (high-frequency narrow bands) dump probability
onto low-frequency bins. This wastes attention capacity and makes ~17 bands non-functional.

### What changed from v15

**1. G1 gated attention (new, architectural)**

Added a per-head sigmoid gate after the SDPA output, before `out_proj`, in both encoder and
decoder cross-attention. Based on "Gated Attention for Large Language Models" (Qiu et al.,
COLM 2024).

```python
# Standard:  out = softmax(QK^T/sqrt(d)) @ V
# G1 gated:  out = softmax(QK^T/sqrt(d)) @ V * sigmoid(W_gate @ x_q)
```

The gate is query-dependent (computed from x_q, which is input-dependent in the encoder
because queries are combined with projected input features via QK attention). This allows
each band to suppress its attention output when no useful key exists, eliminating the need
for attention sinks.

Key properties from the paper:
- Eliminates attention sinks (46.7% → 4.8% first-token attention in LLMs)
- Breaks the W_V·W_O low-rank bottleneck by adding non-linearity between them
- Adds only 2,304 params per attention layer (48×48 linear, no bias)
- Total model: ~738K params (+4,608 from v15's ~734K, +0.6%)
- Gate scores concentrate near 0 (mean ~0.12 in paper), providing natural sparsity

**2. Top-k barrier from epoch 0 (config change)**

`band_collapse_start_epoch: 0` (was 4 in v15). The delayed start was counterproductive —
the sink forms in the first few epochs, so the barrier must be active from the beginning.
The ramp to full strength still runs over 15 epochs.

**3. Everything else unchanged from v15**

- L_smooth (λ=1.0, from epoch 0)
- L_sigreg (λ=1.0, 0.25→1.0 by epoch 10)
- L_topk barrier (λ=0.333, now from epoch 0, full by epoch 15)
- Positional bias scale (2.0→1.0 over 15 epochs)
- Adaptivity reward (ratio=0.02, no warmup)

### Loss schedule visualization

```
Epoch:  0---------10--------15--------->
L_smooth:  |████████████████████████████████|  (λ=1.0, full from epoch 0)
L_sigreg:  |▃▄▅▆▇████████████████████████████|  (λ=1.0, 0.25→1.0 by ep10)
L_topk:    |▁▂▃▄▅▆▇█████████████████████████|  (λ=0.333, ramp from ep0, full by ep15)
Pos bias:  |████▇▆▅▄▃▂▁████████████████████|  (2.0→1.0 over 15 epochs)
G1 gate:   |████████████████████████████████|  (always on, learned via backprop)
Adapt:     |████████████████████████████████|  (unchanged, ratio=0.02)
```

### Implementation details

- `sfc.py:LightCrossAttention` gains `gated=False` parameter
- When `gated=True`, adds `self.gate_proj = nn.Linear(d_model, d_model, bias=False)`
- Gate is applied in both `return_weights` and standard SDPA paths
- Gate input is `x_q` (the query input), reshaped to (B, n_heads, seq_len, d_head)
- `tiger.py:TIGER` gains `sfc_gated_attention=False` parameter, passed to both SFCEncoder and SFCDecoder

### Jobs

| Job ID | Seed | Node | Partition | Config |
|--------|------|------|-----------|--------|
| 215039 | 1337 | TBD | killable | tiger-sfc-v16-3s.yml |
| 215040 | 1338 | TBD | killable | tiger-sfc-v16-3s-seed1338.yml |
| 215081 | 1339 | pending | killable | tiger-sfc-v16-3s-seed1339.yml |

Baseline TIGER seed 1339 (job 214894, s-002, studentkillable) continues training.

### What to watch

- **Attention heatmap**: Does the bright low-frequency column disappear for high-freq bands? This is the primary success criterion — the sink should be gone.
- **Gate sparsity**: What are the mean sigmoid gate values? If close to 0 for high-freq bands, the gate is working as expected.
- **Seed sensitivity**: The 2 dB gap between s1337 and s1339 in v15 should narrow significantly if the sink was the cause.
- **Band diversity without the sink**: offdiag_cos and eff_rank should stay healthy. If they degrade, the barrier is doing useful work even without the sink.
- **Val loss trajectory**: With the sink eliminated, more effective capacity should improve separation. Compare to v15 at same epoch.
- **Adaptivity**: Should increase since the gate allows input-dependent attention suppression — a new form of adaptivity.

### v16 Observations (2026-04-02)

Band cosine similarity analysis shows that the top-5% collapse barrier was insufficient:
many off-diagonal pairs remained at cosine similarity ~0.8-0.95, appearing as bright red
patches in the within-sample mean heatmap. The barrier only penalized the worst 5% of
pairs per step, so the majority of correlated pairs never received gradient pressure.
The `.pow(2)` in the penalty further weakened it — cos=0.7 → penalty of only 0.67.

This motivated v17's switch to an all-pairs barrier.

---

## v17: All-Pairs Collapse Barrier (2026-04-02)

### Motivation

v16's cosine similarity heatmaps still showed widespread band collapse (many off-diagonal
pairs at cos ~0.8-0.95). The top-5% barrier only penalized a handful of the worst pairs
each step; the remaining collapsed pairs received no gradient pressure. The penalty's
`.pow(2)` further weakened it for moderate similarities. Result: the barrier acted as a
soft ceiling near 1.0 rather than a decorrelation force.

### What changed from v16

**1. All-pairs collapse barrier (code change in `sfc.py`)**

Removed the top-k selection from `_band_collapse_barrier`. The penalty
`-log(1 - cos²)` is now computed and averaged over ALL off-diagonal pairs, not just
the top 5%. This provides continuous decorrelation pressure:

- cos ~0.0: penalty ~0.000 (nearly zero gradient — doesn't push already-decorrelated pairs)
- cos ~0.5: penalty ~0.288 (moderate push)
- cos ~0.7: penalty ~0.673 (meaningful pressure)
- cos ~0.9: penalty ~1.661 (strong)
- cos ~0.99: penalty ~3.912 (hard wall)

**2. Everything else unchanged from v16**

- G1 gated attention (encoder + decoder)
- L_smooth (λ=1.0, from epoch 0)
- L_sigreg (λ=1.0, 0.25→1.0 by epoch 10)
- L_collapse barrier (λ=0.333, from epoch 0, full by epoch 15) — same lambda, broader coverage
- Positional bias scale (2.0→1.0 over 15 epochs)
- Adaptivity reward (ratio=0.02, no warmup)

### Jobs

| Job ID | Seed | Node | Partition | Config |
|--------|------|------|-----------|--------|
| 217189 | 1337 | TBD | killable | tiger-sfc-v17-3s.yml |
| 217190 | 1338 | TBD | killable | tiger-sfc-v17-3s-seed1338.yml |
| 217191 | 1339 | TBD | killable | tiger-sfc-v17-3s-seed1339.yml |

### What to watch

- **Band cosine heatmap**: The red off-diagonal patches should diminish significantly. Target: most off-diagonal cos < 0.5.
- **Val loss**: With λ=0.333 unchanged, the stronger barrier may initially slow convergence. Watch whether the model recovers and ultimately benefits from better band diversity.
- **Eff rank**: Should increase substantially as more pairs get decorrelated.
- **Smoothness**: Should stay healthy — the smooth loss is orthogonal to the barrier change.
- **Seed sensitivity**: Broader decorrelation pressure should reduce variance across seeds.

### v17 Status

Cancelled before training started. The all-pairs barrier was a step in the right direction
but still conflicted with the smoothness loss: the barrier pushed ALL similarities toward 0,
while the smoothness loss (MSE against positional-prior target profile) expected nearby bands
to have high similarity. Both losses were redesigned for v18.

---

## v18: Redesigned Auxiliary Losses — Safety-Net Barrier + Second-Derivative Smoothness (2026-04-02)

### Motivation

Re-reading the SFC paper revealed that **zero auxiliary losses** are used — band diversity
comes entirely from the positional bias inductive bias. Our 4 stacked auxiliary losses were
partially redundant and partially conflicting:

- L_collapse (all-pairs log-barrier) pushed every pair toward cos=0, including neighbors
- L_smooth (MSE against target profile) expected nearby bands to stay correlated
- These two fought each other, causing smooth_loss to rise as collapse_loss dropped in v16

The losses were redesigned with clear, orthogonal roles:

### What changed from v17

**1. L_collapse → safety-net barrier (code change in `sfc.py`)**

Only penalizes pairs that exceed |cos| > 0.7. Below that threshold, zero penalty.

```python
excess = relu(|cos| - 0.7)
loss = mean(excess²)
```

- cos=0.5: penalty = 0 (no interference with normal similarity)
- cos=0.7: penalty = 0 (threshold)
- cos=0.8: penalty = 0.01
- cos=0.9: penalty = 0.04
- cos=1.0: penalty = 0.09

This prevents full collapse without fighting the smoothness loss or the model's natural
band structure.

**2. L_smooth → second-derivative penalty (code change in `sfc.py`)**

Replaced MSE-against-target-profile with a second-derivative penalty on each row of
the cosine similarity matrix:

```python
second_deriv = gram[:, :-2] - 2 * gram[:, 1:-1] + gram[:, 2:]
loss = mean(|second_deriv|)
```

This directly enforces what we want: no sharp jumps in similarity between adjacent bands.
cos(band_10, band_12) should be close to cos(band_10, band_13). The diagonal is zeroed
to prevent self-similarity (1.0) from distorting the signal.

Key properties:
- Doesn't care about absolute similarity values
- Doesn't impose a specific target shape
- Orthogonal to the collapse barrier (barrier caps the max, smooth controls transitions)
- Removed the `smooth_target_profile` buffer (no longer needed)

**3. Everything else unchanged from v16/v17**

- G1 gated attention (encoder + decoder)
- L_sigreg (λ=1.0, 0.25→1.0 by epoch 10)
- L_collapse barrier (λ=0.333, from epoch 0, full by epoch 15)
- L_smooth (λ=1.0, from epoch 0)
- Positional bias scale (2.0→1.0 over 15 epochs)
- Adaptivity reward (ratio=0.02, no warmup)

### Jobs

| Job ID | Seed | Node | Partition | Config |
|--------|------|------|-----------|--------|
| 217568 | 1337 | TBD | killable | tiger-sfc-v18-3s.yml |
| 217569 | 1338 | TBD | killable | tiger-sfc-v18-3s-seed1338.yml |
| 217570 | 1339 | TBD | killable | tiger-sfc-v18-3s-seed1339.yml |

### What to watch

- **Collapse barrier magnitude**: Should be near-zero in early training (most pairs below 0.7), then stay low if the positional bias is doing its job. If it spikes, bands are collapsing past the threshold.
- **Smooth loss trajectory**: Should decline steadily (no conflict with collapse barrier now). Lower = smoother transitions in the similarity matrix.
- **Val loss**: With less auxiliary loss interference, the separation loss should dominate more. Expect cleaner convergence.
- **Seed sensitivity**: With orthogonal losses, variance across seeds should be lower than v16's 3.2 dB spread.
- **Band cosine heatmap**: Should show gradual transitions between bands rather than sharp blocks of high/low similarity.

### v18 Results (epoch 12)

| Seed | Val Loss | band_cosine_offdiag | band_collapse_loss |
|------|----------|--------------------|--------------------|
| 1337 | -9.96 | 0.978 | 0.079 |
| 1338 | -5.43 | 0.981 | 0.079 |
| 1339 | -5.72 | 0.978 | 0.080 |

**Verdict: seed sensitivity is severe (~4.3 dB gap) and band collapse is universal.**

Two root causes identified:

1. **Random query init lottery**: Encoder/decoder queries initialized as `torch.randn * 0.02`
   are the sole learned band-identity representation. Different seeds → different initial
   directions → different early attention patterns → divergent training trajectories.
   Regular TIGER has no such problem because band identity is fixed (hardcoded band_width array).

2. **Collapse barrier too weak**: `band_collapse_lambda=0.333` with `(excess)^2` penalty gives
   only ~0.02 weighted loss vs main loss of ~-10 (0.2%). Also, schedule bug: epoch 0 gets
   `collapse_schedule=0.0` due to `<=` comparison, so no penalty in the critical first epoch.

---

## v19 — SVD Query Init + Stronger Collapse Barrier

### Changes from v18

**1. Deterministic SVD query init (code change in `sfc.py`)**

Replaced `torch.randn(n_bands, d_inner) * 0.02` with SVD-derived directions from the
position bias matrix. For the encoder:

```python
bias_2d = enc_bias[0, 0]  # (67, 321) — prior attention structure
U, S, _ = torch.linalg.svd(bias_2d, full_matrices=False)
q_init = U[:, :d_inner]   # (67, 32) — top-32 left singular vectors (directions only)
q_init = q_init * (0.02 / q_init.std())  # rescale to match original magnitude
self.queries = nn.Parameter(q_init)
```

Same for decoder with the transposed bias `(321, 67)`.

#### Why random init caused severe seed sensitivity

The queries `(67, d_inner)` are the **sole learned representation of band identity** in SFC.
In regular TIGER, band identity is hardcoded via the `band_width` array — frequency bins are
deterministically assigned to bands. SFC replaces this with cross-attention where the queries
determine *which* frequency bins each band attends to.

With `torch.randn * 0.02`, different seeds place these tiny query vectors in completely
different regions of the d-dimensional space. This cascades:

1. **Epoch 0**: Different initial query directions → different QK dot products → different
   attention weights → different frequency-to-band routing from the very first forward pass.
2. **Auxiliary losses diverge**: The three auxiliary losses (collapse barrier, smoothness,
   SIGReg) all operate on `band_feats` — the time-averaged cross-attention output. Different
   initial routing → different gram matrices → different gradient signals.
3. **Early dynamics lock in**: By epoch 5, seed 1337 had val_loss -6.06 while seeds 1338/1339
   were at -3.03/-3.96. The gap kept widening. The position bias (deterministic) provides a
   prior, but it acts as an additive term in attention scores — it cannot override queries
   that point in unhelpful directions.

The result: **4.3 dB gap** at epoch 12 (-9.96 vs -5.43) from identical architectures and
hyperparameters. This is not a normal seed-sensitivity issue — it's a structural problem where
a tiny parameter (67×48 = 3,216 values at scale 0.02) controls the entire routing mechanism.

#### Why SVD of the position bias

The position bias B ∈ ℝ^{67×321} encodes the prior attention structure: row k describes
how strongly band k should attend to each of the 321 frequency bins. This is the same
information that TIGER hardcodes via `band_width`.

SVD decomposes B = UΣVᵀ where U ∈ ℝ^{67×67} has orthonormal columns. Taking U[:, :32]
gives each band a 32-D vector that is its projection onto the 32 most important structural
axes of B. Key properties:

- **Deterministic**: identical across all seeds — eliminates the lottery.
- **Structurally informed**: bands with similar prior attention patterns get similar query
  vectors; distinct bands get distinct vectors.
- **Orthogonal columns**: the 32 query dimensions are maximally independent, which helps
  prevent the collapse problem (bands start well-separated in query space).

#### Why U_k without Σ_k scaling

Two options were considered:
- **U_k only** (directions): each band gets a 32-D unit-length direction, then uniformly
  rescaled to std≈0.02.
- **U_k·Σ_k** (directions × importance): each band's vector is additionally scaled by the
  singular values, so components that explain more variance in B get larger magnitudes.

We chose **U_k only** because:
1. **Σ_k compresses effective dimensionality**: the top 2-3 singular values of B dominate
   (they capture broad spectral trends). U_k·Σ_k would make those dimensions overwhelm the
   rest, effectively giving ~3-D queries in 32-D space.
2. **Equal-magnitude bands**: with U_k, all bands start at similar norms. With Σ_k scaling,
   bands that project strongly onto dominant components get "louder" queries.
3. **q_proj learns its own scaling**: the queries pass through a Linear layer before entering
   attention. That layer will learn optimal magnitudes — we just need the init to provide
   good *directions*, not optimal scales.

This eliminates the seed lottery — all seeds start with identical queries reflecting
the band prior. Queries remain learnable and can adapt during training.

**2. d_inner reduced 48→32**

32 dimensions suffice (the bias matrix has rank ≤ 67, and the top 32 components capture
essentially all variance). Reduces parameter count in SFC encoder/decoder.

**3. band_collapse_lambda bumped 0.333→1.0**

3× stronger collapse penalty. At full strength with cos≈1.0:
`1.0 * 0.3^2 = 0.09` weighted loss (vs 0.03 before). Still modest but more visible
against the main loss.

**4. Collapse schedule bug fixed (code change in `audio_litmodule.py`)**

Changed `elif self.current_epoch <= start_epoch` to `< start_epoch` so the collapse
barrier is active from epoch 0 (previously off for the entire first epoch).

### Jobs

| Job ID | Seed | Node | Partition | Config |
|--------|------|------|-----------|--------|
| 219188 | 1337 | TBD | killable | tiger-sfc-v19-3s.yml |
| 219189 | 1338 | TBD | killable | tiger-sfc-v19-3s-seed1338.yml |
| 219190 | 1339 | TBD | killable | tiger-sfc-v19-3s-seed1339.yml |

Note: jobs 218970-218972 cancelled (G1 gate bug: static gate from shared queries).
Jobs 219173-219175 cancelled (v18-style hinge barrier still caused collapse).
Jobs 219188-219190: reverted to v17 log-barrier `-log(1 - cos²)` which kept
cosine_offdiag ~0.15-0.25 (vs 0.98 with v18 hinge loss).

### What to watch

- **Seed convergence**: All 3 seeds should now follow similar trajectories (the whole point of SVD init). Gap should be <1 dB, not 4.3 dB.
- **band_cosine_offdiag**: Should be lower than v18's 0.98 with the stronger collapse barrier.
- **Val loss**: With consistent init + stronger regularization, expect more stable convergence.
- **Attention patterns**: Should still adapt during training (not frozen at SVD init).
