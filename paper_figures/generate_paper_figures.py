#!/usr/bin/env python3
"""Generate publication-quality figures for the AdapTIGER paper.

Reuses utilities from graphs/plot_sfc_interpretability.py.
Outputs PDF figures to paper_figures/ and paper_figures/clean_vs_reg/.

Usage:
    python paper_figures/generate_paper_figures.py
"""

import os
import sys

# Ensure project root is on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "graphs"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# Import reusable utilities from the interpretability plotting script
from plot_sfc_interpretability import (
    load_model,
    get_test_audio,
    audio_to_spec_RI,
    compute_attention_weights,
    compute_per_sample_weights,
    compute_band_features,
    compute_baseline_band_features,
    build_baseline_band_assignment,
    effective_widths_from_attn,
    entropy_per_band,
    resolve_checkpoint_dir,
    CKPT_DIR,
    BASELINE_3S_CKPT_DIR,
    TEST_DIR,
    SFC_SEEDS,
    CLEAN_INFO,
)

OUTPUT_DIR = os.path.join(ROOT, "paper_figures")
COMPARE_DIR = os.path.join(OUTPUT_DIR, "clean_vs_reg")
os.makedirs(COMPARE_DIR, exist_ok=True)

# Publication-quality matplotlib defaults
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

HEAT_CMAP = LinearSegmentedColormap.from_list(
    "white_heat",
    ["#ffffff", "#ffe08a", "#ff9f43", "#ef4444", "#7f1d1d"],
    N=256,
)


# --- Helpers ---

def resolve_best_checkpoint(ckpt_dir):
    """Return ckpt_name if checkpoint exists, else None."""
    for name in ["best_model.pth", "last.ckpt"]:
        if os.path.isfile(os.path.join(ckpt_dir, name)):
            return name
    return None


def resolve_sfc_checkpoint():
    """Find the best available AdapTIGER-reg checkpoint."""
    for seed_info in SFC_SEEDS:
        ckpt_dir = os.path.join(CKPT_DIR, seed_info["ckpt_dir"])
        config_path = os.path.join(ROOT, "configs", seed_info["config"])
        ckpt_name = resolve_best_checkpoint(ckpt_dir)
        if ckpt_name:
            print(f"Using AdapTIGER-reg: {seed_info['label']} ({ckpt_name})")
            return config_path, ckpt_dir, ckpt_name
    return None, None, None


def resolve_clean_checkpoint():
    """Find the best available AdapTIGER-clean checkpoint."""
    ckpt_dir = resolve_checkpoint_dir(CLEAN_INFO)
    config_path = os.path.join(ROOT, "configs", CLEAN_INFO["config"])
    ckpt_name = resolve_best_checkpoint(ckpt_dir)
    if ckpt_name:
        print(f"Using AdapTIGER-clean: {CLEAN_INFO['label']} ({ckpt_name})")
        return config_path, ckpt_dir, ckpt_name
    return None, None, None


def row_max_normalize(matrix):
    denom = np.maximum(matrix.max(axis=1, keepdims=True), 1e-8)
    return matrix / denom


def cosine_matrix(feat):
    z = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
    return z @ z.T


# ===========================================================================
# Single-model figures (paper_figures/) — use first available AdapTIGER
# ===========================================================================

def figure1_fixed_vs_adaptive(model, band_widths):
    """1x2: Baseline hard assignment vs AdapTIGER learned attention."""
    n_freq = model.enc_dim
    baseline = build_baseline_band_assignment(band_widths, n_freq)
    wav, sr = get_test_audio(TEST_DIR, idx=0)
    attn, _ = compute_attention_weights(model, wav)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, mat, title in [
        (axes[0], row_max_normalize(baseline), "Baseline TIGER\n(fixed band routing)"),
        (axes[1], row_max_normalize(attn), "AdapTIGER\n(learned attention)"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap=HEAT_CMAP, interpolation="nearest",
                       origin="lower", vmin=0, vmax=1.0)
        cum = 0
        for w in band_widths:
            cum += int(w)
            ax.axvline(cum - 0.5, color="cyan", linewidth=0.3, alpha=0.3)
        ax.set_xlabel("Frequency bin")
        ax.set_title(title, fontweight="bold")
    axes[0].set_ylabel("Band index ($k$)")
    fig.colorbar(im, ax=axes, shrink=0.85, label="Row-normalized weight")
    fig.suptitle("Frequency-to-Band Routing: Fixed vs Learned",
                 fontsize=14, fontweight="bold", y=1.02)
    out = os.path.join(OUTPUT_DIR, "fig1_fixed_vs_adaptive.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


def figure2_cosine_similarity(baseline_feats, sfc_feats):
    """1x2: Baseline vs AdapTIGER band feature cosine similarity."""
    baseline_cos = np.mean([cosine_matrix(f) for f in baseline_feats], axis=0)
    sfc_cos = np.mean([cosine_matrix(f) for f in sfc_feats], axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, mat, title in [
        (axes[0], baseline_cos, "Baseline TIGER"),
        (axes[1], sfc_cos, "AdapTIGER"),
    ]:
        im = ax.imshow(mat, aspect="equal", cmap="RdBu_r",
                       vmin=-0.2, vmax=1.0, origin="lower", interpolation="nearest")
        ax.set_xlabel("Band index")
        ax.set_title(title, fontweight="bold")
    axes[0].set_ylabel("Band index")
    fig.colorbar(im, ax=axes, shrink=0.85, label="Cosine similarity")
    fig.suptitle("Band Feature Cosine Similarity",
                 fontsize=14, fontweight="bold", y=1.02)
    out = os.path.join(OUTPUT_DIR, "fig2_cosine_similarity.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


def figure3_entropy(model, band_widths):
    """Bar chart: attention entropy per band — hard split vs AdapTIGER."""
    n_bands = len(band_widths)
    hard_widths = np.array([int(w) for w in band_widths])
    hard_entropy = np.array([np.log2(w) if w > 1 else 0.0 for w in hard_widths])
    sample_weights = compute_per_sample_weights(model, TEST_DIR, n_samples=20)
    sfc_entropy = entropy_per_band(sample_weights)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    x = np.arange(n_bands)
    w = 0.35
    ax.bar(x - w/2, hard_entropy, w, color="#9CA3AF", alpha=0.8,
           label="Baseline TIGER (uniform within band)")
    ax.bar(x + w/2, sfc_entropy, w, color="#10B981", alpha=0.8,
           label="AdapTIGER (learned attention)")
    ax.set_xlabel("Band index ($k$)")
    ax.set_ylabel("Attention entropy (bits)")
    ax.set_title("Attention Entropy per Band", fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_xlim(-0.5, n_bands - 0.5)
    out = os.path.join(OUTPUT_DIR, "fig3_entropy.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


def figure4_adaptivity(model, band_widths):
    """Heatmap of cross-input attention std across test samples."""
    sample_weights = compute_per_sample_weights(model, TEST_DIR, n_samples=50)
    std_map = sample_weights.std(axis=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(std_map, aspect="auto", cmap="magma",
                   interpolation="nearest", origin="lower")
    cum = 0
    for w in band_widths:
        cum += int(w)
        ax.axvline(cum - 0.5, color="cyan", linewidth=0.3, alpha=0.3)
    ax.set_xlabel("Frequency bin")
    ax.set_ylabel("Band index ($k$)")
    ax.set_title("Cross-Input Attention Variability\n"
                 "(brighter = more input-adaptive)", fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Std dev across inputs")
    out = os.path.join(OUTPUT_DIR, "fig4_adaptivity.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


# ===========================================================================
# Three-way comparison figures (paper_figures/clean_vs_reg/)
# Baseline vs AdapTIGER-clean vs AdapTIGER-reg
# ===========================================================================

def compare_fixed_vs_adaptive(baseline_assign, clean_model, reg_model, band_widths):
    """1x3: Baseline vs clean vs reg routing."""
    wav, sr = get_test_audio(TEST_DIR, idx=0)
    clean_attn, _ = compute_attention_weights(clean_model, wav)
    reg_attn, _ = compute_attention_weights(reg_model, wav)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    panels = [
        (axes[0], row_max_normalize(baseline_assign), "Baseline TIGER\n(fixed routing)"),
        (axes[1], row_max_normalize(clean_attn), "AdapTIGER-clean\n(no regularization)"),
        (axes[2], row_max_normalize(reg_attn), "AdapTIGER-reg\n(with regularization)"),
    ]
    for ax, mat, title in panels:
        im = ax.imshow(mat, aspect="auto", cmap=HEAT_CMAP, interpolation="nearest",
                       origin="lower", vmin=0, vmax=1.0)
        cum = 0
        for w in band_widths:
            cum += int(w)
            ax.axvline(cum - 0.5, color="cyan", linewidth=0.3, alpha=0.3)
        ax.set_xlabel("Frequency bin")
        ax.set_title(title, fontweight="bold")
    axes[0].set_ylabel("Band index ($k$)")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.85, label="Row-normalized weight")
    fig.suptitle("Frequency-to-Band Routing: Baseline vs Clean vs Regularized",
                 fontsize=14, fontweight="bold", y=1.02)
    out = os.path.join(COMPARE_DIR, "routing_comparison.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


def compare_cosine_similarity(baseline_feats, clean_feats, reg_feats):
    """1x3: Cosine similarity matrices."""
    baseline_cos = np.mean([cosine_matrix(f) for f in baseline_feats], axis=0)
    clean_cos = np.mean([cosine_matrix(f) for f in clean_feats], axis=0)
    reg_cos = np.mean([cosine_matrix(f) for f in reg_feats], axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [
        (axes[0], baseline_cos, "Baseline TIGER"),
        (axes[1], clean_cos, "AdapTIGER-clean"),
        (axes[2], reg_cos, "AdapTIGER-reg"),
    ]
    for ax, mat, title in panels:
        im = ax.imshow(mat, aspect="equal", cmap="RdBu_r",
                       vmin=-0.2, vmax=1.0, origin="lower", interpolation="nearest")
        ax.set_xlabel("Band index")
        ax.set_title(title, fontweight="bold")
    axes[0].set_ylabel("Band index")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.85, label="Cosine similarity")
    fig.suptitle("Band Feature Cosine Similarity",
                 fontsize=14, fontweight="bold", y=1.02)
    out = os.path.join(COMPARE_DIR, "cosine_similarity.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


def compare_entropy(clean_model, reg_model, band_widths):
    """Grouped bar chart: baseline vs clean vs reg entropy."""
    n_bands = len(band_widths)
    hard_widths = np.array([int(w) for w in band_widths])
    hard_entropy = np.array([np.log2(w) if w > 1 else 0.0 for w in hard_widths])

    clean_sw = compute_per_sample_weights(clean_model, TEST_DIR, n_samples=20)
    clean_ent = entropy_per_band(clean_sw)
    reg_sw = compute_per_sample_weights(reg_model, TEST_DIR, n_samples=20)
    reg_ent = entropy_per_band(reg_sw)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    x = np.arange(n_bands)
    w = 0.25
    ax.bar(x - w, hard_entropy, w, color="#9CA3AF", alpha=0.8, label="Baseline TIGER")
    ax.bar(x, clean_ent, w, color="#7C3AED", alpha=0.8, label="AdapTIGER-clean")
    ax.bar(x + w, reg_ent, w, color="#10B981", alpha=0.8, label="AdapTIGER-reg")
    ax.set_xlabel("Band index ($k$)")
    ax.set_ylabel("Attention entropy (bits)")
    ax.set_title("Attention Entropy per Band", fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_xlim(-0.5, n_bands - 0.5)
    out = os.path.join(COMPARE_DIR, "entropy_comparison.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


def compare_adaptivity(clean_model, reg_model, band_widths):
    """1x2: Adaptivity heatmaps for clean vs reg."""
    clean_sw = compute_per_sample_weights(clean_model, TEST_DIR, n_samples=50)
    reg_sw = compute_per_sample_weights(reg_model, TEST_DIR, n_samples=50)
    clean_std = clean_sw.std(axis=0)
    reg_std = reg_sw.std(axis=0)
    vmax = max(clean_std.max(), reg_std.max())

    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for ax, std_map, title in [
        (axes[0], clean_std, "AdapTIGER-clean"),
        (axes[1], reg_std, "AdapTIGER-reg"),
    ]:
        im = ax.imshow(std_map, aspect="auto", cmap="magma",
                       interpolation="nearest", origin="lower", vmin=0, vmax=vmax)
        cum = 0
        for w in band_widths:
            cum += int(w)
            ax.axvline(cum - 0.5, color="cyan", linewidth=0.3, alpha=0.3)
        ax.set_xlabel("Frequency bin")
        ax.set_title(title, fontweight="bold")
    axes[0].set_ylabel("Band index ($k$)")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.85, label="Std dev across inputs")
    fig.suptitle("Cross-Input Attention Variability (brighter = more adaptive)",
                 fontsize=14, fontweight="bold", y=1.02)
    out = os.path.join(COMPARE_DIR, "adaptivity_comparison.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


def compare_sample_spread(clean_model, reg_model, band_widths):
    """Sample spread for the most-adaptive band: clean vs reg side by side."""
    n_freq = clean_model.enc_dim
    n_bands = len(band_widths)

    # Compute per-sample weights for both models
    clean_sw = compute_per_sample_weights(clean_model, TEST_DIR, n_samples=50)
    reg_sw = compute_per_sample_weights(reg_model, TEST_DIR, n_samples=50)

    # Pick most-adaptive band from reg model (exclude last residual band)
    reg_adapt = np.sqrt(((reg_sw - reg_sw.mean(0, keepdims=True))**2).mean(axis=2)).mean(axis=0)
    focus_band = int(np.argmax(reg_adapt[:-1]))
    hard_start = sum(int(w) for w in band_widths[:focus_band])
    hard_end = hard_start + int(band_widths[focus_band])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axvspan(hard_start, hard_end, color="gray", alpha=0.1, label="Original hard band")
    for sw, label, color in [
        (clean_sw, "AdapTIGER-clean", "#7C3AED"),
        (reg_sw, "AdapTIGER-reg", "#10B981"),
    ]:
        band_sw = sw[:, focus_band, :]  # (n_samples, F)
        mu = band_sw.mean(axis=0)
        lo = band_sw.min(axis=0)
        hi = band_sw.max(axis=0)
        ax.plot(range(n_freq), mu, color=color, linewidth=1.5, alpha=0.9, label=f"{label} mean")
        ax.fill_between(range(n_freq), lo, hi, color=color, alpha=0.12)
    ax.set_xlabel("Frequency bin")
    ax.set_ylabel("Attention weight")
    ax.set_title(f"Band {focus_band} (most adaptive): Attention Spread Across 50 Inputs\n"
                 "(shading = min--max range)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(max(0, hard_start - 30), min(n_freq, hard_end + 30))
    ax.grid(True, alpha=0.3)
    out = os.path.join(COMPARE_DIR, "sample_spread.pdf")
    plt.savefig(out); plt.close(fig)
    print(f"Saved: {out}")


# --- Main ---

def main():
    # --- Resolve checkpoints ---
    reg_config, reg_ckpt_dir, reg_ckpt_name = resolve_sfc_checkpoint()
    clean_config, clean_ckpt_dir, clean_ckpt_name = resolve_clean_checkpoint()

    # --- Baseline features ---
    print("Computing baseline band features...")
    try:
        baseline_feats = compute_baseline_band_features(TEST_DIR, n_samples=20)
        print(f"  Baseline features shape: {baseline_feats.shape}")
    except Exception as e:
        print(f"  WARNING: Could not load baseline: {e}")
        baseline_feats = None

    # --- Single-model figures (paper_figures/) using reg model ---
    if reg_config is not None:
        print(f"\nLoading AdapTIGER-reg from {reg_ckpt_dir}...")
        reg_model, _, _ = load_model(reg_config, reg_ckpt_dir, reg_ckpt_name)
        band_widths = reg_model.band_width

        print("Generating Figure 1: Fixed vs Adaptive Routing...")
        figure1_fixed_vs_adaptive(reg_model, band_widths)
        if baseline_feats is not None:
            print("Computing AdapTIGER-reg band features...")
            reg_feats = compute_band_features(reg_model, TEST_DIR, n_samples=20)
            print("Generating Figure 2: Band Cosine Similarity...")
            figure2_cosine_similarity(baseline_feats, reg_feats)
        print("Generating Figure 3: Attention Entropy...")
        figure3_entropy(reg_model, band_widths)
        print("Generating Figure 4: Input Adaptivity...")
        figure4_adaptivity(reg_model, band_widths)
    else:
        reg_model = None
        reg_feats = None
        band_widths = None

    # --- Three-way comparison (paper_figures/clean_vs_reg/) ---
    if clean_config is not None:
        print(f"\nLoading AdapTIGER-clean from {clean_ckpt_dir}...")
        clean_model, _, _ = load_model(clean_config, clean_ckpt_dir, clean_ckpt_name)
        if band_widths is None:
            band_widths = clean_model.band_width

        if reg_model is not None and baseline_feats is not None:
            print("\n--- Generating clean_vs_reg comparison figures ---")
            baseline_assign = build_baseline_band_assignment(
                band_widths, clean_model.enc_dim)

            print("Routing comparison...")
            compare_fixed_vs_adaptive(baseline_assign, clean_model, reg_model, band_widths)

            print("Computing AdapTIGER-clean band features...")
            clean_feats = compute_band_features(clean_model, TEST_DIR, n_samples=20)
            if reg_feats is None:
                reg_feats = compute_band_features(reg_model, TEST_DIR, n_samples=20)
            print("Cosine similarity comparison...")
            compare_cosine_similarity(baseline_feats, clean_feats, reg_feats)

            print("Entropy comparison...")
            compare_entropy(clean_model, reg_model, band_widths)

            print("Adaptivity comparison...")
            compare_adaptivity(clean_model, reg_model, band_widths)

            print("Sample spread comparison...")
            compare_sample_spread(clean_model, reg_model, band_widths)
        else:
            missing = []
            if reg_model is None:
                missing.append("AdapTIGER-reg")
            if baseline_feats is None:
                missing.append("baseline")
            print(f"\nSkipping clean_vs_reg comparisons (missing: {', '.join(missing)})")
    else:
        print("\nNo AdapTIGER-clean checkpoint found. Skipping clean_vs_reg comparisons.")

    print("\nDone!")


if __name__ == "__main__":
    main()
