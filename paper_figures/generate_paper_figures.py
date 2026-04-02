#!/usr/bin/env python3
"""Generate publication-quality figures for the AdapTIGER paper.

Reuses utilities from graphs/plot_sfc_interpretability.py.
Outputs PDF figures to paper_figures/.

Usage:
    python paper_figures/generate_paper_figures.py [--sfc-seed SEED_INFO]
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
    CKPT_DIR,
    BASELINE_3S_CKPT_DIR,
    TEST_DIR,
    SFC_SEEDS,
)

OUTPUT_DIR = os.path.join(ROOT, "paper_figures")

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

# --- Helpers ---

def resolve_sfc_checkpoint():
    """Find the best available AdapTIGER checkpoint (v19 preferred, v18-s1337 fallback)."""
    for seed_info in SFC_SEEDS:
        ckpt_dir = os.path.join(CKPT_DIR, seed_info["ckpt_dir"])
        config_path = os.path.join(ROOT, "configs", seed_info["config"])
        for ckpt_name in ["best_model.pth", "last.ckpt"]:
            if os.path.isfile(os.path.join(ckpt_dir, ckpt_name)):
                print(f"Using AdapTIGER checkpoint: {seed_info['label']} ({ckpt_name})")
                return config_path, ckpt_dir, ckpt_name
    # Fallback: try v18 seed 1337
    v18_dir = os.path.join(CKPT_DIR, "TIGER-SFC-v18-3s-217568")
    v18_config = os.path.join(ROOT, "configs", "tiger-sfc-v18-3s.yml")
    for ckpt_name in ["best_model.pth", "last.ckpt"]:
        if os.path.isfile(os.path.join(v18_dir, ckpt_name)):
            print(f"Using v18-s1337 fallback ({ckpt_name})")
            return v18_config, v18_dir, ckpt_name
    return None, None, None


def row_max_normalize(matrix):
    denom = np.maximum(matrix.max(axis=1, keepdims=True), 1e-8)
    return matrix / denom


# --- Figure 1: Fixed vs Adaptive Routing ---

def figure1_fixed_vs_adaptive(model, band_widths):
    """1x2: Baseline hard assignment vs AdapTIGER learned attention."""
    n_freq = model.enc_dim
    baseline = build_baseline_band_assignment(band_widths, n_freq)

    wav, sr = get_test_audio(TEST_DIR, idx=0)
    attn, _ = compute_attention_weights(model, wav)

    baseline_norm = row_max_normalize(baseline)
    attn_norm = row_max_normalize(attn)

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "white_heat",
        ["#ffffff", "#ffe08a", "#ff9f43", "#ef4444", "#7f1d1d"],
        N=256,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    for ax, mat, title in [
        (axes[0], baseline_norm, "Baseline TIGER\n(fixed band routing)"),
        (axes[1], attn_norm, "AdapTIGER\n(learned attention)"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap=cmap, interpolation="nearest",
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
    plt.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# --- Figure 2: Band Cosine Similarity ---

def figure2_cosine_similarity(model, baseline_feats, sfc_feats):
    """1x2: Baseline vs AdapTIGER band feature cosine similarity."""
    def cosine_matrix(feat):
        z = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
        return z @ z.T

    # Average across samples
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
    plt.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# --- Figure 3: Attention Entropy ---

def figure3_entropy(model, band_widths):
    """Bar chart: attention entropy per band — hard split vs AdapTIGER."""
    n_freq = model.enc_dim
    n_bands = len(band_widths)
    hard_widths = np.array([int(w) for w in band_widths])

    # Hard split entropy: log2(width) for uniform distribution
    hard_entropy = np.array([np.log2(w) if w > 1 else 0.0 for w in hard_widths])

    # AdapTIGER entropy from multiple test samples
    sample_weights = compute_per_sample_weights(model, TEST_DIR, n_samples=20)
    sfc_entropy = entropy_per_band(sample_weights)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    x = np.arange(n_bands)
    width = 0.35

    ax.bar(x - width/2, hard_entropy, width, color="#9CA3AF", alpha=0.8,
           label="Baseline TIGER (uniform within band)")
    ax.bar(x + width/2, sfc_entropy, width, color="#10B981", alpha=0.8,
           label="AdapTIGER (learned attention)")

    ax.set_xlabel("Band index ($k$)")
    ax.set_ylabel("Attention entropy (bits)")
    ax.set_title("Attention Entropy per Band", fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_xlim(-0.5, n_bands - 0.5)

    out = os.path.join(OUTPUT_DIR, "fig3_entropy.pdf")
    plt.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# --- Figure 4: Input Adaptivity Heatmap ---

def figure4_adaptivity(model, band_widths):
    """Heatmap of cross-input attention std across test samples."""
    sample_weights = compute_per_sample_weights(model, TEST_DIR, n_samples=50)
    std_map = sample_weights.std(axis=0)  # (K, F)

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
    plt.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# --- Main ---

def main():
    config_path, ckpt_dir, ckpt_name = resolve_sfc_checkpoint()
    if config_path is None:
        print("WARNING: No AdapTIGER checkpoint found. Generating baseline-only figures.")
        print("Re-run after v19 training produces a checkpoint.")

    # Load baseline for cosine similarity comparison
    print("Computing baseline band features...")
    try:
        baseline_feats = compute_baseline_band_features(TEST_DIR, n_samples=20)
        print(f"  Baseline features shape: {baseline_feats.shape}")
    except Exception as e:
        print(f"  WARNING: Could not load baseline features: {e}")
        baseline_feats = None

    if config_path is not None:
        print(f"Loading AdapTIGER model from {ckpt_dir}...")
        model, conf, epoch = load_model(config_path, ckpt_dir, ckpt_name)
        band_widths = model.band_width

        print(f"Generating Figure 1: Fixed vs Adaptive Routing...")
        figure1_fixed_vs_adaptive(model, band_widths)

        if baseline_feats is not None:
            print("Computing AdapTIGER band features...")
            sfc_feats = compute_band_features(model, TEST_DIR, n_samples=20)
            print(f"Generating Figure 2: Band Cosine Similarity...")
            figure2_cosine_similarity(model, baseline_feats, sfc_feats)

        print(f"Generating Figure 3: Attention Entropy...")
        figure3_entropy(model, band_widths)

        print(f"Generating Figure 4: Input Adaptivity...")
        figure4_adaptivity(model, band_widths)

    print("\nDone! Figures saved to paper_figures/")


if __name__ == "__main__":
    main()
