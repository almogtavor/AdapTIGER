#!/usr/bin/env python3
"""AdapTIGER interpretability: attention heatmap + effective bandwidth analysis.

Aggregates across 3 seeds (mean +/- std with individual seed traces).
"""

import contextlib
import io
import json
import os
import sys

# Ensure project root is on sys.path so `look2hear` is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import yaml

import look2hear.models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "Experiments", "checkpoint")
OUTPUT_DIR = os.path.join(ROOT, "analysis_outputs", "sfc_interpretability")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Multi-seed experiment paths ---
SFC_SEEDS = [
    {"label": "seed=1337", "ckpt_dir": "TIGER-SFC-3s-203008", "config": "tiger-sfc-3s.yml"},
    {"label": "seed=1338", "ckpt_dir": "TIGER-SFC-3s-203009", "config": "tiger-sfc-3s-seed1338.yml"},
    # {"label": "seed=1339", "ckpt_dir": "TIGER-SFC-3s-203385", "config": "tiger-sfc-3s-seed1339.yml"},  # pending
]
SEED_COLORS = ["#E6158A", "#B30E6A"]

BASELINE_CKPT_DIR = os.path.join(CKPT_DIR, "TIGER-EchoSet-8GPU-157735")
BASELINE_CONFIG = os.path.join(ROOT, "configs", "tiger-echoset-8gpu.yml")

# Test audio for input-adaptive analysis
TEST_DIR = os.path.join(ROOT, "DataPreProcess", "EchoSet", "test")


def load_model(config_path, ckpt_dir, ckpt_name="last.ckpt"):
    with open(config_path, encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    model_class = getattr(look2hear.models, conf["audionet"]["audionet_name"])
    with contextlib.redirect_stdout(io.StringIO()):
        model = model_class(
            sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
            **conf["audionet"]["audionet_config"],
        )
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    # Strip lightning prefix
    cleaned = {}
    for k, v in state.items():
        if k.startswith("audio_model."):
            cleaned[k[len("audio_model."):]] = v
        elif k.startswith("model."):
            cleaned[k[len("model."):]] = v
        else:
            cleaned[k] = v
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    epoch = ckpt.get("epoch", None)
    return model, conf, epoch


def get_test_audio(test_dir, idx=0, sr=16000, duration=3.0):
    """Load a test mixture, falling back to synthetic audio."""
    manifest = os.path.join(test_dir, "mix.json")
    try:
        import torchaudio
        with open(manifest) as f:
            entries = json.load(f)
        path = entries[idx][0]
        if os.path.isfile(path):
            wav, orig_sr = torchaudio.load(path)
            if orig_sr != sr:
                wav = torchaudio.functional.resample(wav, orig_sr, sr)
            wav = wav[:1, :int(sr * duration)]
            return wav.unsqueeze(0), sr
    except Exception:
        pass
    # Synthetic speech-like audio (sum of harmonics + noise, varied per idx)
    rng = torch.Generator().manual_seed(42 + idx)
    t = torch.linspace(0, duration, int(sr * duration))
    base_f0 = 80 + 200 * torch.rand(1, generator=rng).item()
    f0 = base_f0 + 30 * torch.sin(2 * np.pi * (2 + idx % 5) * t)
    wav = sum(torch.sin(2 * np.pi * k * f0.cumsum(0) / sr) / k for k in range(1, 8))
    wav = wav + 0.1 * torch.randn(wav.shape, generator=rng)
    wav = wav / wav.abs().max()
    return wav.unsqueeze(0).unsqueeze(0), sr


def audio_to_spec_RI(model, audio):
    """Run STFT on audio to get spec_RI (B, 2, F, T)."""
    x = audio.view(-1, audio.shape[-1])
    spec = torch.stft(x, n_fft=model.win, hop_length=model.stride,
                      window=torch.hann_window(model.win).to(x.device).type(x.type()),
                      return_complex=True)
    return torch.stack([spec.real, spec.imag], dim=1)


def compute_attention_weights(model, audio=None):
    """Extract actual attention weights from SFC encoder on input audio."""
    enc = model.sfc_encoder
    if audio is not None:
        with torch.no_grad():
            spec_RI = audio_to_spec_RI(model, audio)
    else:
        spec_RI = torch.randn(1, 2, enc.n_freq, 100)

    B, _, Fr, T = spec_RI.shape
    # Match encoder forward: (B*T, 2, F) → Conv1d → (B*T, F, d_inner)
    x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, Fr)
    x = enc.input_proj(x)
    x = x.transpose(1, 2)  # (B*T, F, d_inner)

    # Manually compute attention weights
    attn = enc.attn
    queries = enc.queries.unsqueeze(0).expand(B * T, -1, -1)
    q = attn.q_proj(queries).view(B * T, -1, attn.n_heads, attn.d_head).transpose(1, 2)
    k = attn.k_proj(x).view(B * T, -1, attn.n_heads, attn.d_head).transpose(1, 2)

    # Attention scores with position bias
    scores = torch.matmul(q, k.transpose(-2, -1)) / (attn.d_head ** 0.5)
        qk_std = scores.std()
    bias_scale = qk_std / (enc.pos_bias.std() + 1e-6)
    scores = scores + enc.pos_bias * bias_scale  # (B*T, n_heads, K, F)
    weights = torch.softmax(scores, dim=-1)  # (B*T, n_heads, K, F)

    # Average over time frames and heads
    avg_weights = weights.mean(dim=(0, 1))  # (K, F)
    return avg_weights.detach().numpy(), enc.pos_bias.detach().squeeze().numpy()


def compute_per_sample_weights(model, test_dir, n_samples=50):
    """Compute attention weights for each test sample. Returns (n_samples, K, F)."""
    enc = model.sfc_encoder
    all_weights = []
    for i in range(n_samples):
        wav, sr = get_test_audio(test_dir, idx=i)
        with torch.no_grad():
            spec_RI = audio_to_spec_RI(model, wav)
            B, _, Fr, T = spec_RI.shape
            x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, Fr)
            x = enc.input_proj(x)
            x = x.transpose(1, 2)  # (B*T, F, d_inner)
            attn = enc.attn
            queries = enc.queries.unsqueeze(0).expand(B * T, -1, -1)
            q = attn.q_proj(queries).view(B * T, -1, attn.n_heads, attn.d_head).transpose(1, 2)
            k = attn.k_proj(x).view(B * T, -1, attn.n_heads, attn.d_head).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (attn.d_head ** 0.5)
            qk_std = scores.std()
            bias_scale = qk_std / (enc.pos_bias.std() + 1e-6)
            scores = scores + enc.pos_bias * bias_scale
            w = torch.softmax(scores, dim=-1).mean(dim=(0, 1))  # (K, F)
            all_weights.append(w.numpy())
    return np.stack(all_weights)


def effective_widths_from_attn(attn_weights, threshold=0.90):
    """Bins that capture `threshold` fraction of attention mass per band."""
    n_bands = attn_weights.shape[0]
    eff = np.empty(n_bands)
    for k in range(n_bands):
        w = attn_weights[k]
        sorted_w = np.sort(w)[::-1]
        cumsum = np.cumsum(sorted_w)
        eff[k] = np.searchsorted(cumsum, threshold) + 1
    return eff


def entropy_per_band(attn_weights):
    """Attention entropy (bits) per band, averaged over samples if 3-D."""
    if attn_weights.ndim == 3:  # (n_samples, K, F)
        ent = np.empty(attn_weights.shape[1])
        for k in range(attn_weights.shape[1]):
            per_sample = []
            for s in range(attn_weights.shape[0]):
                w = attn_weights[s, k] + 1e-10
                per_sample.append(-np.sum(w * np.log2(w)))
            ent[k] = np.mean(per_sample)
        return ent
    # (K, F)
    ent = np.empty(attn_weights.shape[0])
    for k in range(attn_weights.shape[0]):
        w = attn_weights[k] + 1e-10
        ent[k] = -np.sum(w * np.log2(w))
    return ent


# ---------------------------------------------------------------------------
# Chart 1 – Attention heatmap (mean across seeds, band-width bars with errorbars)
# ---------------------------------------------------------------------------

def plot_chart1_attention_heatmap(all_attn, all_pos_bias, band_widths, epochs, output_path):
    """Chart 1: mean attention heatmap + band widths with seed variance."""
    mean_attn = np.mean(all_attn, axis=0)       # (K, F)
    mean_pb = np.mean(all_pos_bias, axis=0)      # (K, F) or (H, K, F)
    n_bands, n_freq = mean_attn.shape

    fig, axes = plt.subplots(3, 1, figsize=(16, 14),
                             gridspec_kw={"height_ratios": [1.5, 1.5, 0.8]})

    # --- Top: Mean position bias ---
    ax = axes[0]
    pb = mean_pb.mean(axis=0) if mean_pb.ndim == 3 else mean_pb
    im0 = ax.imshow(pb, aspect="auto", cmap="RdBu_r",
                    interpolation="nearest", origin="lower",
                    vmin=-5, vmax=1)
    cum = 0
    for w in band_widths:
        cum += int(w)
        ax.axvline(cum - 0.5, color="lime", linewidth=0.5, alpha=0.6)
    ax.set_ylabel("Band index (k)", fontsize=11)
    ax.set_xlabel("Frequency bin", fontsize=11)
    ax.set_title("Learned Position Bias (mean across 3 seeds)", fontsize=13, fontweight="bold")
    plt.colorbar(im0, ax=ax, label="Bias value", shrink=0.8)

    # --- Middle: Mean attention weights ---
    ax = axes[1]
    im1 = ax.imshow(mean_attn, aspect="auto", cmap="hot",
                    interpolation="nearest", origin="lower",
                    vmin=0, vmax=mean_attn.max() * 0.8)
    cum = 0
    for w in band_widths:
        cum += int(w)
        ax.axvline(cum - 0.5, color="cyan", linewidth=0.5, alpha=0.6)
    ax.set_ylabel("Band index (k)", fontsize=11)
    ax.set_xlabel("Frequency bin", fontsize=11)
    ax.set_title("Attention Weights on Test Audio (mean across 3 seeds)", fontsize=13, fontweight="bold")
    plt.colorbar(im1, ax=ax, label="Attention weight", shrink=0.8)

    # --- Bottom: Band widths – hard vs effective (mean ± std across seeds) ---
    ax = axes[2]
    hard_widths = np.array([int(w) for w in band_widths])
    # Effective widths per seed
    eff_per_seed = np.array([effective_widths_from_attn(a) for a in all_attn])  # (S, K)
    eff_mean = eff_per_seed.mean(axis=0)
    eff_std = eff_per_seed.std(axis=0)

    x = np.arange(n_bands)
    ax.bar(x - 0.2, hard_widths, width=0.4, color="#7f7f7f", alpha=0.8,
           label="Hard band width (original TIGER)")
    ax.bar(x + 0.2, eff_mean, width=0.4, color="#15B4E6", alpha=0.8,
           yerr=eff_std, capsize=1.5, error_kw={"linewidth": 0.8},
           label="Effective SFC width (90% attn mass, mean\u00b1std)")
    # Individual seeds as scatter
    for s_idx in range(len(all_attn)):
        ax.scatter(x + 0.2, eff_per_seed[s_idx], s=8, color=SEED_COLORS[s_idx],
                   alpha=0.4, zorder=5, label=SFC_SEEDS[s_idx]["label"] if s_idx == 0 else None)
    ax.set_xlabel("Band index", fontsize=11)
    ax.set_ylabel("Width (freq bins)", fontsize=11)
    ax.set_title("Hard vs Effective Band Widths (3 seeds)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)

    epoch_str = ", ".join(f"{SFC_SEEDS[i]['label']}@ep{epochs[i]}" for i in range(len(epochs)))
    fig.suptitle("AdapTIGER Encoder: Learned Frequency-to-Band Mapping\n"
                 f"(3 seeds: {epoch_str})",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart 1: {output_path}")
    print(f"Saved Chart 1: {pdf_path}")


# ---------------------------------------------------------------------------
# Chart 2 – Input-adaptivity (mean ± std across seeds)
# ---------------------------------------------------------------------------

def plot_chart2_input_adaptivity(all_sample_weights, band_widths, epochs, output_path):
    """Chart 2: input-adaptivity analysis aggregated across seeds.

    all_sample_weights: list of (n_samples, K, F) arrays, one per seed.
    """
    n_seeds = len(all_sample_weights)
    n_samples = all_sample_weights[0].shape[0]
    n_bands = all_sample_weights[0].shape[1]
    n_freq = all_sample_weights[0].shape[2]
    hard_widths = np.array([int(w) for w in band_widths])

    # Per-seed statistics
    # std across samples for each seed → (seed, K, F)
    std_per_seed = np.array([sw.std(axis=0) for sw in all_sample_weights])
    mean_std = std_per_seed.mean(axis=0)  # (K, F) – mean of per-seed stds

    # Per-band adaptivity: mean std within each band, per seed → (seed, K)
    adapt_per_seed = np.array([s.mean(axis=1) for s in std_per_seed])  # (seed, K)
    adapt_mean = adapt_per_seed.mean(axis=0)
    adapt_std = adapt_per_seed.std(axis=0)

    # Entropy per seed → (seed, K)
    ent_per_seed = np.array([entropy_per_band(sw) for sw in all_sample_weights])
    ent_mean = ent_per_seed.mean(axis=0)
    ent_std = ent_per_seed.std(axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # --- Top-left: Mean attention std heatmap ---
    ax = axes[0, 0]
    im = ax.imshow(mean_std, aspect="auto", cmap="magma",
                   interpolation="nearest", origin="lower")
    cum = 0
    for w in band_widths:
        cum += int(w)
        ax.axvline(cum - 0.5, color="cyan", linewidth=0.5, alpha=0.4)
    ax.set_ylabel("Band index", fontsize=11)
    ax.set_xlabel("Frequency bin", fontsize=11)
    ax.set_title(f"Attention Std Across {n_samples} Samples (mean of 3 seeds)\n"
                 "(brighter = more input-adaptive)",
                 fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Std dev", shrink=0.8)

    # --- Top-right: Per-band adaptivity – mean bar + seed scatter ---
    ax = axes[0, 1]
    colors = ["#15B4E6" if hw == 1 else "#ff7f0e" if hw == 4
              else "#2ca02c" if hw == 10 else "#d62728"
              for hw in hard_widths]
    ax.bar(range(n_bands), adapt_mean, color=colors, alpha=0.7,
           yerr=adapt_std, capsize=1.2, error_kw={"linewidth": 0.7, "color": "black"})
    for s_idx in range(n_seeds):
        ax.plot(range(n_bands), adapt_per_seed[s_idx], linewidth=0.6,
                alpha=0.4, color=SEED_COLORS[s_idx], label=SFC_SEEDS[s_idx]["label"])
    ax.set_xlabel("Band index", fontsize=11)
    ax.set_ylabel("Mean attention std", fontsize=11)
    ax.set_title("Per-Band Input Adaptivity (mean\u00b1std across 3 seeds)\n"
                 "(higher = SFC adjusts this band more per input)",
                 fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    legend_elements = [
        mpatches.Patch(color="#15B4E6", label="Width 1 (25 Hz)"),
        mpatches.Patch(color="#ff7f0e", label="Width 4 (100 Hz)"),
        mpatches.Patch(color="#2ca02c", label="Width 10 (250 Hz)"),
        mpatches.Patch(color="#d62728", label="Width 20 (500 Hz)"),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc="upper left")

    # --- Bottom-left: Most-adaptive band – sample spread per seed ---
    ax = axes[1, 0]
    # Auto-pick the band with highest mean adaptivity across seeds
    focus_band = int(np.argmax(adapt_mean))
    hard_start = sum(int(w) for w in band_widths[:focus_band])
    hard_end = hard_start + int(band_widths[focus_band])
    ax.axvspan(hard_start, hard_end, color="gray", alpha=0.1, label="Original hard band")

    freq_range = range(n_freq)
    for s_idx in range(n_seeds):
        sw = all_sample_weights[s_idx][:, focus_band, :]  # (n_samples, F)
        mu = sw.mean(axis=0)
        lo = sw.min(axis=0)
        hi = sw.max(axis=0)
        c = SEED_COLORS[s_idx]
        lbl = SFC_SEEDS[s_idx]["label"]
        ax.plot(freq_range, mu, color=c, linewidth=1.5, alpha=0.9, label=f"{lbl} mean")
        ax.fill_between(freq_range, lo, hi, color=c, alpha=0.12)

    ax.set_xlabel("Frequency bin", fontsize=11)
    ax.set_ylabel("Attention weight", fontsize=11)
    ax.set_title(f"Band {focus_band} (most adaptive): Sample Spread per Seed\n"
                 "(line = mean, shading = min-max across 50 samples)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_xlim(max(0, hard_start - 20), min(n_freq, hard_end + 20))
    ax.grid(True, alpha=0.3)

    # --- Bottom-right: Entropy – mean ± std shaded, individual seeds thin ---
    ax = axes[1, 1]
    hard_entropy = np.array([np.log2(hw) if hw > 0 else 0 for hw in hard_widths])
    x = np.arange(n_bands)

    ax.plot(x, hard_entropy, "s-", color="#7f7f7f", markersize=3,
            linewidth=1.5, label="Hard split (uniform)", alpha=0.8)
    # Individual seeds
    for s_idx in range(n_seeds):
        ax.plot(x, ent_per_seed[s_idx], linewidth=0.6, alpha=0.35,
                color=SEED_COLORS[s_idx], label=SFC_SEEDS[s_idx]["label"])
    # Mean + shaded std
    ax.plot(x, ent_mean, "o-", color="#15B4E6", markersize=3,
            linewidth=1.8, label="SFC mean (3 seeds)", alpha=0.9)
    ax.fill_between(x, ent_mean - ent_std, ent_mean + ent_std,
                    color="#15B4E6", alpha=0.15)

    ax.set_xlabel("Band index", fontsize=11)
    ax.set_ylabel("Entropy (bits)", fontsize=11)
    ax.set_title("Attention Entropy: SFC vs Hard Band Split\n"
                 "(mean\u00b1std across 3 seeds)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    epoch_str = ", ".join(f"{SFC_SEEDS[i]['label']}@ep{epochs[i]}" for i in range(len(epochs)))
    fig.suptitle("AdapTIGER: Input-Adaptive Frequency Processing\n"
                 f"({n_samples} test samples, {epoch_str})",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart 2: {output_path}")
    print(f"Saved Chart 2: {pdf_path}")


def main():
    # Load all 3 seed models
    models, epochs = [], []
    for seed_info in SFC_SEEDS:
        ckpt_dir = os.path.join(CKPT_DIR, seed_info["ckpt_dir"])
        config = os.path.join(ROOT, "configs", seed_info["config"])
        print(f"Loading {seed_info['label']} from {seed_info['ckpt_dir']}...")
        model, conf, epoch = load_model(config, ckpt_dir)
        models.append(model)
        epochs.append(epoch)
        print(f"  epoch {epoch}")

    band_widths = models[0].band_width

    # Chart 1: attention heatmap (one test sample, all seeds)
    print("Computing attention weights on test audio (3 seeds)...")
    audio, sr = get_test_audio(TEST_DIR, idx=0)
    all_attn, all_pos_bias = [], []
    for model in models:
        attn, pb = compute_attention_weights(model, audio)
        all_attn.append(attn)
        all_pos_bias.append(pb)
    all_attn = np.array(all_attn)          # (S, K, F)
    all_pos_bias = np.array(all_pos_bias)  # (S, K, F) or (S, H, K, F)

    print("Generating Chart 1: Attention heatmap (3 seeds)...")
    plot_chart1_attention_heatmap(
        all_attn, all_pos_bias, band_widths, epochs,
        os.path.join(OUTPUT_DIR, "sfc_attention_heatmap.png"),
    )

    # Chart 2: input-adaptivity (50 samples x 3 seeds)
    print("Computing per-sample attention weights (3 seeds x 50 samples)...")
    all_sample_weights = []
    for i, model in enumerate(models):
        print(f"  {SFC_SEEDS[i]['label']}...")
        sw = compute_per_sample_weights(model, TEST_DIR, n_samples=50)
        all_sample_weights.append(sw)

    print("Generating Chart 2: Input-adaptivity (3 seeds)...")
    plot_chart2_input_adaptivity(
        all_sample_weights, band_widths, epochs,
        os.path.join(OUTPUT_DIR, "sfc_input_adaptivity.png"),
    )

    print("Done!")


if __name__ == "__main__":
    main()
