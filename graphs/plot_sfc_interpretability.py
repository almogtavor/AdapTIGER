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
# v9 seeds (completed, for reference in comparison charts)
V9_SEEDS = [
    {"label": "v9-s1337", "ckpt_dir": "TIGER-SFC-v9-3s-205626", "config": "tiger-sfc-v9-3s.yml"},
    {"label": "v9-s1338", "ckpt_dir": "TIGER-SFC-v9-3s-205628", "config": "tiger-sfc-v9-3s-seed1338.yml"},
    {"label": "v9-s1339", "ckpt_dir": "TIGER-SFC-v9-3s-205696", "config": "tiger-sfc-v9-3s-seed1339.yml"},
]

# v11 seeds (current primary – SwiGLU FFN + fixed SIGReg buffer)
SFC_SEEDS = [
    {"label": "v11-s1337", "ckpt_dir": "TIGER-SFC-v11-3s-209530", "config": "tiger-sfc-v11-3s.yml"},
    {"label": "v11-s1338", "ckpt_dir": "TIGER-SFC-v11-3s-209559", "config": "tiger-sfc-v11-3s-seed1338.yml"},
    {"label": "v11-s1339", "ckpt_dir": "TIGER-SFC-v11-3s-209560", "config": "tiger-sfc-v11-3s-seed1339.yml"},
]
SEED_COLORS = ["#00C49A", "#007A5E", "#003D2E"]

# v10 experiment (completed, d_inner=48, single seed)
V10_INFO = {"label": "v10-s1337", "ckpt_dir": "TIGER-SFC-v10-3s-206785", "config": "tiger-sfc-v10-3s.yml"}
V10_COLOR = "#2196F3"
V11_COLOR = "#00C49A"

BASELINE_CKPT_DIR = os.path.join(CKPT_DIR, "TIGER-EchoSet-8GPU-157735")
BASELINE_CONFIG = os.path.join(ROOT, "configs", "tiger-echoset-8gpu.yml")
BASELINE_3S_CKPT_DIR = os.path.join(CKPT_DIR, "TIGER-Baseline-3s-197127")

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
    # Remap keys from older checkpoint layouts to current model:
    # - Decoder input_proj changed from bare nn.Linear to nn.Sequential(Linear, RMSNorm)
    # - Encoder RMSNorm1d at input_proj.3 lost its bias parameter
    remapped = {}
    for k, v in cleaned.items():
        if k == "sfc_decoder.input_proj.weight":
            remapped["sfc_decoder.input_proj.0.weight"] = v
        elif k == "sfc_decoder.input_proj.bias":
            remapped["sfc_decoder.input_proj.0.bias"] = v
        elif k == "sfc_encoder.input_proj.3.bias":
            continue  # RMSNorm1d has no bias in current code
        else:
            remapped[k] = v
    # Initialize any missing params (e.g. decoder RMSNorm weight) from scratch
    model.load_state_dict(remapped, strict=False)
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
    # Auto-pick the band with highest mean adaptivity across seeds (exclude last band)
    adapt_excl_last = adapt_mean[:-1]
    focus_band = int(np.argmax(adapt_excl_last))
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


def compute_band_features(model, test_dir, n_samples=20):
    """Compute band features (post cross-attention output) for collapse analysis.

    Returns (n_samples, K, d_inner) array.
    """
    enc = model.sfc_encoder
    all_feats = []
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
            v = attn.v_proj(x).view(B * T, -1, attn.n_heads, attn.d_head).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (attn.d_head ** 0.5)
            qk_std = scores.std()
            bias_scale = qk_std / (enc.pos_bias.std() + 1e-6)
            scores = scores + enc.pos_bias * bias_scale
            w = torch.softmax(scores, dim=-1)
            out = torch.matmul(w, v).transpose(1, 2).reshape(B * T, -1, attn.n_heads * attn.d_head)
            out = attn.out_proj(out)  # (B*T, K, d_inner)
            # Apply SwiGLU FFN with residual if present
            if hasattr(enc, 'ffn'):
                out = enc.ffn(out) + out
            # Average over time frames
            feat = out.mean(dim=0).numpy()  # (K, d_inner)
            all_feats.append(feat)
    return np.stack(all_feats)


def compute_baseline_band_features(test_dir, n_samples=20):
    """Compute band features for baseline (hard band split + BN)."""
    ckpt_dir = BASELINE_3S_CKPT_DIR
    conf_path = os.path.join(ckpt_dir, "conf.yml")
    with open(conf_path, encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    model_class = getattr(look2hear.models, conf["audionet"]["audionet_name"])
    with contextlib.redirect_stdout(io.StringIO()):
        model = model_class(
            sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
            **conf["audionet"]["audionet_config"],
        )
    ckpt = torch.load(os.path.join(ckpt_dir, "best_model.pth"),
                      map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    cleaned = {k.replace("audio_model.", "").replace("model.", ""): v
               for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()

    all_feats = []
    for i in range(n_samples):
        wav, sr = get_test_audio(test_dir, idx=i)
        with torch.no_grad():
            spec_RI = audio_to_spec_RI(model, wav)
            B = spec_RI.shape[0]
            band_idx = 0
            subband_feature = []
            for bi in range(len(model.band_width)):
                sub_ri = spec_RI[:, :, band_idx:band_idx + model.band_width[bi]].contiguous()
                feat = model.BN[bi](sub_ri.view(B, model.band_width[bi] * 2, -1))
                subband_feature.append(feat)
                band_idx += model.band_width[bi]
            subband_feature = torch.stack(subband_feature, 1)  # (B, K, N, T)
            bf = subband_feature.squeeze(0).mean(dim=-1).numpy()  # (K, N)
            all_feats.append(bf)
    return np.stack(all_feats)


# ---------------------------------------------------------------------------
# Chart 3 – Band cosine similarity matrix: Baseline vs v9 vs v10
# ---------------------------------------------------------------------------

def plot_chart3_cosine_similarity(baseline_feats, v9_feats, v10_feats, output_path,
                                  v11_feats=None):
    """Chart 3: K×K band cosine similarity heatmaps side-by-side."""
    from itertools import combinations

    datasets = [
        ("Baseline (13.09 SI-SDRi)", baseline_feats),
        ("v9 best (11.67 SI-SDRi)", v9_feats),
        ("v10 (11.33 SI-SDRi)", v10_feats),
    ]
    if v11_feats is not None:
        datasets.append(("v11 best (training)", v11_feats))

    n_panels = len(datasets)
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 7))
    if n_panels == 1:
        axes = [axes]

    for ax, (title, feats) in zip(axes, datasets):
        avg = feats.mean(axis=0)  # (K, d)
        K = avg.shape[0]
        cos_mat = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                ni, nj = np.linalg.norm(avg[i]), np.linalg.norm(avg[j])
                cos_mat[i, j] = np.dot(avg[i], avg[j]) / (ni * nj + 1e-8)

        # Compute summary stats
        adj_sims = [cos_mat[k, k + 1] for k in range(K - 1)]
        all_sims = [cos_mat[i, j] for i, j in combinations(range(K), 2)]
        U, S, _ = np.linalg.svd(avg, full_matrices=False)
        S_n = S / S.sum()
        eff_rank = np.exp(-np.sum(S_n * np.log(S_n + 1e-10)))

        im = ax.imshow(cos_mat, aspect="equal", cmap="RdBu_r",
                       vmin=-0.2, vmax=1.0, origin="lower",
                       interpolation="nearest")
        ax.set_xlabel("Band index", fontsize=11)
        ax.set_ylabel("Band index", fontsize=11)
        ax.set_title(f"{title}\nadj_cos={np.mean(adj_sims):.3f}  "
                     f"all_cos={np.mean(all_sims):.3f}  "
                     f"eff_rank={eff_rank:.1f}/{K}",
                     fontsize=11, fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.8, label="Cosine similarity")

    fig.suptitle("Band Feature Diversity: Pairwise Cosine Similarity\n"
                 "(blue = diverse, red = collapsed - lower is better)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart 3: {output_path}")


# ---------------------------------------------------------------------------
# Chart 4 – Val loss trajectory: Baseline vs v9 (all seeds) vs v10
# ---------------------------------------------------------------------------

def parse_val_loss_from_log(log_path):
    """Extract (epoch, val_loss) pairs from a training log."""
    epochs, losses = [], []
    with open(log_path) as f:
        for line in f:
            if "val_loss/dataloader_idx_0" in line and "reached" in line:
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == "Epoch":
                        try:
                            ep_str = parts[i + 1].rstrip(",:")
                            ep = int(ep_str)
                        except (IndexError, ValueError):
                            continue
                    if p == "reached":
                        try:
                            val = float(parts[i + 1])
                        except (IndexError, ValueError):
                            continue
                if ep is not None and val is not None:
                    epochs.append(ep)
                    losses.append(val)
    return np.array(epochs), np.array(losses)


def plot_chart4_val_loss_trajectory(output_path):
    """Chart 4: val loss over epochs for baseline, v9 seeds, v10, v11 seeds."""
    LOG_DIR = os.path.join(ROOT, "logs")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # --- Left: Val loss over epochs ---
    ax = axes[0]

    # Baseline-3s
    bl_ep, bl_loss = parse_val_loss_from_log(os.path.join(LOG_DIR, "train.197127.log"))
    ax.plot(bl_ep, -bl_loss, "k-", linewidth=2.5, label="Baseline-3s (821K)", alpha=0.9)

    # v9 seeds (thin, for reference)
    v9_jobs = [("v9-s1337", "train.205626.log"), ("v9-s1338", "train.205628.log"),
               ("v9-s1339", "train.205696.log")]
    v9_colors = ["#FF8DCE", "#B30E6A", "#500190"]
    for (label, logf), color in zip(v9_jobs, v9_colors):
        ep, loss = parse_val_loss_from_log(os.path.join(LOG_DIR, logf))
        ax.plot(ep, -loss, color=color, linewidth=0.8, alpha=0.35, label=label)

    # v10
    v10_ep, v10_loss = parse_val_loss_from_log(os.path.join(LOG_DIR, "train.206785.log"))
    ax.plot(v10_ep, -v10_loss, color=V10_COLOR, linewidth=1.5, label="v10-s1337 (d=48)",
            linestyle="--", alpha=0.7)

    # v11 seeds (prominent)
    v11_jobs = [("v11-s1337", "train.209530.log"), ("v11-s1338", "train.209559.log"),
                ("v11-s1339", "train.209560.log")]
    v11_colors = SEED_COLORS
    for (label, logf), color in zip(v11_jobs, v11_colors):
        logpath = os.path.join(LOG_DIR, logf)
        if os.path.isfile(logpath):
            ep, loss = parse_val_loss_from_log(logpath)
            if len(ep) > 0:
                ax.plot(ep, -loss, color=color, linewidth=1.8, alpha=0.85, label=label)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Val SI-SDRi (higher = better)", fontsize=12)
    ax.set_title("Validation Loss Trajectory\n(negated: higher = better separation)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    # --- Right: Epoch-matched gap to baseline ---
    ax = axes[1]

    # v9 mean
    max_ep_v9 = min(len(bl_ep), min(len(parse_val_loss_from_log(os.path.join(LOG_DIR, l))[0])
                                     for _, l in v9_jobs))
    v9_all = []
    for _, logf in v9_jobs:
        ep, loss = parse_val_loss_from_log(os.path.join(LOG_DIR, logf))
        v9_all.append(loss[:max_ep_v9])
    v9_mean = np.mean(v9_all, axis=0)
    v9_std = np.std(v9_all, axis=0)
    bl_matched_v9 = bl_loss[:max_ep_v9]
    gap_v9 = v9_mean - bl_matched_v9
    ep_range_v9 = bl_ep[:max_ep_v9]

    ax.plot(ep_range_v9, gap_v9, color="#B30E6A", linewidth=1.5, alpha=0.5,
            label="v9 mean gap")
    ax.fill_between(ep_range_v9, gap_v9 - v9_std, gap_v9 + v9_std,
                    color="#B30E6A", alpha=0.08)

    # v10 gap
    v10_matched_len = min(len(v10_ep), len(bl_ep))
    v10_gap = v10_loss[:v10_matched_len] - bl_loss[:v10_matched_len]
    ax.plot(bl_ep[:v10_matched_len], v10_gap, color=V10_COLOR, linewidth=1.5,
            linestyle="--", alpha=0.6, label="v10 gap")

    # v11 mean gap
    v11_all_losses = []
    for _, logf in v11_jobs:
        logpath = os.path.join(LOG_DIR, logf)
        if os.path.isfile(logpath):
            ep, loss = parse_val_loss_from_log(logpath)
            if len(ep) > 0:
                v11_all_losses.append((ep, loss))
    if v11_all_losses:
        max_ep_v11 = min(len(bl_ep), min(len(ep) for ep, _ in v11_all_losses))
        v11_losses = np.array([loss[:max_ep_v11] for _, loss in v11_all_losses])
        v11_mean = np.mean(v11_losses, axis=0)
        v11_std = np.std(v11_losses, axis=0)
        bl_matched_v11 = bl_loss[:max_ep_v11]
        gap_v11 = v11_mean - bl_matched_v11
        ep_range_v11 = bl_ep[:max_ep_v11]

        ax.plot(ep_range_v11, gap_v11, color=V11_COLOR, linewidth=2.5,
                label="v11 mean gap", alpha=0.9)
        ax.fill_between(ep_range_v11, gap_v11 - v11_std, gap_v11 + v11_std,
                        color=V11_COLOR, alpha=0.15)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="-")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Gap (dB, 0 = matches baseline)", fontsize=12)
    ax.set_title("Gap to Baseline Over Training\n(0 = matched, positive = behind)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Training Dynamics: SFC vs Baseline",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart 4: {output_path}")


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

    # Chart 3: Band cosine similarity (baseline vs v9 vs v10 vs v11)
    print("Loading v10 and v9-best models for comparison...")
    v10_ckpt_dir = os.path.join(CKPT_DIR, V10_INFO["ckpt_dir"])
    v10_config = os.path.join(ROOT, "configs", V10_INFO["config"])
    v10_model, v10_conf, v10_epoch = load_model(v10_config, v10_ckpt_dir)
    print(f"  v10 epoch {v10_epoch}")

    # Load v9 best seed for comparison
    v9_best_info = V9_SEEDS[1]  # s1338
    v9_ckpt_dir = os.path.join(CKPT_DIR, v9_best_info["ckpt_dir"])
    v9_config = os.path.join(ROOT, "configs", v9_best_info["config"])
    v9_model, _, v9_epoch = load_model(v9_config, v9_ckpt_dir)
    print(f"  v9-s1338 epoch {v9_epoch}")

    print("Computing band features for collapse analysis (20 samples each)...")
    print("  v9-s1338 (best seed)...")
    v9_feats = compute_band_features(v9_model, TEST_DIR, n_samples=20)
    print("  v10...")
    v10_feats = compute_band_features(v10_model, TEST_DIR, n_samples=20)
    # Pick v11 best seed (s1339, highest val_loss) for Chart 3
    print("  v11-best...")
    v11_best_idx = 2  # s1339, best val_loss so far
    v11_feats = compute_band_features(models[v11_best_idx], TEST_DIR, n_samples=20)
    print("  baseline...")
    baseline_feats = compute_baseline_band_features(TEST_DIR, n_samples=20)

    print("Generating Chart 3: Band cosine similarity...")
    plot_chart3_cosine_similarity(
        baseline_feats, v9_feats, v10_feats,
        os.path.join(OUTPUT_DIR, "sfc_band_cosine_similarity.png"),
        v11_feats=v11_feats,
    )

    # Chart 4: Val loss trajectory
    print("Generating Chart 4: Val loss trajectory...")
    plot_chart4_val_loss_trajectory(
        os.path.join(OUTPUT_DIR, "sfc_val_loss_trajectory.png"),
    )

    print("Done!")


if __name__ == "__main__":
    main()
