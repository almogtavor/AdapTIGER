#!/usr/bin/env python3
"""AdapTIGER interpretability: attention heatmap + effective bandwidth analysis.

Aggregates across 3 seeds (mean +/- std with individual seed traces).
"""

import contextlib
import io
import json
import os
import sys
from glob import glob

# Ensure project root is on sys.path so `look2hear` is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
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

# v14 seeds (top-5% cosine-collapse barrier + weak adaptivity regularizer)
V14_SEEDS = [
    {"label": "v14-s1337", "ckpt_dir": "TIGER-SFC-v14-3s-213705", "config": "tiger-sfc-v14-3s.yml"},
    {"label": "v14-s1338", "ckpt_dir": "TIGER-SFC-v14-3s-213704", "config": "tiger-sfc-v14-3s-seed1338.yml"},
    {"label": "v14-s1339", "ckpt_dir": "TIGER-SFC-v14-3s-213706", "config": "tiger-sfc-v14-3s-seed1339.yml"},
]

# v16 seeds (G1 gated attention + topk from epoch 0)
V16_SEEDS = [
    {"label": "v16-s1337", "ckpt_dir": "TIGER-SFC-v16-3s-215039", "config": "tiger-sfc-v16-3s.yml"},
    {"label": "v16-s1338", "ckpt_dir": "TIGER-SFC-v16-3s-215040", "config": "tiger-sfc-v16-3s-seed1338.yml"},
    {"label": "v16-s1339", "ckpt_dir": "TIGER-SFC-v16-3s-215081", "config": "tiger-sfc-v16-3s-seed1339.yml"},
]

# v17 seeds (all-pairs collapse barrier - cancelled, never trained)
V17_SEEDS = [
    {"label": "v17-s1337", "ckpt_dir": "TIGER-SFC-v17-3s-217189", "config": "tiger-sfc-v17-3s.yml"},
    {"label": "v17-s1338", "ckpt_dir": "TIGER-SFC-v17-3s-217190", "config": "tiger-sfc-v17-3s-seed1338.yml"},
    {"label": "v17-s1339", "ckpt_dir": "TIGER-SFC-v17-3s-217191", "config": "tiger-sfc-v17-3s-seed1339.yml"},
]

# v18 seeds (safety-net barrier + second-derivative smoothness)
V18_SEEDS = [
    {"label": "v18-s1337", "ckpt_dir": "TIGER-SFC-v18-3s-217568", "config": "tiger-sfc-v18-3s.yml"},
    {"label": "v18-s1338", "ckpt_dir": "TIGER-SFC-v18-3s-217569", "config": "tiger-sfc-v18-3s-seed1338.yml"},
    {"label": "v18-s1339", "ckpt_dir": "TIGER-SFC-v18-3s-217570", "config": "tiger-sfc-v18-3s-seed1339.yml"},
]

# AdapTIGER-reg seeds (2-layer Conv2d+GELU encoder, with aux losses)
SFC_SEEDS = [
    {"label": "adaptiger-reg-s1337", "ckpt_dir": "AdapTIGER-reg-2dGELU-237387", "config": "tiger-sfc-reg-2dGELU-seed1337.yml", "log_jobs": [237387, 276251, 280083, 286073, 287207]},
    {"label": "adaptiger-reg-s1338", "ckpt_dir": "AdapTIGER-reg-2dGELU-237384", "config": "tiger-sfc-reg-2dGELU-seed1338.yml", "log_jobs": [237384, 280081, 286071, 304314]},
    {"label": "adaptiger-reg-s1339", "ckpt_dir": "AdapTIGER-reg-2dGELU-237385", "config": "tiger-sfc-reg-2dGELU-seed1339.yml", "log_jobs": [237385, 280082, 286072, 304315]},
]
SEED_COLORS = ["#00C49A", "#007A5E", "#003D2E"]

# Clean ablation (2-layer Conv2d+GELU encoder, no aux losses)
CLEAN_INFO = {"label": "adaptiger-clean-s1337", "ckpt_dir": "AdapTIGER-clean-2dGELU-237381", "config": "tiger-sfc-clean-2dGELU-seed1337.yml"}
CLEAN_SEEDS = [
    {"label": "adaptiger-clean-s1337", "ckpt_dir": "AdapTIGER-clean-2dGELU-237381", "config": "tiger-sfc-clean-2dGELU-seed1337.yml", "log_jobs": [237381, 258871, 276248, 304312]},
    {"label": "adaptiger-clean-s1338", "ckpt_dir": "AdapTIGER-clean-2dGELU-237382", "config": "tiger-sfc-clean-2dGELU-seed1338.yml", "log_jobs": [237382, 258872, 276249, 286070, 304313]},
    {"label": "adaptiger-clean-s1339", "ckpt_dir": "AdapTIGER-clean-2dGELU-237383", "config": "tiger-sfc-clean-2dGELU-seed1339.yml", "log_jobs": [237383, 258873, 276250, 280080]},
]
CLEAN_COLOR = "#7C3AED"

# AdapTIGER-clean-2dGELU seeds (2-layer Conv2d+GELU encoder, no aux losses)
CLEAN_2DGELU_SEEDS = [
    {"label": "clean-2dGELU-s1337", "ckpt_dir": "AdapTIGER-clean-2dGELU-237381", "config": "tiger-sfc-clean-2dGELU-seed1337.yml", "log_jobs": [237381, 258871, 276248, 304312]},
    {"label": "clean-2dGELU-s1338", "ckpt_dir": "AdapTIGER-clean-2dGELU-237382", "config": "tiger-sfc-clean-2dGELU-seed1338.yml", "log_jobs": [237382, 258872, 276249, 286070, 304313]},
    {"label": "clean-2dGELU-s1339", "ckpt_dir": "AdapTIGER-clean-2dGELU-237383", "config": "tiger-sfc-clean-2dGELU-seed1339.yml", "log_jobs": [237383, 258873, 276250, 280080]},
]
CLEAN_2DGELU_COLOR = "#00CC66"

# AdapTIGER-reg-2dGELU seeds (2-layer Conv2d+GELU encoder, with aux losses)
REG_2DGELU_SEEDS = [
    {"label": "reg-2dGELU-s1337", "ckpt_dir": "AdapTIGER-reg-2dGELU-237387", "config": "tiger-sfc-reg-2dGELU-seed1337.yml", "log_jobs": [237387, 276251, 280083, 286073, 287207]},
    {"label": "reg-2dGELU-s1338", "ckpt_dir": "AdapTIGER-reg-2dGELU-237384", "config": "tiger-sfc-reg-2dGELU-seed1338.yml", "log_jobs": [237384, 280081, 286071, 304314]},
    {"label": "reg-2dGELU-s1339", "ckpt_dir": "AdapTIGER-reg-2dGELU-237385", "config": "tiger-sfc-reg-2dGELU-seed1339.yml", "log_jobs": [237385, 280082, 286072, 304315]},
]
REG_2DGELU_COLOR = "#FF6600"

# v10 experiment (completed, d_inner=48, single seed)
V10_INFO = {"label": "v10-s1337", "ckpt_dir": "TIGER-SFC-v10-3s-206785", "config": "tiger-sfc-v10-3s.yml"}
V10_COLOR = "#2196F3"
SFC_PRIMARY_COLOR = "#00C49A"

BASELINE_CKPT_DIR = os.path.join(CKPT_DIR, "TIGER-EchoSet-8GPU-157735")
BASELINE_CONFIG = os.path.join(ROOT, "configs", "tiger-echoset-8gpu.yml")
BASELINE_3S_CKPT_DIR = os.path.join(CKPT_DIR, "TIGER-Baseline-3s-197127")

# Test audio for input-adaptive analysis
TEST_DIR = os.path.join(ROOT, "DataPreProcess", "EchoSet", "test")


def resolve_checkpoint_dir(exp_info):
    if "ckpt_dir" in exp_info:
        return os.path.join(CKPT_DIR, exp_info["ckpt_dir"])
    prefix = exp_info["exp_prefix"]
    matches = sorted(
        glob(os.path.join(CKPT_DIR, f"{prefix}-*")),
        key=lambda path: int(path.rsplit("-", 1)[-1]) if path.rsplit("-", 1)[-1].isdigit() else -1,
    )
    if not matches:
        raise FileNotFoundError(f"No checkpoint directory found for prefix {prefix}")
    return matches[-1]


def resolve_job_id(exp_info):
    ckpt_dir = resolve_checkpoint_dir(exp_info)
    job_id = os.path.basename(ckpt_dir).rsplit("-", 1)[-1]
    return job_id


def load_model(config_path, ckpt_dir, ckpt_name="last.ckpt"):
    # Fall back to the checkpoint's own conf.yml if the external config is gone
    if not os.path.isfile(config_path):
        fallback = os.path.join(ckpt_dir, "conf.yml")
        if os.path.isfile(fallback):
            config_path = fallback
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
    # Match encoder forward - handle both old (input_proj/Conv1d) and new (input_conv/Conv2d)
    if hasattr(enc, 'input_proj'):
        x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, Fr)  # (B*T, 2, F)
        x = enc.input_proj(x)  # (B*T, d_inner, F)
        x = x.transpose(1, 2)  # (B*T, F, d_inner)
    else:
        x = enc.input_conv(spec_RI)  # (B, d_inner, F, T)
        x = x.permute(0, 3, 2, 1).reshape(B * T, Fr, enc.d_inner)  # (B*T, F, d_inner)
        x = enc.input_norm(x)

    # Use the attention module's built-in return_weights path
    pos_bias = enc.pos_bias * enc._pos_bias_scale()
    _, weights = enc.attn(x, enc.queries, pos_bias, return_weights=True)
    # weights: (B*T, n_heads, K, F)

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
            if hasattr(enc, 'input_proj'):
                x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, Fr)
                x = enc.input_proj(x)
                x = x.transpose(1, 2)  # (B*T, F, d_inner)
            else:
                x = enc.input_conv(spec_RI)
                x = x.permute(0, 3, 2, 1).reshape(B * T, Fr, enc.d_inner)
                x = enc.input_norm(x)
            pos_bias = enc.pos_bias * enc._pos_bias_scale()
            _, weights = enc.attn(x, enc.queries, pos_bias, return_weights=True)
            w = weights.mean(dim=(0, 1))  # (K, F)
            all_weights.append(w.numpy())
    return np.stack(all_weights)


def build_baseline_band_assignment(band_widths, n_freq):
    """Build the fixed TIGER KxF band-assignment matrix."""
    assignment = np.zeros((len(band_widths), n_freq), dtype=np.float32)
    start = 0
    for band_idx, width in enumerate(band_widths):
        end = start + int(width)
        assignment[band_idx, start:end] = 1.0
        start = end
    return assignment


def plot_fixed_vs_adaptive_row(baseline_assignment, seed_attn, band_widths, epochs, output_path,
                               extra_panels=None):
    """Baseline fixed routing vs adaptive SFC seeds (+ optional extra panels) on one input.

    Top row shows raw averaged attention mass.
    Bottom row rescales each query row to [0, 1] and marks the argmax bin,
    which makes the dominant frequency per query directly comparable to the
    hard 0/1 baseline routing.
    """

    def row_max_normalize(matrix):
        denom = np.maximum(matrix.max(axis=1, keepdims=True), 1e-8)
        return matrix / denom

    panels = [("Baseline TIGER\nfixed band routing", baseline_assignment)]
    for idx, attn in enumerate(seed_attn):
        panels.append((f"{SFC_SEEDS[idx]['label']} @ ep{epochs[idx]}", attn))
    if extra_panels:
        panels.extend(extra_panels)

    n_panels = len(panels)
    fig = plt.figure(figsize=(5.5 * n_panels + 1, 10))
    gs = fig.add_gridspec(
        2, n_panels + 1, width_ratios=[1] * n_panels + [0.05], hspace=0.18, wspace=0.18
    )
    axes_top = [fig.add_subplot(gs[0, i]) for i in range(n_panels)]
    axes_bottom = [fig.add_subplot(gs[1, i]) for i in range(n_panels)]
    cax_top = fig.add_subplot(gs[0, n_panels])
    cax_bottom = fig.add_subplot(gs[1, n_panels])

    vmax = max([1.0] + [float(np.max(attn)) for attn in seed_attn])
    cmap = LinearSegmentedColormap.from_list(
        "white_heat",
        ["#ffffff", "#ffe08a", "#ff9f43", "#ef4444", "#7f1d1d"],
        N=256,
    )
    raw_mappable = None
    norm_mappable = None
    for idx, ((title, matrix), ax_top, ax_bottom) in enumerate(
        zip(panels, axes_top, axes_bottom)
    ):
        im = ax_top.imshow(
            matrix,
            aspect="auto",
            cmap=cmap,
            interpolation="nearest",
            origin="lower",
            vmin=0,
            vmax=vmax,
        )
        raw_mappable = im
        matrix_norm = row_max_normalize(matrix)
        im_norm = ax_bottom.imshow(
            matrix_norm,
            aspect="auto",
            cmap=cmap,
            interpolation="nearest",
            origin="lower",
            vmin=0,
            vmax=1.0,
        )
        norm_mappable = im_norm
        cum = 0
        for width in band_widths:
            cum += int(width)
            ax_top.axvline(cum - 0.5, color="cyan", linewidth=0.4, alpha=0.35)
            ax_bottom.axvline(cum - 0.5, color="cyan", linewidth=0.4, alpha=0.35)
        argmax_bins = np.argmax(matrix, axis=1)
        ax_bottom.scatter(
            argmax_bins,
            np.arange(matrix.shape[0]),
            s=9,
            c="#00e5ff",
            marker="o",
            linewidths=0,
            alpha=0.9,
        )
        ax_top.set_title(title, fontsize=11, fontweight="bold")
        ax_bottom.set_xlabel("Frequency bin", fontsize=10)
        if idx == 0:
            ax_top.set_ylabel("Band index (k)\nraw mass", fontsize=10)
            ax_bottom.set_ylabel("Band index (k)\nrow-max normalized", fontsize=10)
        else:
            ax_top.tick_params(labelleft=False)
            ax_bottom.tick_params(labelleft=False)

    cbar_top = fig.colorbar(raw_mappable, cax=cax_top)
    cbar_top.set_label("Raw weight / assignment")
    cbar_bottom = fig.colorbar(norm_mappable, cax=cax_bottom)
    cbar_bottom.set_label("Row-normalized weight")
    fig.suptitle(
        "Fixed TIGER vs Adaptive SFC Attention on the Same Input\n"
        "Top: raw averaged attention. Bottom: per-query normalized attention with dominant-bin markers.",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    fig.subplots_adjust(top=0.89, left=0.055, right=0.96, bottom=0.08)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fixed-vs-adaptive comparison: {output_path}")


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

    # Per-seed statistics over different input samples.
    std_per_seed = np.array([sw.std(axis=0) for sw in all_sample_weights])
    mean_std = std_per_seed.mean(axis=0)  # (K, F)

    # Per-band adaptivity_l2: RMS deviation from the seed's mean attention map.
    adapt_per_seed = []
    for sw in all_sample_weights:
        centered = sw - sw.mean(axis=0, keepdims=True)
        per_sample_band_l2 = np.sqrt((centered ** 2).mean(axis=2))  # (n_samples, K)
        adapt_per_seed.append(per_sample_band_l2.mean(axis=0))
    adapt_per_seed = np.array(adapt_per_seed)  # (seed, K)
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
    ax.set_title(f"Cross-Input Attention Std Across {n_samples} Samples (mean of 3 seeds)\n"
                 "(brighter = more adaptive across different mixtures)",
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
    ax.set_ylabel("Mean adaptivity L2", fontsize=11)
    ax.set_title("Per-Band Adaptivity L2 (mean\u00b1std across 3 seeds)\n"
                 "(higher = this band changes more across different inputs)",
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
            # Match encoder forward: input → cross-attention + FFN
            if hasattr(enc, 'input_proj'):
                x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, Fr)
                x = enc.input_proj(x)
                x = x.transpose(1, 2)  # (B*T, F, d_inner)
            else:
                x = enc.input_conv(spec_RI)
                x = x.permute(0, 3, 2, 1).reshape(B * T, Fr, enc.d_inner)
                x = enc.input_norm(x)
            pos_bias = enc.pos_bias * enc._pos_bias_scale()
            out = enc.attn(x, enc.queries, pos_bias)  # (B*T, K, d_inner)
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
# Chart 3 – Band cosine similarity matrix: Baseline + current SFC seeds
# ---------------------------------------------------------------------------

def plot_chart3_cosine_similarity(baseline_feats, sfc_seed_feats, output_path,
                                   extra_datasets=None):
    """Chart 3: within-sample diversity vs dataset-average prototype similarity."""
    from itertools import combinations

    def cosine_matrix(feat):
        z = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
        return z @ z.T

    def eff_rank(feat):
        _, s, _ = np.linalg.svd(feat, full_matrices=False)
        s_n = s / (s.sum() + 1e-10)
        return float(np.exp(-np.sum(s_n * np.log(s_n + 1e-10))))

    def monotonic_violation(feat):
        """Smoothness metric from _band_smoothness_loss: monotonic violation of
        the cosine-similarity decay profile across band offsets."""
        z = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
        gram = z @ z.T
        K = feat.shape[0]
        profile = np.array([np.diagonal(gram, offset=d).mean() for d in range(1, K)])
        return float(np.maximum(profile[1:] - profile[:-1], 0).mean())

    datasets = [("Baseline", baseline_feats)]
    for seed_info, feats in zip(SFC_SEEDS, sfc_seed_feats):
        datasets.append((seed_info["label"], feats))
    if extra_datasets:
        datasets.extend(extra_datasets)

    n_panels = len(datasets)
    fig, axes = plt.subplots(2, n_panels, figsize=(6.5 * n_panels, 11.8))
    if n_panels == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    top_im = None
    bottom_im = None
    for col_idx, (title, feats) in enumerate(datasets):
        K = feats.shape[1]

        sample_cos = np.stack([cosine_matrix(feat) for feat in feats], axis=0)
        within_cos = sample_cos.mean(axis=0)
        within_adj = np.mean([mat[k, k + 1] for mat in sample_cos for k in range(K - 1)])
        within_all = np.mean(
            [mat[i, j] for mat in sample_cos for i, j in combinations(range(K), 2)]
        )
        # Effective rank of the plotted K×K cosine similarity matrix.
        within_eff = eff_rank(within_cos)
        within_smooth = np.mean([monotonic_violation(feat) for feat in feats])

        proto_feat = feats.mean(axis=0)
        proto_cos = cosine_matrix(proto_feat)
        proto_adj = np.mean([proto_cos[k, k + 1] for k in range(K - 1)])
        proto_all = np.mean([proto_cos[i, j] for i, j in combinations(range(K), 2)])
        proto_eff = eff_rank(proto_cos)
        proto_smooth = monotonic_violation(proto_feat)

        ax = axes[0, col_idx]
        top_im = ax.imshow(
            within_cos,
            aspect="equal",
            cmap="RdBu_r",
            vmin=-0.2,
            vmax=1.0,
            origin="lower",
            interpolation="nearest",
        )
        ax.set_xlabel("Band index", fontsize=11)
        if col_idx == 0:
            ax.set_ylabel("Band index\nwithin-sample mean", fontsize=11)
        ax.set_title(
            f"{title}\nadj={within_adj:.3f} all={within_all:.3f}\nrank={within_eff:.1f}/{K} sm={within_smooth:.4f}",
            fontsize=9.5,
            fontweight="bold",
        )

        ax = axes[1, col_idx]
        bottom_im = ax.imshow(
            proto_cos,
            aspect="equal",
            cmap="RdBu_r",
            vmin=-0.2,
            vmax=1.0,
            origin="lower",
            interpolation="nearest",
        )
        ax.set_xlabel("Band index", fontsize=11)
        if col_idx == 0:
            ax.set_ylabel("Band index\nprototype mean", fontsize=11)
        ax.set_title(
            f"{title}\nadj={proto_adj:.3f} all={proto_all:.3f}\nrank={proto_eff:.1f}/{K} sm={proto_smooth:.4f}",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.subplots_adjust(hspace=0.55, top=0.88, right=0.92)
    fig.colorbar(top_im, ax=axes[0, :].ravel().tolist(), shrink=0.82, pad=0.02, label="Cosine similarity")
    fig.colorbar(bottom_im, ax=axes[1, :].ravel().tolist(), shrink=0.82, pad=0.02, label="Cosine similarity")
    fig.suptitle(
        "Band Feature Diversity: Within-Sample vs Dataset-Average Similarity\n"
        "Top: training-time collapse objective. Bottom: prototype similarity after averaging across samples.\n"
        "sm = monotonic violation of cosine-similarity decay (lower = smoother).",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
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


def parse_val_loss_from_jobs(log_dir, job_ids):
    """Merge val loss data across chained SLURM jobs."""
    merged = {}
    for job_id in job_ids:
        log_path = os.path.join(log_dir, f"train.{job_id}.log")
        if os.path.isfile(log_path):
            ep, loss = parse_val_loss_from_log(log_path)
            for e, l in zip(ep, loss):
                merged[int(e)] = l
    if not merged:
        return np.array([]), np.array([])
    epochs = sorted(merged.keys())
    return np.array(epochs), np.array([merged[e] for e in epochs])


def plot_chart4_val_loss_trajectory(output_path):
    """Chart 4: val loss over epochs for baseline, AdapTIGER-reg, AdapTIGER-clean."""
    LOG_DIR = os.path.join(ROOT, "logs")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # --- Left: Val loss over epochs ---
    ax = axes[0]

    # Baseline-3s
    bl_ep, bl_loss = parse_val_loss_from_log(os.path.join(LOG_DIR, "train.197127.log"))
    ax.plot(bl_ep, -bl_loss, "k-", linewidth=2.5, label="Baseline (821K)", alpha=0.9)

    # AdapTIGER-reg seeds - merge logs across chained jobs
    for seed, color in zip(SFC_SEEDS, SEED_COLORS):
        job_ids = seed.get("log_jobs", [resolve_job_id(seed)])
        ep, loss = parse_val_loss_from_jobs(LOG_DIR, job_ids)
        if len(ep) > 0:
            ax.plot(ep, -loss, color=color, linewidth=1.8, alpha=0.85, label=seed["label"])

    # AdapTIGER-clean seeds - merge logs across chained jobs
    clean_colors = ["#7C3AED", "#9F5AFF", "#B97CFF"]
    for clean_seed, color in zip(CLEAN_SEEDS, clean_colors):
        job_ids = clean_seed.get("log_jobs", [resolve_job_id(clean_seed)])
        ep, loss = parse_val_loss_from_jobs(LOG_DIR, job_ids)
        if len(ep) > 0:
            ax.plot(ep, -loss, color=color, linewidth=1.8, alpha=0.85,
                    linestyle="--", label=clean_seed["label"])

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Val SI-SDRi (higher = better)", fontsize=12)
    ax.set_title("Validation Loss Trajectory\n(negated: higher = better separation)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    # --- Right: Epoch-matched gap to baseline ---
    ax = axes[1]

    # AdapTIGER-reg mean gap
    sfc_all_losses = []
    for seed in SFC_SEEDS:
        job_ids = seed.get("log_jobs", [resolve_job_id(seed)])
        ep, loss = parse_val_loss_from_jobs(LOG_DIR, job_ids)
        if len(ep) > 0:
            sfc_all_losses.append((ep, loss))
    if sfc_all_losses:
        max_ep_sfc = min(len(bl_ep), min(len(ep) for ep, _ in sfc_all_losses))
        sfc_losses = np.array([loss[:max_ep_sfc] for _, loss in sfc_all_losses])
        sfc_mean = np.mean(sfc_losses, axis=0)
        sfc_std = np.std(sfc_losses, axis=0)
        bl_matched_sfc = bl_loss[:max_ep_sfc]
        gap_sfc = sfc_mean - bl_matched_sfc
        ep_range_sfc = bl_ep[:max_ep_sfc]

        ax.plot(ep_range_sfc, gap_sfc, color=SFC_PRIMARY_COLOR, linewidth=2.5,
                label="AdapTIGER-reg mean gap", alpha=0.9)
        ax.fill_between(ep_range_sfc, gap_sfc - sfc_std, gap_sfc + sfc_std,
                        color=SFC_PRIMARY_COLOR, alpha=0.15)

    # AdapTIGER-clean mean gap
    clean_all_losses = []
    for clean_seed in CLEAN_SEEDS:
        job_ids = clean_seed.get("log_jobs", [resolve_job_id(clean_seed)])
        ep, loss = parse_val_loss_from_jobs(LOG_DIR, job_ids)
        if len(ep) > 0:
            clean_all_losses.append((ep, loss))
    if clean_all_losses:
        max_ep_clean = min(len(bl_ep), min(len(ep) for ep, _ in clean_all_losses))
        clean_losses = np.array([loss[:max_ep_clean] for _, loss in clean_all_losses])
        clean_mean = np.mean(clean_losses, axis=0)
        clean_std = np.std(clean_losses, axis=0)
        bl_matched_clean = bl_loss[:max_ep_clean]
        gap_clean = clean_mean - bl_matched_clean
        ep_range_clean = bl_ep[:max_ep_clean]

        ax.plot(ep_range_clean, gap_clean, color=CLEAN_COLOR, linewidth=2.5,
                label="AdapTIGER-clean mean gap", linestyle="--", alpha=0.9)
        ax.fill_between(ep_range_clean, gap_clean - clean_std, gap_clean + clean_std,
                        color=CLEAN_COLOR, alpha=0.15)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="-")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Gap (dB, 0 = matches baseline)", fontsize=12)
    ax.set_title("Gap to Baseline Over Training\n(0 = matched, positive = behind)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Training Dynamics: AdapTIGER vs Baseline",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart 4: {output_path}")


# ---------------------------------------------------------------------------
# Chart 5 – Attention-weight spectrogram (SFC Paper Fig.5 style)
# ---------------------------------------------------------------------------

def compute_per_frame_attention(model, audio):
    """Compute per-frame attention-weight spectrogram and log-magnitude spectrogram.

    Returns:
        attn_spec: (T, F) attention weights averaged over heads and bands
        log_mag: (F, T) log-magnitude spectrogram of input
        per_head: (T, H, K, F) full per-frame attention weights
    """
    enc = model.sfc_encoder
    with torch.no_grad():
        spec_RI = audio_to_spec_RI(model, audio)
        B, _, Fr, T = spec_RI.shape

        # Log-magnitude spectrogram
        magnitude = torch.sqrt(spec_RI[:, 0] ** 2 + spec_RI[:, 1] ** 2)
        log_mag = torch.log10(magnitude.squeeze(0) + 1e-8)  # (F, T)

        # Attention weights per frame
        if hasattr(enc, 'input_proj'):
            x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, Fr)
            x = enc.input_proj(x)
            x = x.transpose(1, 2)  # (B*T, F, d_inner)
        else:
            x = enc.input_conv(spec_RI)
            x = x.permute(0, 3, 2, 1).reshape(B * T, Fr, enc.d_inner)
            x = enc.input_norm(x)
        pos_bias = enc.pos_bias * enc._pos_bias_scale()
        _, weights = enc.attn(x, enc.queries, pos_bias, return_weights=True)
        # weights: (B*T, H, K, F)

        # Reshape to (T, H, K, F) since B=1
        weights = weights.view(T, enc.attn.n_heads, -1, Fr)

        # Attention spectrogram: average over heads and bands -> (T, F)
        attn_spec = weights.mean(dim=(1, 2))

    return attn_spec.numpy(), log_mag.numpy(), weights.numpy()


def plot_chart5_attention_spectrogram(models, test_dir, epochs, output_path):
    """Chart 5: log-magnitude spectrogram vs attention-weight spectrogram.

    Replicates SFC Paper Fig.5.  If the model is truly input-adaptive, the
    attention spectrogram should mirror the input's harmonic/spectral structure.
    """
    sample_indices = [0, 5, 15]
    n_samples = len(sample_indices)

    fig, axes = plt.subplots(2, n_samples, figsize=(7 * n_samples, 10))

    for col, sample_idx in enumerate(sample_indices):
        wav, sr = get_test_audio(test_dir, idx=sample_idx)

        # Compute for all seeds and average
        all_attn_spec = []
        log_mag = None
        for model in models:
            attn_spec_i, log_mag_i, _ = compute_per_frame_attention(model, wav)
            all_attn_spec.append(attn_spec_i)
            if log_mag is None:
                log_mag = log_mag_i

        mean_attn_spec = np.mean(all_attn_spec, axis=0)  # (T, F)

        # Top: Log-magnitude spectrogram
        ax = axes[0, col]
        ax.imshow(log_mag, aspect="auto", origin="lower", cmap="viridis",
                  interpolation="nearest")
        ax.set_title(f"Sample {sample_idx}: Log-Magnitude Spectrogram\n"
                     "(input ground truth)", fontsize=11, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Frequency bin", fontsize=11)
        ax.set_xlabel("")

        # Bottom: Log-attention-weight spectrogram (T,F) -> transpose to (F,T)
        ax = axes[1, col]
        log_attn = np.log10(mean_attn_spec.T + 1e-8)
        ax.imshow(log_attn, aspect="auto", origin="lower", cmap="viridis",
                  interpolation="nearest")
        ax.set_title(f"Sample {sample_idx}: Log-Attention-Weight Spectrogram\n"
                     "(good: mirrors harmonics above = truly adaptive)",
                     fontsize=11, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Frequency bin", fontsize=11)
        ax.set_xlabel("Time frame", fontsize=11)

    epoch_str = ", ".join(f"{SFC_SEEDS[i]['label']}@ep{epochs[i]}" for i in range(len(epochs)))
    fig.suptitle(
        "AdapTIGER: Does Attention Track Input Frequency Structure?\n"
        "Good (truly adaptive): bottom mirrors top's harmonics & onsets.  "
        "Bad (diverse by regularization only): bottom appears random/noisy.\n"
        f"(mean of 3 seeds: {epoch_str})",
        fontsize=13, fontweight="bold", y=1.05,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart 5: {output_path}")


# ---------------------------------------------------------------------------
# Chart 6 – Per-head positional bias (SFC Paper Fig.4 style)
# ---------------------------------------------------------------------------

def plot_chart6_per_head_bias(models, band_widths, epochs, output_path):
    """Chart 6: Default vs learned per-head positional bias with softmax.

    Replicates SFC Paper Fig.4.  Good behavior: learned biases are peakier
    than default, indicating the model learns to specialize frequency regions.
    """
    n_heads = models[0].sfc_encoder.attn.n_heads
    n_freq = models[0].sfc_encoder.n_freq
    n_bands = models[0].sfc_encoder.n_bands

    # Recompute default bias from initialization formula (sfc.py:build_position_bias)
    bias = torch.zeros(1, 1, n_bands, n_freq)
    start = 0
    for k in range(n_bands):
        w = int(band_widths[k])
        end = start + w
        center = (start + end) / 2.0
        half_bw = w / 2.0 + 1.0
        f = torch.arange(n_freq, dtype=torch.float32)
        inside = (f >= start) & (f < end)
        left = f < start
        right = f >= end
        bias[0, 0, k, inside] = -(f[inside] - center).abs() / half_bw
        bias[0, 0, k, left] = f[left] - start
        bias[0, 0, k, right] = (end - 1) - f[right]
        start = end
    bias = -torch.log1p(bias.abs())
    default_softmax = torch.softmax(bias[0, 0], dim=-1).numpy()  # (K, F)

    # Collect learned biases from all seeds, average per head
    all_biases = []
    for model in models:
        pb = model.sfc_encoder.pos_bias.detach()  # (1, H, K, F)
        all_biases.append(pb.squeeze(0).numpy())  # (H, K, F)
    mean_biases = np.mean(all_biases, axis=0)  # (H, K, F)

    # Apply softmax per head (SFC paper convention)
    learned_softmax = []
    for h in range(n_heads):
        pb_h = torch.tensor(mean_biases[h])
        learned_softmax.append(torch.softmax(pb_h, dim=-1).numpy())

    n_cols = 1 + n_heads
    fig, axes = plt.subplots(1, n_cols, figsize=(8 * n_cols, 6))

    # Default bias
    im = axes[0].imshow(default_softmax, aspect="auto", origin="lower",
                        cmap="viridis", interpolation="nearest")
    axes[0].set_title("Default Position Bias (softmax)\n"
                      "smooth log-compressed curve (before training)",
                      fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Key index (frequency bin)", fontsize=10)
    axes[0].set_ylabel("Query index (band)", fontsize=10)

    # Learned per-head biases
    for h in range(n_heads):
        ax = axes[1 + h]
        im = ax.imshow(learned_softmax[h], aspect="auto", origin="lower",
                       cmap="viridis", interpolation="nearest")
        ax.set_title(f"Learned Head {h} (softmax, mean 3 seeds)\n"
                     "good: peakier than default = head specializes",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Key index (frequency bin)", fontsize=10)
        if h == 0:
            ax.set_ylabel("Query index (band)", fontsize=10)

    plt.colorbar(im, ax=axes.tolist(), shrink=0.8, pad=0.06, fraction=0.03,
                 label="Softmax probability")

    epoch_str = ", ".join(f"{SFC_SEEDS[i]['label']}@ep{epochs[i]}" for i in range(len(epochs)))
    fig.suptitle(
        "AdapTIGER: Per-Head Positional Bias (SFC Paper Fig.4 Style)\n"
        "Good: learned biases peakier than default = heads specialize in different freq regions.  "
        "Bad: identical to default = no specialization.\n"
        f"({epoch_str})",
        fontsize=13, fontweight="bold", y=1.08,
    )
    fig.subplots_adjust(right=0.88)
    plt.tight_layout(rect=[0, 0, 0.88, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart 6: {output_path}")


# ---------------------------------------------------------------------------
# Chart 7 – Multi-sample attention difference (input-adaptivity proof)
# ---------------------------------------------------------------------------

def plot_chart7_attention_difference(models, test_dir, epochs, output_path):
    """Chart 7: Attention difference between two different inputs.

    If truly adaptive, the difference map should be large where inputs differ
    spectrally, and near-zero where they share similar frequency content.
    """
    pairs = [(0, 5), (0, 15)]

    fig, axes = plt.subplots(3, len(pairs), figsize=(9 * len(pairs), 14))

    for col, (idx_a, idx_b) in enumerate(pairs):
        wav_a, _ = get_test_audio(test_dir, idx=idx_a)
        wav_b, _ = get_test_audio(test_dir, idx=idx_b)

        # Compute per-frame attention for both inputs, averaged across seeds
        attn_a_list, attn_b_list = [], []
        log_mag_a, log_mag_b = None, None
        for model in models:
            a_spec, a_mag, _ = compute_per_frame_attention(model, wav_a)
            b_spec, b_mag, _ = compute_per_frame_attention(model, wav_b)
            attn_a_list.append(a_spec)
            attn_b_list.append(b_spec)
            if log_mag_a is None:
                log_mag_a, log_mag_b = a_mag, b_mag

        mean_a = np.mean(attn_a_list, axis=0)  # (T, F)
        mean_b = np.mean(attn_b_list, axis=0)  # (T, F)

        # Truncate to common length
        min_t = min(mean_a.shape[0], mean_b.shape[0])
        mean_a, mean_b = mean_a[:min_t], mean_b[:min_t]
        log_mag_a_t = log_mag_a[:, :min_t]
        log_mag_b_t = log_mag_b[:, :min_t]

        # Top: Log-mag spectrogram of input A
        ax = axes[0, col]
        ax.imshow(log_mag_a_t, aspect="auto", origin="lower", cmap="viridis",
                  interpolation="nearest")
        ax.set_title(f"Sample {idx_a}: Log-Magnitude Spectrogram",
                     fontsize=11, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Frequency bin", fontsize=11)

        # Middle: Log-mag spectrogram of input B
        ax = axes[1, col]
        ax.imshow(log_mag_b_t, aspect="auto", origin="lower", cmap="viridis",
                  interpolation="nearest")
        ax.set_title(f"Sample {idx_b}: Log-Magnitude Spectrogram",
                     fontsize=11, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Frequency bin", fontsize=11)

        # Bottom: Absolute attention difference
        ax = axes[2, col]
        diff = np.abs(mean_a - mean_b).T  # (F, T)
        im = ax.imshow(diff, aspect="auto", origin="lower", cmap="hot",
                       interpolation="nearest")
        ax.set_title(f"|Attn(sample {idx_a}) - Attn(sample {idx_b})|\n"
                     "(good: large where inputs differ spectrally = adaptive)",
                     fontsize=11, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Frequency bin", fontsize=11)
        ax.set_xlabel("Time frame", fontsize=11)
        plt.colorbar(im, ax=ax, shrink=0.8, label="|Attention difference|")

    epoch_str = ", ".join(f"{SFC_SEEDS[i]['label']}@ep{epochs[i]}" for i in range(len(epochs)))
    fig.suptitle(
        "AdapTIGER: Attention Adapts to Different Inputs\n"
        "Good (truly adaptive): difference map is large where inputs have different spectral content.  "
        "Bad (static): difference map is near-zero everywhere.\n"
        f"(mean of 3 seeds: {epoch_str})",
        fontsize=13, fontweight="bold", y=1.04,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart 7: {output_path}")


def main():
    # Load all 3 seed models
    models, epochs = [], []
    for seed_info in SFC_SEEDS:
        ckpt_dir = resolve_checkpoint_dir(seed_info)
        config = os.path.join(ROOT, "configs", seed_info["config"])
        print(f"Loading {seed_info['label']} from {os.path.basename(ckpt_dir)}...")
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

    print("Generating fixed-vs-adaptive row...")
    baseline_assignment = build_baseline_band_assignment(band_widths, all_attn.shape[-1])
    # Load clean models for extra panels
    clean_extra_panels = []
    for clean_seed in CLEAN_SEEDS:
        clean_ckpt_dir = resolve_checkpoint_dir(clean_seed)
        clean_config = os.path.join(ROOT, "configs", clean_seed["config"])
        for ckpt_name in ["best_model.pth", "last.ckpt"]:
            if os.path.isfile(os.path.join(clean_ckpt_dir, ckpt_name)):
                print(f"  Loading {clean_seed['label']} for fixed-vs-adaptive...")
                clean_model, _, _ = load_model(clean_config, clean_ckpt_dir, ckpt_name)
                clean_attn, _ = compute_attention_weights(clean_model, audio)
                clean_extra_panels.append((clean_seed["label"], clean_attn))
                break
    plot_fixed_vs_adaptive_row(
        baseline_assignment, list(all_attn), band_widths, epochs,
        os.path.join(OUTPUT_DIR, "sfc_fixed_vs_adaptive_row.png"),
        extra_panels=clean_extra_panels,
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

    # Chart 3: Band cosine similarity (baseline + all current SFC seeds + clean)
    print("Computing band features for collapse analysis (20 samples each)...")
    sfc_seed_feats = []
    for i, model in enumerate(models):
        print(f"  {SFC_SEEDS[i]['label']}...")
        sfc_seed_feats.append(compute_band_features(model, TEST_DIR, n_samples=20))
    print("  baseline...")
    baseline_feats = compute_baseline_band_features(TEST_DIR, n_samples=20)

    # Load all clean AdapTIGER seeds if checkpoints exist
    extra_datasets = []
    for clean_seed in CLEAN_SEEDS:
        clean_ckpt_dir = resolve_checkpoint_dir(clean_seed)
        clean_config = os.path.join(ROOT, "configs", clean_seed["config"])
        for ckpt_name in ["best_model.pth", "last.ckpt"]:
            if os.path.isfile(os.path.join(clean_ckpt_dir, ckpt_name)):
                print(f"  {clean_seed['label']} ({ckpt_name})...")
                clean_model, _, _ = load_model(clean_config, clean_ckpt_dir, ckpt_name)
                clean_feats = compute_band_features(clean_model, TEST_DIR, n_samples=20)
                extra_datasets.append((clean_seed["label"], clean_feats))
                break

    print("Generating Chart 3: Band cosine similarity...")
    plot_chart3_cosine_similarity(
        baseline_feats, sfc_seed_feats,
        os.path.join(OUTPUT_DIR, "sfc_band_cosine_similarity.png"),
        extra_datasets=extra_datasets,
    )

    # Chart 4: Val loss trajectory
    print("Generating Chart 4: Val loss trajectory...")
    plot_chart4_val_loss_trajectory(
        os.path.join(OUTPUT_DIR, "sfc_val_loss_trajectory.png"),
    )

    # Chart 5: Attention-weight spectrogram (SFC Paper Fig.5 style)
    print("Generating Chart 5: Attention-weight spectrogram (SFC Fig.5 style)...")
    plot_chart5_attention_spectrogram(
        models, TEST_DIR, epochs,
        os.path.join(OUTPUT_DIR, "sfc_attention_spectrogram.png"),
    )

    # Chart 6: Per-head positional bias (SFC Paper Fig.4 style)
    print("Generating Chart 6: Per-head positional bias...")
    plot_chart6_per_head_bias(
        models, band_widths, epochs,
        os.path.join(OUTPUT_DIR, "sfc_per_head_bias.png"),
    )

    # Chart 7: Multi-sample attention difference (input-adaptivity proof)
    print("Generating Chart 7: Attention difference between inputs...")
    plot_chart7_attention_difference(
        models, TEST_DIR, epochs,
        os.path.join(OUTPUT_DIR, "sfc_attention_difference.png"),
    )

    # Regenerate paper figures
    print("\nRegenerating paper figures...")
    import subprocess
    subprocess.run(
        [sys.executable, os.path.join(ROOT, "paper_figures", "generate_paper_figures.py")],
        cwd=ROOT,
    )

    print("Done!")


if __name__ == "__main__":
    main()
