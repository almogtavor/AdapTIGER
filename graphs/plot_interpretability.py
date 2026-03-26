#!/usr/bin/env python3
"""Generate TIGER interpretability charts without touching training code.

The goal is to understand two things:
1. What the adaptive boundary path actually did over training.
2. Which band-specific heads look redundant enough to share for efficiency
   without paying a big sensitivity cost.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path so `look2hear` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import contextlib
import csv
import io
import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import yaml
from matplotlib.colors import TwoSlopeNorm

from look2hear.models.tiger import TIGER


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_EXP = ROOT / "Experiments/checkpoint/TIGER-Baseline-25s-181055"
DEFAULT_ADAPTIVE_EXP = ROOT / "Experiments/checkpoint/TIGER-Adaptive-Tau07-187061"
DEFAULT_BANDMIX_EXP = ROOT / "Experiments/checkpoint/TIGER-BandMix-181945"
DEFAULT_BOUNDARY_WIDTHS_CSV = ROOT / "orange_adaptive_boundaries_widths.csv"
DEFAULT_BOUNDARY_LAST_CSV = ROOT / "orange_adaptive_boundaries_last_checkpoint.csv"
DEFAULT_OUTPUT_DIR = ROOT / "analysis_outputs" / "tiger_interpretability"

WIDTH_COLORS = {
    1: "#1f77b4",
    4: "#ff7f0e",
    10: "#2ca02c",
    20: "#d62728",
}
WIDTH_MARKERS = {
    1: "o",
    4: "s",
    10: "^",
    20: "D",
}


@dataclass(frozen=True)
class RunSpec:
    name: str
    exp_dir: Path
    color: str


def load_yaml(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def strip_lightning_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("audio_model."):
            cleaned[key[len("audio_model.") :]] = value
        elif key.startswith("model."):
            cleaned[key[len("model.") :]] = value
        else:
            cleaned[key] = value
    return cleaned


def resolve_checkpoint(exp_dir: Path) -> Path:
    """Pick the best checkpoint if tracked, otherwise fall back to last/epoch."""
    best_json = exp_dir / "best_k_models.json"
    if best_json.exists():
        with best_json.open("r") as f:
            best_k = json.load(f)
        if best_k:
            best_path = min(best_k.items(), key=lambda kv: kv[1])[0]
            best_path = Path(best_path)
            if best_path.exists():
                return best_path
            alt = exp_dir / best_path.name
            if alt.exists():
                return alt

    last_ckpt = exp_dir / "last.ckpt"
    if last_ckpt.exists():
        return last_ckpt

    epoch_ckpts = sorted(exp_dir.glob("epoch=*.ckpt"))
    if epoch_ckpts:
        return epoch_ckpts[-1]

    raise FileNotFoundError(f"No checkpoint found in {exp_dir}")


def load_model(exp_dir: Path) -> Tuple[TIGER, dict, Path]:
    conf = load_yaml(exp_dir / "conf.yml")
    ckpt_path = resolve_checkpoint(exp_dir)

    with contextlib.redirect_stdout(io.StringIO()):
        model = TIGER(
            sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
            **conf["audionet"]["audionet_config"],
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(strip_lightning_prefix(state), strict=False)
    model.eval()
    return model, conf, ckpt_path


def read_manifest_entries(json_path: Path) -> List[Tuple[str, int]]:
    with json_path.open("r") as f:
        return json.load(f)


def load_mixture_waveform(path: str) -> torch.Tensor:
    mix, _ = sf.read(path, dtype="float32")
    if mix.ndim > 1:
        mix = mix.mean(axis=-1)
    return torch.from_numpy(np.asarray(mix, dtype=np.float32)).unsqueeze(0)


def select_probe_indices(length: int, count: int) -> List[int]:
    count = max(1, min(count, length))
    if count == 1:
        return [0]
    return np.linspace(0, length - 1, num=count, dtype=int).tolist()


def contiguous_same_width_pairs(widths: Sequence[int]) -> List[dict]:
    """Only compare adjacent bands inside contiguous same-width groups."""
    pairs: List[dict] = []
    start = 0
    n = len(widths)
    while start < n:
        width = widths[start]
        end = start + 1
        while end < n and widths[end] == width:
            end += 1

        if end - start >= 2:
            for i in range(start, end - 1):
                pairs.append(
                    {
                        "i": i,
                        "j": i + 1,
                        "width": width,
                        "group_start": start,
                        "group_end": end - 1,
                    }
                )
        start = end
    return pairs


def capture_band_inputs(model: TIGER, waveform: torch.Tensor) -> Dict[str, Dict[int, torch.Tensor]]:
    """Run a single forward pass and capture per-band BN/mask inputs."""
    captured: Dict[str, Dict[int, torch.Tensor]] = {
        "bn_in": {},
        "mask_in": {},
    }
    handles = []

    def make_pre_hook(store, idx):
        def hook(module, inputs):
            store[idx] = inputs[0].detach().cpu()

        return hook

    for idx, module in enumerate(model.BN):
        handles.append(module.register_forward_pre_hook(make_pre_hook(captured["bn_in"], idx)))
    for idx, module in enumerate(model.mask):
        handles.append(module.register_forward_pre_hook(make_pre_hook(captured["mask_in"], idx)))

    with torch.no_grad():
        _ = model(waveform)

    for handle in handles:
        handle.remove()

    return captured


def relative_change(ref: torch.Tensor, alt: torch.Tensor, eps: float = 1e-8) -> float:
    ref_flat = ref.reshape(-1).float()
    alt_flat = alt.reshape(-1).float()
    denom = torch.linalg.vector_norm(ref_flat).clamp_min(eps)
    return float(torch.linalg.vector_norm(alt_flat - ref_flat) / denom)


def module_param_count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def pair_swap_delta(
    modules: torch.nn.ModuleList,
    signals: Dict[int, torch.Tensor],
    pair: dict,
) -> float:
    i = pair["i"]
    j = pair["j"]
    x_i = signals[i]
    x_j = signals[j]

    with torch.no_grad():
        ref_i = modules[i](x_i)
        alt_i = modules[j](x_i)
        ref_j = modules[j](x_j)
        alt_j = modules[i](x_j)

    delta_i = relative_change(ref_i, alt_i)
    delta_j = relative_change(ref_j, alt_j)
    return 0.5 * (delta_i + delta_j)


def measure_model(
    model: TIGER,
    probe_waveforms: Sequence[torch.Tensor],
    pair_specs: Sequence[dict],
) -> Dict[Tuple[int, int], dict]:
    """Measure BN and mask swap sensitivity for one model."""
    bn_metrics: Dict[Tuple[int, int], List[float]] = {
        (pair["i"], pair["j"]): [] for pair in pair_specs
    }
    mask_metrics: Dict[Tuple[int, int], List[float]] = {
        (pair["i"], pair["j"]): [] for pair in pair_specs
    }

    for waveform in probe_waveforms:
        captured = capture_band_inputs(model, waveform)
        for pair in pair_specs:
            key = (pair["i"], pair["j"])
            bn_metrics[key].append(pair_swap_delta(model.BN, captured["bn_in"], pair))
            mask_metrics[key].append(pair_swap_delta(model.mask, captured["mask_in"], pair))

    results: Dict[Tuple[int, int], dict] = {}
    for pair in pair_specs:
        key = (pair["i"], pair["j"])
        results[key] = {
            "i": pair["i"],
            "j": pair["j"],
            "width": pair["width"],
            "group_start": pair["group_start"],
            "group_end": pair["group_end"],
            "bn_delta": float(np.mean(bn_metrics[key])),
            "mask_delta": float(np.mean(mask_metrics[key])),
            "head_params_bn": module_param_count(model.BN[pair["i"]]),
            "head_params_mask": module_param_count(model.mask[pair["i"]]),
        }
    return results


def parse_boundary_widths(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with csv_path.open("r") as f:
        rows = list(csv.DictReader(f))
    epochs = np.asarray([int(r["epoch"]) for r in rows], dtype=int)
    widths = np.asarray(
        [[float(v) for k, v in r.items() if k.startswith("band_")] for r in rows],
        dtype=float,
    )
    return epochs, widths


def parse_boundary_last(csv_path: Path) -> List[dict]:
    with csv_path.open("r") as f:
        return list(csv.DictReader(f))


def plot_boundary_evolution(csv_path: Path, out_path: Path) -> None:
    epochs, widths = parse_boundary_widths(csv_path)
    init_widths = np.asarray([1] * 40 + [4] * 10 + [10] * 8 + [20] * 8 + [1], dtype=float)
    drift = np.abs(widths - init_widths[None, :])
    mean_drift = drift.mean(axis=1)
    max_drift = drift.max(axis=1)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(18, 9),
        gridspec_kw={"height_ratios": [3, 1]},
        constrained_layout=True,
    )

    im = ax1.imshow(
        widths,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
    )
    ax1.set_title("Adaptive boundary widths over training")
    ax1.set_ylabel("Epoch")
    ax1.set_xlabel("Band index")
    ax1.set_yticks(np.linspace(0, len(epochs) - 1, num=min(10, len(epochs))).astype(int))
    ax1.set_yticklabels([int(epochs[i]) for i in ax1.get_yticks().astype(int)])
    for boundary in [39.5, 49.5, 57.5, 65.5]:
        ax1.axvline(boundary, color="white", alpha=0.35, linewidth=1.0)
    cbar = fig.colorbar(im, ax=ax1, pad=0.01)
    cbar.set_label("Width (STFT bins)")

    ax2.plot(epochs, mean_drift, color="#d62728", linewidth=2.0, label="Mean |delta|")
    ax2.plot(epochs, max_drift, color="#1f77b4", linewidth=1.8, label="Max |delta|")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Drift")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right")
    ax2.set_title("How far learned widths drifted from the original split")

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_final_boundaries(last_csv: Path, out_path: Path) -> None:
    rows = parse_boundary_last(last_csv)
    band_ids = np.arange(len(rows))
    initial_widths = np.asarray([float(r["initial_width"]) for r in rows], dtype=float)
    learned_widths = np.asarray([float(r["learned_width"]) for r in rows], dtype=float)
    initial_bounds = np.asarray([float(r["initial_lo"]) for r in rows] + [float(rows[-1]["initial_hi"])])
    learned_bounds = np.asarray([float(r["learned_lo"]) for r in rows] + [float(rows[-1]["learned_hi"])])

    mean_abs_shift = np.mean(np.abs(learned_widths - initial_widths))
    max_abs_shift = np.max(np.abs(learned_widths - initial_widths))

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(18, 9),
        gridspec_kw={"height_ratios": [2.0, 1.2]},
        constrained_layout=True,
    )

    ax1.bar(
        band_ids - 0.2,
        initial_widths,
        width=0.4,
        color="#c7c7c7",
        edgecolor="#666666",
        label="Original width",
    )
    ax1.bar(
        band_ids + 0.2,
        learned_widths,
        width=0.4,
        color="#ff7f0e",
        alpha=0.9,
        label="Learned width",
    )
    ax1.set_title("Final learned widths vs. the handcrafted split")
    ax1.set_ylabel("Width (STFT bins)")
    ax1.set_xlim(-1, len(rows))
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right")
    for boundary in [39.5, 49.5, 57.5, 65.5]:
        ax1.axvline(boundary, color="#999999", alpha=0.25, linewidth=1.0)

    for y_val, bounds, color, label in [
        (0.0, initial_bounds, "#7f7f7f", "Original split"),
        (1.0, learned_bounds, "#ff7f0e", "Checkpoint split"),
    ]:
        for idx in range(len(rows)):
            ax2.hlines(y=y_val, xmin=bounds[idx], xmax=bounds[idx + 1], color=color, linewidth=6, alpha=0.95)
        ax2.plot(bounds, np.full_like(bounds, y_val), "|", color=color, markersize=18, label=label)

    ax2.set_xlim(0, float(rows[-1]["learned_hi"]))
    ax2.set_ylim(-0.5, 1.5)
    ax2.set_yticks([0.0, 1.0])
    ax2.set_yticklabels(["Original", "Learned"])
    ax2.set_xlabel("STFT frequency bin")
    ax2.set_title(
        f"Boundary positions at convergence  mean |delta|={mean_abs_shift:.4f}, max |delta|={max_abs_shift:.4f}"
    )
    ax2.grid(True, axis="x", alpha=0.2)
    ax2.legend(loc="upper left")

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def format_pair_label(pair: dict) -> str:
    if "pair" in pair:
        return str(pair["pair"])
    return f"{pair['i']}-{pair['j']}"


def slugify_name(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def annotate_top_points(ax, rows: Sequence[dict], x_key: str, y_key: str, n: int = 5) -> None:
    """Label a few points with the best efficiency/low-sensitivity tradeoff."""
    # Prefer low sensitivity and large parameter savings.
    ordered = sorted(rows, key=lambda r: (r[y_key], -r[x_key]))[:n]
    for row in ordered:
        ax.annotate(
            format_pair_label(row),
            (row[x_key], row[y_key]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )


def build_swap_summary(
    reference_rows: Dict[Tuple[int, int], dict],
    comparison_rows: Dict[Tuple[int, int], dict],
    pair_specs: Sequence[dict],
    reference_name: str,
    comparison_name: str,
) -> List[dict]:
    summary = []
    for pair in pair_specs:
        key = (pair["i"], pair["j"])
        base = reference_rows[key]
        comp = comparison_rows[key]
        row = {
            "pair": format_pair_label(pair),
            "band_i": pair["i"],
            "band_j": pair["j"],
            "width": pair["width"],
            "group_start": pair["group_start"],
            "group_end": pair["group_end"],
            "reference_run": reference_name,
            "comparison_run": comparison_name,
            "head_params_bn": comp["head_params_bn"],
            "head_params_mask": comp["head_params_mask"],
            "reference_bn_delta": base["bn_delta"],
            "comparison_bn_delta": comp["bn_delta"],
            "reference_mask_delta": base["mask_delta"],
            "comparison_mask_delta": comp["mask_delta"],
        }
        row["bn_ratio"] = row["comparison_bn_delta"] / max(row["reference_bn_delta"], 1e-8)
        row["mask_ratio"] = row["comparison_mask_delta"] / max(row["reference_mask_delta"], 1e-8)
        row["bn_delta_diff"] = row["reference_bn_delta"] - row["comparison_bn_delta"]
        row["mask_delta_diff"] = row["reference_mask_delta"] - row["comparison_mask_delta"]
        summary.append(row)
    return summary


def save_swap_summary(summary: Sequence[dict], out_path: Path) -> None:
    fieldnames = [
        "pair",
        "band_i",
        "band_j",
        "width",
        "group_start",
        "group_end",
        "reference_run",
        "comparison_run",
        "head_params_bn",
        "head_params_mask",
        "reference_bn_delta",
        "comparison_bn_delta",
        "bn_ratio",
        "bn_delta_diff",
        "reference_mask_delta",
        "comparison_mask_delta",
        "mask_ratio",
        "mask_delta_diff",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary:
            writer.writerow(row)


def load_swap_summary(out_path: Path) -> List[dict]:
    rows: List[dict] = []
    with out_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "pair": row["pair"],
                    "band_i": int(row["band_i"]),
                    "band_j": int(row["band_j"]),
                    "width": int(row["width"]),
                    "group_start": int(row["group_start"]),
                    "group_end": int(row["group_end"]),
                    "reference_run": row["reference_run"],
                    "comparison_run": row["comparison_run"],
                    "head_params_bn": int(row["head_params_bn"]),
                    "head_params_mask": int(row["head_params_mask"]),
                    "reference_bn_delta": float(row["reference_bn_delta"]),
                    "comparison_bn_delta": float(row["comparison_bn_delta"]),
                    "bn_ratio": float(row["bn_ratio"]),
                    "bn_delta_diff": float(row["bn_delta_diff"]),
                    "reference_mask_delta": float(row["reference_mask_delta"]),
                    "comparison_mask_delta": float(row["comparison_mask_delta"]),
                    "mask_ratio": float(row["mask_ratio"]),
                    "mask_delta_diff": float(row["mask_delta_diff"]),
                }
            )
    return rows


def plot_swap_dashboard(
    summary: Sequence[dict],
    out_path: Path,
    reference_name: str,
    comparison_name: str,
) -> None:
    color_order = [1, 4, 10, 20]
    fig, axes = plt.subplots(2, 2, figsize=(18, 13.5), constrained_layout=True)
    ax_bn_cmp, ax_mask_cmp, ax_bn_front, ax_mask_front = axes.flatten()

    def plot_compare(ax, title: str, base_key: str, adap_key: str) -> None:
        max_val = max(max(row[base_key], row[adap_key]) for row in summary) * 1.08
        for width in color_order:
            rows = [row for row in summary if row["width"] == width]
            ax.scatter(
                [row[base_key] for row in rows],
                [row[adap_key] for row in rows],
                s=42,
                c=WIDTH_COLORS[width],
                marker=WIDTH_MARKERS[width],
                alpha=0.85,
                label=f"{width}-bin band",
                edgecolors="white",
                linewidths=0.4,
            )
        ax.plot([0, max_val], [0, max_val], linestyle="--", color="#666666", linewidth=1.0)
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.set_xlabel(f"{reference_name} swap delta")
        ax.set_ylabel(f"{comparison_name} swap delta")
        ax.set_title(
            f"{title}\nLower is better: below the diagonal means less sensitivity than baseline.",
            fontsize=11,
        )
        ax.grid(True, alpha=0.2)

    def plot_frontier(ax, title: str, params_key: str, delta_key: str) -> None:
        for width in color_order:
            rows = [row for row in summary if row["width"] == width]
            ax.scatter(
                [row[params_key] for row in rows],
                [row[delta_key] for row in rows],
                s=np.clip(np.array([row[params_key] for row in rows]) / 20.0, 18, 180),
                c=WIDTH_COLORS[width],
                marker=WIDTH_MARKERS[width],
                alpha=0.85,
                label=f"{width}-bin band",
                edgecolors="white",
                linewidths=0.4,
            )
        ax.set_xscale("log")
        ax.set_xlabel("Parameters per head (log scale)")
        ax.set_ylabel(f"{comparison_name} swap delta")
        ax.set_title(
            f"{title}\nLower is better: cheap heads with small deltas are safer to merge.",
            fontsize=11,
        )
        ax.grid(True, alpha=0.2, which="both")
        annotate_top_points(ax, summary, params_key, delta_key, n=5)

    plot_compare(
        ax_bn_cmp,
        f"BN head swap sensitivity: {reference_name} vs {comparison_name}",
        "reference_bn_delta",
        "comparison_bn_delta",
    )
    plot_compare(
        ax_mask_cmp,
        f"Mask head swap sensitivity: {reference_name} vs {comparison_name}",
        "reference_mask_delta",
        "comparison_mask_delta",
    )
    plot_frontier(
        ax_bn_front,
        f"BN merge frontier on the {comparison_name} checkpoint",
        "head_params_bn",
        "comparison_bn_delta",
    )
    plot_frontier(
        ax_mask_front,
        f"Mask merge frontier on the {comparison_name} checkpoint",
        "head_params_mask",
        "comparison_mask_delta",
    )

    handles, labels = ax_bn_cmp.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(
        "Neighbor-swap sensitivity and merge frontier",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def aggregate_width_group_metrics(summary: Sequence[dict]) -> Dict[int, dict]:
    grouped: Dict[int, dict] = {}
    for width in sorted({int(row["width"]) for row in summary}):
        rows = [row for row in summary if int(row["width"]) == width]
        grouped[width] = {
            "bn_ratio": float(np.mean([row["bn_ratio"] for row in rows])),
            "mask_ratio": float(np.mean([row["mask_ratio"] for row in rows])),
            "bn_delta_diff": float(np.mean([row["bn_delta_diff"] for row in rows])),
            "mask_delta_diff": float(np.mean([row["mask_delta_diff"] for row in rows])),
            "pair_count": len(rows),
        }
    return grouped


def pair_risk_label(row: dict, bn_median: float, mask_median: float) -> str:
    if (
        row["bn_ratio"] <= 1.0
        and row["mask_ratio"] <= 1.0
        and row["comparison_bn_delta"] <= bn_median
        and row["comparison_mask_delta"] <= mask_median
    ):
        return "low"
    if row["bn_ratio"] <= 1.05 and row["mask_ratio"] <= 1.05:
        return "medium"
    return "high"


def head_risk_label(ratio: float, delta: float, median_delta: float) -> str:
    if ratio <= 1.0 and delta <= median_delta:
        return "low"
    if ratio <= 1.05:
        return "medium"
    return "high"


def write_table_csv(rows: Sequence[dict], out_path: Path, fieldnames: Sequence[str]) -> None:
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_merge_candidate_reports(
    summary: Sequence[dict],
    out_dir: Path,
    comparison_name: str,
    total_params: int,
) -> None:
    slug = slugify_name(comparison_name)
    bn_median = float(np.median([row["comparison_bn_delta"] for row in summary]))
    mask_median = float(np.median([row["comparison_mask_delta"] for row in summary]))

    pair_rows = []
    for row in summary:
        total_saved = row["head_params_bn"] + row["head_params_mask"]
        avg_delta = 0.5 * (row["comparison_bn_delta"] + row["comparison_mask_delta"])
        pair_rows.append(
            {
                "pair": row["pair"],
                "width": row["width"],
                "band_i": row["band_i"],
                "band_j": row["band_j"],
                "saved_params_total": total_saved,
                "saved_params_pct": 100.0 * total_saved / total_params,
                "comparison_bn_delta": row["comparison_bn_delta"],
                "comparison_mask_delta": row["comparison_mask_delta"],
                "bn_ratio": row["bn_ratio"],
                "mask_ratio": row["mask_ratio"],
                "tradeoff_score": total_saved / max(avg_delta, 1e-8),
                "likely_risk": pair_risk_label(row, bn_median, mask_median),
            }
        )

    safe_pair_rows = [row for row in pair_rows if row["likely_risk"] != "high"]
    top_pair_rows = sorted(
        safe_pair_rows if safe_pair_rows else pair_rows,
        key=lambda row: row["tradeoff_score"],
        reverse=True,
    )[:5]

    bn_rows = []
    mask_rows = []
    for row in summary:
        bn_rows.append(
            {
                "pair": row["pair"],
                "width": row["width"],
                "saved_params": row["head_params_bn"],
                "saved_params_pct": 100.0 * row["head_params_bn"] / total_params,
                "comparison_delta": row["comparison_bn_delta"],
                "ratio_vs_baseline": row["bn_ratio"],
                "tradeoff_score": row["head_params_bn"] / max(row["comparison_bn_delta"], 1e-8),
                "likely_risk": head_risk_label(row["bn_ratio"], row["comparison_bn_delta"], bn_median),
            }
        )
        mask_rows.append(
            {
                "pair": row["pair"],
                "width": row["width"],
                "saved_params": row["head_params_mask"],
                "saved_params_pct": 100.0 * row["head_params_mask"] / total_params,
                "comparison_delta": row["comparison_mask_delta"],
                "ratio_vs_baseline": row["mask_ratio"],
                "tradeoff_score": row["head_params_mask"] / max(row["comparison_mask_delta"], 1e-8),
                "likely_risk": head_risk_label(row["mask_ratio"], row["comparison_mask_delta"], mask_median),
            }
        )

    top_bn_rows = sorted(
        [row for row in bn_rows if row["likely_risk"] != "high"] or bn_rows,
        key=lambda row: row["tradeoff_score"],
        reverse=True,
    )[:5]
    top_mask_rows = sorted(
        [row for row in mask_rows if row["likely_risk"] != "high"] or mask_rows,
        key=lambda row: row["tradeoff_score"],
        reverse=True,
    )[:5]

    group_rows = []
    seen_widths = sorted({int(row["width"]) for row in summary})
    for width in seen_widths:
        rows = [row for row in summary if int(row["width"]) == width]
        pair_count = len(rows)
        if pair_count == 0:
            continue
        head_count = pair_count + 1
        saved_total = pair_count * (rows[0]["head_params_bn"] + rows[0]["head_params_mask"])
        mean_bn_ratio = float(np.mean([row["bn_ratio"] for row in rows]))
        mean_mask_ratio = float(np.mean([row["mask_ratio"] for row in rows]))
        if mean_bn_ratio <= 1.0 and mean_mask_ratio <= 1.0:
            risk = "low"
        elif mean_bn_ratio <= 1.05 and mean_mask_ratio <= 1.05:
            risk = "medium"
        else:
            risk = "high"
        group_rows.append(
            {
                "width": width,
                "head_count": head_count,
                "pair_count": pair_count,
                "saved_params_total": saved_total,
                "saved_params_pct": 100.0 * saved_total / total_params,
                "mean_bn_delta": float(np.mean([row["comparison_bn_delta"] for row in rows])),
                "mean_mask_delta": float(np.mean([row["comparison_mask_delta"] for row in rows])),
                "mean_bn_ratio": mean_bn_ratio,
                "mean_mask_ratio": mean_mask_ratio,
                "likely_risk": risk,
            }
        )
    group_rows = sorted(group_rows, key=lambda row: row["saved_params_total"], reverse=True)

    write_table_csv(
        top_pair_rows,
        out_dir / f"top_merge_pairs_{slug}.csv",
        [
            "pair",
            "width",
            "band_i",
            "band_j",
            "saved_params_total",
            "saved_params_pct",
            "comparison_bn_delta",
            "comparison_mask_delta",
            "bn_ratio",
            "mask_ratio",
            "tradeoff_score",
            "likely_risk",
        ],
    )
    write_table_csv(
        top_bn_rows,
        out_dir / f"top_bn_merge_candidates_{slug}.csv",
        [
            "pair",
            "width",
            "saved_params",
            "saved_params_pct",
            "comparison_delta",
            "ratio_vs_baseline",
            "tradeoff_score",
            "likely_risk",
        ],
    )
    write_table_csv(
        top_mask_rows,
        out_dir / f"top_mask_merge_candidates_{slug}.csv",
        [
            "pair",
            "width",
            "saved_params",
            "saved_params_pct",
            "comparison_delta",
            "ratio_vs_baseline",
            "tradeoff_score",
            "likely_risk",
        ],
    )
    write_table_csv(
        group_rows,
        out_dir / f"group_sharing_options_{slug}.csv",
        [
            "width",
            "head_count",
            "pair_count",
            "saved_params_total",
            "saved_params_pct",
            "mean_bn_delta",
            "mean_mask_delta",
            "mean_bn_ratio",
            "mean_mask_ratio",
            "likely_risk",
        ],
    )

    lines = [
        f"# Merge candidates for {comparison_name}",
        "",
        f"Total model parameters: {total_params}",
        "",
        "## Top pairwise merge candidates",
        "",
        "| Pair | Width | Save % | BN delta | Mask delta | BN ratio | Mask ratio | Risk |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in top_pair_rows:
        lines.append(
            f"| {row['pair']} | {row['width']} | {row['saved_params_pct']:.2f}% | "
            f"{row['comparison_bn_delta']:.3f} | {row['comparison_mask_delta']:.3f} | "
            f"{row['bn_ratio']:.3f} | {row['mask_ratio']:.3f} | {row['likely_risk']} |"
        )

    lines.extend(
        [
            "",
            "## Group sharing options",
            "",
            "| Width | Heads | Save % | Mean BN ratio | Mean Mask ratio | Risk |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in group_rows:
        lines.append(
            f"| {row['width']} | {row['head_count']} | {row['saved_params_pct']:.2f}% | "
            f"{row['mean_bn_ratio']:.3f} | {row['mean_mask_ratio']:.3f} | {row['likely_risk']} |"
        )

    lines.extend(
        [
            "",
            "Risk heuristic:",
            "- `low`: better than baseline on both heads and below the median delta.",
            "- `medium`: close to baseline on both heads.",
            "- `high`: at least one head looks clearly more sensitive than baseline.",
            "",
        ]
    )
    (out_dir / f"merge_candidates_{slug}.md").write_text("\n".join(lines))



def plot_run_comparison_heatmap(
    summaries_by_run: Dict[str, Sequence[dict]],
    out_path: Path,
    reference_name: str,
) -> None:
    """Show which comparison run is most merge-friendly by width group."""
    width_order = [1, 4, 10, 20]
    run_names = list(summaries_by_run.keys())

    def build_matrix(metric_key: str) -> np.ndarray:
        matrix = np.full((len(width_order), len(run_names)), np.nan, dtype=float)
        for col, run_name in enumerate(run_names):
            grouped = aggregate_width_group_metrics(summaries_by_run[run_name])
            for row, width in enumerate(width_order):
                if width in grouped:
                    matrix[row, col] = grouped[width][metric_key]
        return matrix

    bn_matrix = build_matrix("bn_ratio")
    mask_matrix = build_matrix("mask_ratio")

    overall_bn = [float(np.mean([row["bn_ratio"] for row in summaries_by_run[run]])) for run in run_names]
    overall_mask = [float(np.mean([row["mask_ratio"] for row in summaries_by_run[run]])) for run in run_names]

    bn_matrix = np.vstack([overall_bn, bn_matrix])
    mask_matrix = np.vstack([overall_mask, mask_matrix])
    y_labels = ["All"] + [f"{w}-bin" for w in width_order]

    vmin = min(float(np.nanmin(bn_matrix)), float(np.nanmin(mask_matrix)))
    vmax = max(float(np.nanmax(bn_matrix)), float(np.nanmax(mask_matrix)))
    vmin = min(vmin, 1.0)
    vmax = max(vmax, 1.0)
    # Stretch the color scale a bit so the small differences remain visible.
    vmin = max(0.5, vmin * 0.98)
    vmax = min(1.15, vmax * 1.02)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    for ax, matrix, metric_name in [
        (axes[0], bn_matrix, "BN"),
        (axes[1], mask_matrix, "Mask"),
    ]:
        im = ax.imshow(matrix, aspect="auto", origin="upper", cmap="viridis_r", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(run_names)))
        ax.set_xticklabels(run_names, rotation=20, ha="right")
        ax.set_yticks(np.arange(len(y_labels)))
        ax.set_yticklabels(y_labels)
        ax.set_title(f"{metric_name} swap ratio vs {reference_name}")
        ax.set_xlabel("Comparison run")
        if ax is axes[0]:
            ax.set_ylabel("Band width group")
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                if np.isnan(value):
                    label = "n/a"
                else:
                    label = f"{value:.2f}"
                ax.text(col, row, label, ha="center", va="center", fontsize=9, color="#111111")
        cbar = fig.colorbar(im, ax=ax, pad=0.01)
        cbar.set_label("Lower is better")

    fig.suptitle(
        f"Relative swap sensitivity by width group vs {reference_name}",
        fontsize=16,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_run_comparison_overview(
    summaries_by_run: Dict[str, Sequence[dict]],
    out_path: Path,
    reference_name: str,
) -> None:
    width_order = [1, 4, 10, 20]
    rows = []
    for run_name, summary in summaries_by_run.items():
        grouped = aggregate_width_group_metrics(summary)
        for width in ["All"] + width_order:
            if width == "All":
                rows.append(
                    {
                        "reference_run": reference_name,
                        "comparison_run": run_name,
                        "width_group": width,
                        "bn_ratio": float(np.mean([row["bn_ratio"] for row in summary])),
                        "mask_ratio": float(np.mean([row["mask_ratio"] for row in summary])),
                        "bn_delta_diff": float(np.mean([row["bn_delta_diff"] for row in summary])),
                        "mask_delta_diff": float(np.mean([row["mask_delta_diff"] for row in summary])),
                        "pair_count": len(summary),
                    }
                )
            elif width in grouped:
                row = grouped[width]
                rows.append(
                    {
                        "reference_run": reference_name,
                        "comparison_run": run_name,
                        "width_group": width,
                        "bn_ratio": row["bn_ratio"],
                        "mask_ratio": row["mask_ratio"],
                        "bn_delta_diff": row["bn_delta_diff"],
                        "mask_delta_diff": row["mask_delta_diff"],
                        "pair_count": row["pair_count"],
                    }
                )

    fieldnames = [
        "reference_run",
        "comparison_run",
        "width_group",
        "bn_ratio",
        "mask_ratio",
        "bn_delta_diff",
        "mask_delta_diff",
        "pair_count",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_local_mergeability_map(
    summaries_by_run: Dict[str, Sequence[dict]],
    out_path: Path,
    reference_name: str,
) -> None:
    """Show where along the spectrum local sharing looks safest and most valuable."""
    run_names = list(summaries_by_run.keys())
    if not run_names:
        return

    max_band = 0
    for summary in summaries_by_run.values():
        if summary:
            max_band = max(
                max_band,
                max(max(int(row["band_i"]), int(row["band_j"])) for row in summary),
            )
    transition_count = max_band + 1

    row_labels: List[str] = []
    heat_rows: List[np.ndarray] = []
    saved_params = np.zeros(transition_count, dtype=float)
    width_by_transition = np.full(transition_count, np.nan, dtype=float)

    for run_name in run_names:
        summary = summaries_by_run[run_name]
        bn_row = np.full(transition_count, np.nan, dtype=float)
        mask_row = np.full(transition_count, np.nan, dtype=float)
        for row in summary:
            idx = int(row["band_i"])
            bn_row[idx] = float(row["bn_ratio"])
            mask_row[idx] = float(row["mask_ratio"])
            saved_params[idx] = float(row["head_params_bn"] + row["head_params_mask"])
            width_by_transition[idx] = float(row["width"])
        row_labels.extend([f"{run_name} BN", f"{run_name} Mask"])
        heat_rows.extend([bn_row, mask_row])

    heat = np.vstack(heat_rows)
    valid_vals = heat[np.isfinite(heat)]
    vmin = float(valid_vals.min()) if valid_vals.size else 0.95
    vmax = float(valid_vals.max()) if valid_vals.size else 1.05
    vmin = min(vmin, 1.0)
    vmax = max(vmax, 1.0)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(18, 8.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.1]},
        constrained_layout=True,
    )

    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad(color="#d9d9d9")
    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    im = ax1.imshow(heat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax1.set_yticks(np.arange(len(row_labels)))
    ax1.set_yticklabels(row_labels)
    ax1.set_ylabel(f"Swap ratio vs {reference_name}")
    ax1.set_title(
        "Local mergeability map\nGreen means a neighboring swap looks safer than baseline; gray marks width-group boundaries.",
        fontsize=13,
    )

    boundary_positions = [39.5, 49.5, 57.5, 65.5]
    for boundary in boundary_positions:
        ax1.axvline(boundary, color="white", alpha=0.85, linewidth=1.2)
        ax2.axvline(boundary, color="#666666", alpha=0.55, linewidth=1.0)

    cbar = fig.colorbar(im, ax=ax1, pad=0.01)
    cbar.set_label("Ratio < 1 is better")

    colors = []
    for width in width_by_transition:
        if np.isnan(width):
            colors.append("#d9d9d9")
        else:
            colors.append(WIDTH_COLORS.get(int(width), "#888888"))
    ax2.bar(np.arange(transition_count), saved_params, color=colors, width=0.9)
    ax2.set_ylabel("Params saved")
    ax2.set_xlabel("Adjacent same-width transition: merge band i with i+1")
    ax2.set_title("Efficiency weight per local merge")
    ax2.grid(True, axis="y", alpha=0.2)

    xticks = np.arange(transition_count)
    ax2.set_xticks(xticks[::2] if transition_count > 40 else xticks)
    ax2.set_xticklabels([str(i) for i in ax2.get_xticks().astype(int)], rotation=0)

    width_labels = [(19.5, "1-bin"), (44.5, "4-bin"), (53.5, "10-bin"), (61.5, "20-bin")]
    ylim = ax2.get_ylim()
    for xpos, label in width_labels:
        ax2.text(xpos, ylim[1] * 0.94, label, ha="center", va="top", fontsize=9, color="#222222")

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def read_best_score(exp_dir: Path) -> float | None:
    best_json = exp_dir / "best_k_models.json"
    if not best_json.exists():
        return None
    with best_json.open("r") as f:
        best_k = json.load(f)
    if not best_k:
        return None
    return float(min(best_k.values()))


def plot_accuracy_efficiency_tradeoff(
    run_stats: Sequence[dict],
    out_path: Path,
) -> None:
    """Place validation quality against the mergeability proxy for each run."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    panels = [
        ("bn_ratio", "BN swap ratio vs baseline"),
        ("mask_ratio", "Mask swap ratio vs baseline"),
    ]

    for ax, (ratio_key, title) in zip(axes, panels):
        xs = [row[ratio_key] for row in run_stats]
        ys = [row["best_score"] for row in run_stats]
        colors = [row["color"] for row in run_stats]
        sizes = [150 if row["name"] == "Baseline" else 120 for row in run_stats]

        ax.scatter(
            xs,
            ys,
            s=sizes,
            c=colors,
            alpha=0.9,
            edgecolors="white",
            linewidths=0.7,
            zorder=3,
        )
        for row in run_stats:
            ax.annotate(
                row["name"],
                (row[ratio_key], row["best_score"]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=9,
            )

        ax.axvline(1.0, color="#999999", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xlabel("Relative swap ratio vs baseline (lower is better)")
        ax.set_ylabel("Best checkpoint score (lower is better)")
        ax.set_title(title)
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        "Accuracy vs efficiency proxy across checkpoints",
        fontsize=16,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def summarize_run(name: str, rows: Dict[Tuple[int, int], dict]) -> None:
    bn_vals = np.asarray([row["bn_delta"] for row in rows.values()], dtype=float)
    mask_vals = np.asarray([row["mask_delta"] for row in rows.values()], dtype=float)
    print(
        f"{name}: BN delta mean={bn_vals.mean():.4f}, median={np.median(bn_vals):.4f}, "
        f"mask delta mean={mask_vals.mean():.4f}, median={np.median(mask_vals):.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-exp", type=Path, default=DEFAULT_BASELINE_EXP)
    parser.add_argument("--adaptive-exp", type=Path, default=DEFAULT_ADAPTIVE_EXP)
    parser.add_argument("--bandmix-exp", type=Path, default=DEFAULT_BANDMIX_EXP)
    parser.add_argument("--boundary-widths-csv", type=Path, default=DEFAULT_BOUNDARY_WIDTHS_CSV)
    parser.add_argument("--boundary-last-csv", type=Path, default=DEFAULT_BOUNDARY_LAST_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--probe-count",
        type=int,
        default=2,
        help="How many validation mixtures to probe for swap sensitivity.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Writing charts to: {args.output_dir}")

    if args.boundary_widths_csv.exists():
        plot_boundary_evolution(args.boundary_widths_csv, args.output_dir / "boundary_evolution.png")
        print("Saved boundary evolution chart")

    if args.boundary_last_csv.exists():
        plot_final_boundaries(args.boundary_last_csv, args.output_dir / "final_boundaries.png")
        print("Saved final boundary chart")

    baseline_model, baseline_conf, baseline_ckpt = load_model(args.baseline_exp)
    reference_name = "Baseline"
    baseline_score = read_best_score(args.baseline_exp)

    print(f"Baseline checkpoint: {baseline_ckpt.name}")
    comparison_specs = [
        RunSpec(name="Adaptive", exp_dir=args.adaptive_exp, color="#1f77b4"),
        RunSpec(name="BandMix", exp_dir=args.bandmix_exp, color="#ff7f0e"),
    ]

    val_dir = ROOT / baseline_conf["datamodule"]["data_config"]["valid_dir"]
    mix_manifest = read_manifest_entries(val_dir / "mix.json")
    probe_indices = select_probe_indices(len(mix_manifest), args.probe_count)
    probe_waveforms = [load_mixture_waveform(mix_manifest[idx][0]) for idx in probe_indices]
    print(f"Probe indices: {probe_indices}")

    widths = baseline_model.band_width
    pair_specs = contiguous_same_width_pairs(widths)
    print(f"Candidate same-width neighbor pairs: {len(pair_specs)}")

    baseline_rows = measure_model(baseline_model, probe_waveforms, pair_specs)
    summarize_run("Baseline", baseline_rows)

    all_summaries: Dict[str, Sequence[dict]] = {}
    run_stats = [
        {
            "name": reference_name,
            "color": "#666666",
            "bn_ratio": 1.0,
            "mask_ratio": 1.0,
            "best_score": baseline_score if baseline_score is not None else float("nan"),
        }
    ]
    for spec in comparison_specs:
        comparison_model, comparison_conf, comparison_ckpt = load_model(spec.exp_dir)
        print(f"{spec.name} checkpoint: {comparison_ckpt.name}")
        comparison_widths = comparison_model.band_width
        if list(comparison_widths) != list(widths):
            raise ValueError(
                f"{spec.name} band widths do not match baseline; "
                "the current interpretability probe expects identical band partitions."
            )

        comparison_rows = measure_model(comparison_model, probe_waveforms, pair_specs)
        summarize_run(spec.name, comparison_rows)

        summary = build_swap_summary(
            baseline_rows,
            comparison_rows,
            pair_specs,
            reference_name=reference_name,
            comparison_name=spec.name,
        )
        slug = slugify_name(spec.name)
        summary_path = args.output_dir / f"swap_sensitivity_summary_{slug}.csv"
        dashboard_path = args.output_dir / f"swap_sensitivity_dashboard_{slug}.png"
        save_swap_summary(summary, summary_path)
        plot_swap_dashboard(summary, dashboard_path, reference_name, spec.name)
        save_merge_candidate_reports(summary, args.output_dir, spec.name, total_params=sum(p.numel() for p in baseline_model.parameters()))
        print(f"Saved {spec.name.lower()} swap sensitivity dashboard and summary table")

        bn_ratio = np.mean([row["bn_ratio"] for row in summary])
        mask_ratio = np.mean([row["mask_ratio"] for row in summary])
        comparison_score = read_best_score(spec.exp_dir)
        best_bn = min(summary, key=lambda r: r["comparison_bn_delta"])
        best_mask = min(summary, key=lambda r: r["comparison_mask_delta"])
        print(f"Average {spec.name.lower()}/{reference_name.lower()} BN delta ratio: {bn_ratio:.3f}")
        print(f"Average {spec.name.lower()}/{reference_name.lower()} mask delta ratio: {mask_ratio:.3f}")
        print(
            "Best BN merge candidate: "
            f"{best_bn['pair']} width={best_bn['width']} params={best_bn['head_params_bn']} "
            f"comparison_delta={best_bn['comparison_bn_delta']:.4f}"
        )
        print(
            "Best mask merge candidate: "
            f"{best_mask['pair']} width={best_mask['width']} params={best_mask['head_params_mask']} "
            f"comparison_delta={best_mask['comparison_mask_delta']:.4f}"
        )

        all_summaries[spec.name] = summary
        run_stats.append(
            {
                "name": spec.name,
                "color": spec.color,
                "bn_ratio": float(bn_ratio),
                "mask_ratio": float(mask_ratio),
                "best_score": comparison_score if comparison_score is not None else float("nan"),
            }
        )
        del comparison_model

    if len(all_summaries) >= 2:
        overview_path = args.output_dir / "relative_swap_ratio_heatmap.png"
        plot_run_comparison_heatmap(all_summaries, overview_path, reference_name=reference_name)
        save_run_comparison_overview(
            all_summaries,
            args.output_dir / "run_comparison_overview.csv",
            reference_name=reference_name,
        )
        plot_local_mergeability_map(
            all_summaries,
            args.output_dir / "local_mergeability_map.png",
            reference_name=reference_name,
        )
        print("Saved cross-run comparison heatmap and overview table")
        print("Saved local mergeability map")

    tradeoff_path = args.output_dir / "accuracy_efficiency_tradeoff.png"
    plot_accuracy_efficiency_tradeoff(run_stats, tradeoff_path)
    print("Saved accuracy-efficiency tradeoff chart")


if __name__ == "__main__":
    main()
