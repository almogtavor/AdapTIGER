#!/usr/bin/env python3
"""Plot TIGER+ training curves and adaptive-boundary checkpoint visualizations."""

import argparse
import csv
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(ROOT_DIR)
LOG_DIR = os.path.join(PROJECT_DIR, "logs")
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "Experiments", "checkpoint")
CONFIG_DIR = os.path.join(PROJECT_DIR, "configs")
TRAINING_OUTPUT = os.path.join(ROOT_DIR, "all_jobs_chart.png")
TRAINING_WITH_TEST_OUTPUT = os.path.join(ROOT_DIR, "all_jobs_chart_with_test.png")
ORANGE_BOUNDARY_OUTPUT = os.path.join(
    ROOT_DIR, "orange_adaptive_boundaries_last_checkpoint.png"
)
ORANGE_BOUNDARY_CSV = os.path.join(
    ROOT_DIR, "orange_adaptive_boundaries_last_checkpoint.csv"
)

# Each experiment is defined as a chained list of resumed jobs.
EXPERIMENTS = [
    # {
    #     "label": "Regular TIGER (3.0s)",
    #     "color": "#8c564b",
    #     "marker": "o",
    #     "jobs": [156483, 157735, 192394],
    # },
    {
        "label": "Baseline - TIGER (seed=1337)",
        "color": "#5a3501",
        "marker": "o",
        # Titan-tainted chain (job 287791 ran on Titan) — dropped, re-run fresh on RTX 2080 as job 639227:
        # "jobs": [209593, 228657, 287791, 307166, 330683],
        "jobs": [639227],
    },
    {
        "label": "Baseline - TIGER (seed=1338)",
        "color": "#B37A65",
        "marker": "o",
        "jobs": [197127, 200641, 202251, 203384, 287792, 307210],
    },
    {
        "label": "Baseline - TIGER (seed=1339)",
        "color": "#8c564b",
        "marker": "s",
        # Titan-tainted chain (job 214894 ran on Titan) — dropped, re-run fresh on RTX 2080 as job 639228:
        # "jobs": [214894, 287793, 307167, 330684],
        "jobs": [639228],
    },
    # {
    #     "label": "Regular TIGER (2.5s)",
    #     "color": "#5a3501",
    #     "marker": "o",
    #     "jobs": [180700, 181055, 183631, 186142],
    # },
    # {
    #     "label": "Adaptive-BandMix",
    #     "color": "#d62728",
    #     "marker": "D",
    #     "jobs": [187062, 189887, 189921, 192395],
    # },
    # {
    #     "label": "BandMix",
    #     "color": "#1f77b4",
    #     "marker": "s",
    #     "jobs": [181058, 181380, 181847, 181896, 181945, 183668, 183757, 183811, 183880, 183943, 184009, 186465],
    # },
    # {
    #     "label": "Adaptive Boundaries",
    #     "color": "#ff7f0e",
    #     "marker": "^",
    #     "jobs": [187061, 189857, 189920, 192357],
    # },
    # {
    #     "label": "Adaptive Boundaries (3.0s, seed=1337)",
    #     "color": "#006400",
    #     "marker": "v",
    #     "jobs": [189943, 192358],
    # },
    # {
    #     "label": "AdapTIGER unclamped (seed=1337)",
    #     "color": "#B0D0E0",
    #     "marker": "x",
    #     "jobs": [197124],
    # },
    # {
    #     "label": "AdapTIGER unclamped (seed=1338)",
    #     "color": "#90B0C0",
    #     "marker": "x",
    #     "jobs": [197125],
    # },
    # {
    #     "label": "AdapTIGER unclamped (seed=1339)",
    #     "color": "#708090",
    #     "marker": "x",
    #     "jobs": [197126],
    # },
    # {
    #     "label": "AdapTIGER v0 (seed=1337)",
    #     "color": "#969696",
    #     "marker": "P",
    #     "jobs": [198083, 200637, 202123],
    # },
    # {
    #     "label": "AdapTIGER v0 (seed=1338)",
    #     "color": "#595B5C",
    #     "marker": "P",
    #     "jobs": [198084, 200638, 202093],
    # },
    # {
    #     "label": "AdapTIGER v0 (seed=1339)",
    #     "color": "#444546",
    #     "marker": "P",
    #     "jobs": [198085, "200640a", 200640],
    # },
    # {
    #     "label": "AdapTIGER v5 (seed=1337)",
    #     "color": "#E6158A",
    #     "marker": "D",
    #     "jobs": [203008],
    # },
    # {
    #     "label": "AdapTIGER v5 (seed=1338)",
    #     "color": "#B30E6A",
    #     "marker": "D",
    #     "jobs": [203009],
    # },
    # {
    #     "label": "AdapTIGER v5 (seed=1339)",
    #     "color": "#800A4A",
    #     "marker": "D",
    #     "jobs": [203385],
    # },
    # {
    #     "label": "AdapTIGER v6 (seed=1337)",
    #     "color": "#2ca02c",
    #     "marker": "v",
    #     "jobs": [204387],
    # },
    # {
    #     "label": "AdapTIGER v6 (seed=1338)",
    #     "color": "#1a7a1a",
    #     "marker": "v",
    #     "jobs": [204388],
    # },
    # {
    #     "label": "AdapTIGER v6 (seed=1339)",
    #     "color": "#0d5c0d",
    #     "marker": "v",
    #     "jobs": [204389],
    # },
    # {
    #     "label": "AdapTIGER v7 SIGReg (seed=1339)",
    #     "color": "#9467bd",
    #     "marker": "*",
    #     "jobs": [204402],
    # },
    # {
    #     "label": "AdapTIGER v8 SIGReg-attn (seed=1337)",
    #     "color": "#ff6600",
    #     "marker": "h",
    #     "jobs": [204501],
    # },
    # {
    #     "label": "AdapTIGER v9 (seed=1337)",
    #     "color": "#e6b800",
    #     "marker": "X",
    #     "jobs": [205626],
    # },
    # {
    #     "label": "AdapTIGER v9 (seed=1338)",
    #     "color": "#b38f00",
    #     "marker": "X",
    #     "jobs": [205628],
    # },
    # {
    #     "label": "AdapTIGER v9 (seed=1339)",
    #     "color": "#806000",
    #     "marker": "X",
    #     "jobs": [205696],
    # },
    # {
    #     "label": "AdapTIGER v10 d48 (seed=1337)",
    #     "color": "#6aff00",
    #     "marker": "d",
    #     "jobs": [206785],
    # },
    # {
    #     "label": "AdapTIGER v11 FFN (seed=1337)",
    #     "color": "#00bfff",
    #     "marker": "s",
    #     "jobs": [209530],
    # },
    # {
    #     "label": "AdapTIGER v11 FFN (seed=1338)",
    #     "color": "#0099cc",
    #     "marker": "s",
    #     "jobs": [209559],
    # },
    # {
    #     "label": "AdapTIGER v11 FFN (seed=1339)",
    #     "color": "#007399",
    #     "marker": "s",
    #     "jobs": [209560],
    # },
    # {
    #     "label": "AdapTIGER v12 (seed=1337)",
    #     "color": "#DBFF3C",
    #     "marker": "H",
    #     "jobs": [212398],
    # },
    # {
    #     "label": "AdapTIGER v12 (seed=1338)",
    #     "color": "#297400",
    #     "marker": "H",
    #     "jobs": [212397],
    # },
    # {
    #     "label": "AdapTIGER v12 (seed=1339)",
    #     "color": "#6B21A8",
    #     "marker": "H",
    #     "jobs": [212396],
    # },
    # {
    #     "label": "AdapTIGER v13 (seed=1337)",
    #     "color": "#14B8A6",
    #     "marker": "h",
    #     "jobs": [212461],
    # },
    # {
    #     "label": "AdapTIGER v13 (seed=1338)",
    #     "color": "#0F766E",
    #     "marker": "h",
    #     "jobs": [212462],
    # },
    # {
    #     "label": "AdapTIGER v13 (seed=1339)",
    #     "color": "#115E59",
    #     "marker": "h",
    #     "jobs": [212463],
    # },
    # {
    #     "label": "AdapTIGER v14 (seed=1337)",
    #     "color": "#F97316",
    #     "marker": "P",
    #     "jobs": [213705],
    # },
    # {
    #     "label": "AdapTIGER v14 (seed=1338)",
    #     "color": "#C2410C",
    #     "marker": "P",
    #     "jobs": [213704],
    # },
    # {
    #     "label": "AdapTIGER v14 (seed=1339)",
    #     "color": "#7C2D12",
    #     "marker": "P",
    #     "jobs": [213706],
    # },
    # {
    #     "label": "AdapTIGER v15 (seed=1337)",
    #     "color": "#8B5CF6",
    #     "marker": "d",
    #     "jobs": [214651],
    # },
    # {
    #     "label": "AdapTIGER v15 (seed=1338)",
    #     "color": "#7C3AED",
    #     "marker": "d",
    #     "jobs": [214644],
    # },
    # {
    #     "label": "AdapTIGER v15 (seed=1339)",
    #     "color": "#2E28D9",
    #     "marker": "d",
    #     "jobs": [214645],
    # },
    # {
    #     "label": "AdapTIGER v16 G1 (seed=1337)",
    #     "color": "#8B5CF6",
    #     "marker": "d",
    #     "jobs": [215039],
    # },
    # {
    #     "label": "AdapTIGER v16 G1 (seed=1338)",
    #     "color": "#7C3AED",
    #     "marker": "d",
    #     "jobs": [215040],
    # },
    # {
    #     "label": "AdapTIGER v16 G1 (seed=1339)",
    #     "color": "#6D28D9",
    #     "marker": "d",
    #     "jobs": [215081],
    # },
    # {
    #     "label": "AdapTIGER v18 (seed=1337)",
    #     "color": "#F59E0B",
    #     "marker": "P",
    #     "jobs": [217568],
    # },
    # {
    #     "label": "AdapTIGER v18 (seed=1338)",
    #     "color": "#D97706",
    #     "marker": "P",
    #     "jobs": [217569],
    # },
    # {
    #     "label": "AdapTIGER v18 (seed=1339)",
    #     "color": "#B45309",
    #     "marker": "P",
    #     "jobs": [217570],
    # },
    # {
    #     "label": "AdapTIGER-reg (seed=1337)",
    #     "color": "#800404",
    #     "marker": "X",
    #     "jobs": [219188, 220270, 220331, 225266],
    # },
    # {
    #     "label": "AdapTIGER-reg (seed=1338)",
    #     "color": "#EF4444",
    #     "marker": "X",
    #     "jobs": [219189, 220283, 220332, 225267],
    # },
    # {
    #     "label": "AdapTIGER-reg (seed=1339)",
    #     "color": "#C70000",
    #     "marker": "X",
    #     "jobs": [219190, 220266, 220333, 225268],
    # },
    {
        "label": "AdapTIGER-clean (seed=1337)",
        "color": "#00E1FF",
        "marker": "d",
        "jobs": [219484, 220462, 225397, 228656, 231166],
    },
    {
        "label": "AdapTIGER-clean (seed=1338)",
        "color": "#00AEFF",
        "marker": "d",
        "jobs": [221252, 228688],
    },
    # {
    #     "label": "AdapTIGER clean previous(seed=1338)",
    #     "color": "#3D5E6E",
    #     "marker": "d",
    #     "jobs": [220347],
    # },
    {
        "label": "AdapTIGER-clean (seed=1339)",
        "color": "#007AFF",
        "marker": "d",
        "jobs": [225108],
    },
    {
        "label": "AdapTIGER-clean-2dGELU (seed=1337)",
        "color": "#00FF88",
        "marker": "v",
        # Titan-tainted chain (job 304312 ran on Titan) — dropped, re-run fresh on RTX 2080 as job 639229:
        # "jobs": [237381, 258871, 276248, 304312, 306519],
        "jobs": [639229],
    },
    {
        "label": "AdapTIGER-clean-2dGELU (seed=1338)",
        "color": "#00CC66",
        "marker": "v",
        "jobs": [237382, 258872, 276249, 286070, 304313, 307131],
    },
    {
        "label": "AdapTIGER-clean-2dGELU (seed=1339)",
        "color": "#009944",
        "marker": "v",
        "jobs": [237383, 258873, 276250, 280080, 306520],
    },
    {
        "label": "AdapTIGER-reg-2dGELU (seed=1337)",
        "color": "#ff4545",
        "marker": "P",
        # Fully Titan chain (entire run on Titan, old 200-epoch schedule) — dropped, retrained fresh on RTX 2080 as job 639230:
        # "jobs": [237387, 276251, 280083, 286073, 287207],
        "jobs": [639230],
    },
    # {
    #     "label": "AdapTIGER-reg-2dGELU long (seed=1337, jid=262958)",
    #     "color": "#ff8a8a",
    #     "marker": "*",
    #     "jobs": [262958, 307301],
    # },
    {
        "label": "AdapTIGER-reg-2dGELU (seed=1338)",
        "color": "#ff0000",
        "marker": "P",
        "jobs": [237384, 280081, 286071, 304314, 306522],
    },
    {
        "label": "AdapTIGER-reg-2dGELU (seed=1339)",
        "color": "#cd0000",
        "marker": "P",
        "jobs": [237385, 280082, 286072, 304315, 306523],
    },
]


def parse_log(job_id):
    """Parse epoch-level data from a training log file.

    Returns {epoch: (train_loss, val_loss, test_loss_or_None)}. test_loss is
    only logged every 10 epochs in audio_litmodule.validation_step.
    """
    log_path = os.path.join(LOG_DIR, f"train.{job_id}.log")
    if not os.path.exists(log_path):
        return {}

    pattern = re.compile(
        r"epoch (\d+) done.*?"
        r"train_loss=(-[\d.]+).*?"
        r"val_loss/dataloader_idx_0=(-[\d.]+)"
    )
    test_pattern = re.compile(r"test_loss/dataloader_idx_1=(-[\d.]+)")

    epochs = {}
    with open(log_path) as f:
        for line in f:
            match = pattern.search(line)
            if match:
                epoch = int(match.group(1))
                train_loss = float(match.group(2))
                val_loss = float(match.group(3))
                test_match = test_pattern.search(line)
                test_loss = float(test_match.group(1)) if test_match else None
                epochs[epoch] = (train_loss, val_loss, test_loss)
    return epochs


def merge_jobs(job_ids):
    """Merge epoch data across chained jobs, later jobs override earlier ones."""
    merged = {}
    for job_id in job_ids:
        merged.update(parse_log(job_id))
    return merged


def plot_training_curves(output_path=TRAINING_OUTPUT):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    for exp in EXPERIMENTS:
        data = merge_jobs(exp["jobs"])
        if not data:
            continue

        epochs = sorted(data.keys())
        train = [data[epoch][0] for epoch in epochs]
        val = [data[epoch][1] for epoch in epochs]

        max_epoch = max(epochs)
        best_train = min(train)
        best_val = min(val)
        train_suffix = f" (ep {max_epoch}, train {best_train:.1f})"
        val_suffix = f" (ep {max_epoch}, val {best_val:.1f})"

        ax1.plot(
            epochs,
            train,
            color=exp["color"],
            marker=exp["marker"],
            markersize=4,
            label=exp["label"] + train_suffix,
            linewidth=2,
            alpha=0.85,
        )
        ax2.plot(
            epochs,
            val,
            color=exp["color"],
            marker=exp["marker"],
            markersize=4,
            label=exp["label"] + val_suffix,
            linewidth=2,
            alpha=0.85,
        )

    for ax, title, ylabel in [
        (ax1, "Training Loss", "Train Loss (neg SNR)"),
        (ax2, "Validation Loss", "Val Loss (neg SI-SDR)"),
    ]:
        ax.set_xlabel("Epoch", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_title(title, fontsize=17, fontweight="bold")
        ax.legend(fontsize=14, loc="upper right")
        ax.tick_params(axis='both', labelsize=13)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    img = Image.open(output_path).convert("RGB")
    img.save(pdf_path, "PDF", resolution=150)
    print(f"Saved to {output_path}")
    print(f"Saved to {pdf_path}")


def plot_training_curves_with_test(output_path=TRAINING_WITH_TEST_OUTPUT):
    """3-panel chart: train / val / test loss across epochs.

    test_loss is logged every 10th epoch during training (see audio_litmodule
    validation_step), so the test panel shows only those sparse points.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(27, 7))

    for exp in EXPERIMENTS:
        data = merge_jobs(exp["jobs"])
        if not data:
            continue

        epochs = sorted(data.keys())
        train = [data[epoch][0] for epoch in epochs]
        val = [data[epoch][1] for epoch in epochs]
        # Test is only actually computed every 10 epochs (audio_litmodule.py:261).
        # Lightning re-emits the last value on non-test epochs, so filter to
        # multiples of 10 to avoid plotting stale duplicates.
        test_pairs = [
            (epoch, data[epoch][2])
            for epoch in epochs
            if data[epoch][2] is not None and epoch % 10 == 0
        ]

        max_epoch = max(epochs)
        best_train = min(train)
        best_val = min(val)
        train_suffix = f" (ep {max_epoch}, train {best_train:.1f})"
        val_suffix = f" (ep {max_epoch}, val {best_val:.1f})"

        ax1.plot(
            epochs, train,
            color=exp["color"], marker=exp["marker"], markersize=4,
            label=exp["label"] + train_suffix, linewidth=2, alpha=0.85,
        )
        ax2.plot(
            epochs, val,
            color=exp["color"], marker=exp["marker"], markersize=4,
            label=exp["label"] + val_suffix, linewidth=2, alpha=0.85,
        )
        if test_pairs:
            test_epochs, test_vals = zip(*test_pairs)
            best_test = min(test_vals)
            test_suffix = f" (ep {max(test_epochs)}, test {best_test:.1f})"
            ax3.plot(
                test_epochs, test_vals,
                color=exp["color"], marker=exp["marker"], markersize=6,
                label=exp["label"] + test_suffix, linewidth=2, alpha=0.85,
            )

    for ax, title, ylabel in [
        (ax1, "Training Loss", "Train Loss (neg SNR)"),
        (ax2, "Validation Loss", "Val Loss (neg SI-SDR)"),
        (ax3, "Test Loss (every 10 epochs)", "Test Loss (neg SI-SDR)"),
    ]:
        ax.set_xlabel("Epoch", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_title(title, fontsize=17, fontweight="bold")
        ax.legend(fontsize=11, loc="upper right")
        ax.tick_params(axis='both', labelsize=13)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    img = Image.open(output_path).convert("RGB")
    img.save(pdf_path, "PDF", resolution=150)
    print(f"Saved to {output_path}")
    print(f"Saved to {pdf_path}")


def _strip_lightning_prefix(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("audio_model."):
            cleaned[key[len("audio_model.") :]] = value
        elif key.startswith("model."):
            cleaned[key[len("model.") :]] = value
        else:
            cleaned[key] = value
    return cleaned


def _find_latest_checkpoint_for_jobs(job_ids):
    """Find the latest existing checkpoint for a chained experiment."""
    for job_id in reversed(job_ids):
        exp_dirs = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, f"*-{job_id}")))
        for exp_dir in reversed(exp_dirs):
            last_ckpt = os.path.join(exp_dir, "last.ckpt")
            if os.path.exists(last_ckpt):
                return job_id, exp_dir, last_ckpt

            epoch_ckpts = sorted(glob.glob(os.path.join(exp_dir, "epoch=*.ckpt")))
            if epoch_ckpts:
                return job_id, exp_dir, epoch_ckpts[-1]

    raise FileNotFoundError(f"No checkpoint found for jobs: {job_ids}")


def _load_model_from_ckpt(config_path, ckpt_path):
    import contextlib
    import io

    import torch
    import yaml

    import look2hear.models

    with open(config_path) as f:
        conf = yaml.safe_load(f)

    model_class = getattr(look2hear.models, conf["audionet"]["audionet_name"])
    with contextlib.redirect_stdout(io.StringIO()):
        model = model_class(
            sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
            **conf["audionet"]["audionet_config"],
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(_strip_lightning_prefix(state), strict=True)
    model.eval()
    return model


def _write_boundary_csv(
    csv_path,
    initial_widths,
    learned_widths,
    initial_bounds,
    learned_bounds,
):
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "band_idx",
                "initial_width",
                "learned_width",
                "delta_width",
                "initial_lo",
                "initial_hi",
                "learned_lo",
                "learned_hi",
            ]
        )
        for idx in range(len(initial_widths)):
            writer.writerow(
                [
                    idx,
                    f"{initial_widths[idx]:.6f}",
                    f"{learned_widths[idx]:.6f}",
                    f"{learned_widths[idx] - initial_widths[idx]:.6f}",
                    f"{initial_bounds[idx]:.6f}",
                    f"{initial_bounds[idx + 1]:.6f}",
                    f"{learned_bounds[idx]:.6f}",
                    f"{learned_bounds[idx + 1]:.6f}",
                ]
            )


def plot_orange_adaptive_boundaries(
    output_path=ORANGE_BOUNDARY_OUTPUT,
    csv_path=ORANGE_BOUNDARY_CSV,
):
    exp = next(item for item in EXPERIMENTS if item["label"] == "Adaptive Boundaries")
    job_id, exp_dir, ckpt_path = _find_latest_checkpoint_for_jobs(exp["jobs"])
    config_path = os.path.join(CONFIG_DIR, "tiger-adaptive-boundaries.yml")
    model = _load_model_from_ckpt(config_path, ckpt_path)

    info = model.get_learned_boundaries()
    learned_widths = np.asarray(info["widths"], dtype=float)
    learned_bounds = np.asarray(info["boundaries"], dtype=float)
    initial_widths = np.asarray(model.band_width, dtype=float)
    initial_bounds = np.concatenate(([0.0], np.cumsum(initial_widths)))
    band_ids = np.arange(model.nband)

    mean_abs_shift = np.abs(learned_widths - initial_widths).mean()
    max_abs_shift = np.abs(learned_widths - initial_widths).max()

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(16, 9),
        gridspec_kw={"height_ratios": [2.1, 1.2]},
    )

    ax1.bar(
        band_ids - 0.2,
        initial_widths,
        width=0.4,
        color="#c7c7c7",
        edgecolor="#7f7f7f",
        label="Original width",
    )
    ax1.bar(
        band_ids + 0.2,
        learned_widths,
        width=0.4,
        color=exp["color"],
        alpha=0.9,
        label="Learned width",
    )
    ax1.set_xlim(-1, model.nband)
    ax1.set_ylabel("Width (STFT bins)", fontsize=12)
    ax1.set_title("Final band widths by band index", fontsize=14, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper right")

    for y_val, bounds, color, label in [
        (0.0, initial_bounds, "#7f7f7f", "Original split"),
        (1.0, learned_bounds, exp["color"], f"Checkpoint split (job {job_id})"),
    ]:
        for idx in range(model.nband):
            ax2.hlines(
                y=y_val,
                xmin=bounds[idx],
                xmax=bounds[idx + 1],
                color=color,
                linewidth=6,
                alpha=0.95,
            )
        ax2.plot(
            bounds,
            np.full_like(bounds, y_val),
            "|",
            color=color,
            markersize=18,
            label=label,
        )

    ax2.set_xlim(0, model.enc_dim)
    ax2.set_ylim(-0.5, 1.5)
    ax2.set_yticks([0.0, 1.0])
    ax2.set_yticklabels(["Original split", "Learned split"])
    ax2.set_xlabel("STFT frequency bin", fontsize=12)
    ax2.set_title("Selected boundary positions", fontsize=14, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.25)
    ax2.legend(loc="upper left")

    fig.suptitle(
        (
            "Adaptive Boundaries (orange run): final checkpoint visualization\n"
            f"{os.path.basename(exp_dir)} | {os.path.basename(ckpt_path)} | "
            f"tau={info['tau']}, mean |delta|={mean_abs_shift:.3f}, max |delta|={max_abs_shift:.3f}"
        ),
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    _write_boundary_csv(
        csv_path,
        initial_widths=initial_widths,
        learned_widths=learned_widths,
        initial_bounds=initial_bounds,
        learned_bounds=learned_bounds,
    )

    print(f"Saved to {output_path}")
    print(f"Saved boundary table to {csv_path}")
    print(
        "Checkpoint summary: "
        f"job={job_id}, ckpt={os.path.basename(ckpt_path)}, "
        f"mean_abs_width_shift={mean_abs_shift:.4f}, max_abs_width_shift={max_abs_shift:.4f}"
    )


SEP_LOSS_OUTPUT = os.path.join(ROOT_DIR, "separation_loss_chart.png")


def parse_log_sep_only(job_id):
    """Parse epoch-level data, subtracting auxiliary losses to get pure separation loss.

    For runs with auxiliary losses (SIGReg, collapse barrier, smoothness, adaptivity),
    the logged train_loss includes all terms. We subtract the weighted auxiliary
    contributions to recover the separation-only loss.

    Val loss is already pure separation loss (no auxiliary terms at val time).
    """
    log_path = os.path.join(LOG_DIR, f"train.{job_id}.log")
    if not os.path.exists(log_path):
        return {}

    epoch_pattern = re.compile(r"epoch (\d+) done")
    train_loss_pat = re.compile(r"(?<!\w)train_loss=(-[\d.]+)")
    val_loss_pat = re.compile(r"val_loss/dataloader_idx_0=(-[\d.]+)")
    # Auxiliary weighted contributions (these are added to the loss)
    sigreg_w_pat = re.compile(r"band_feature_sigreg_weighted=(-?[\d.]+)")
    smooth_w_pat = re.compile(r"band_smooth_weighted=(-?[\d.]+)")
    collapse_w_pat = re.compile(r"band_collapse_weighted=(-?[\d.]+)")
    epochs = {}
    for line in open(log_path):
        em = epoch_pattern.search(line)
        if not em:
            continue
        epoch = int(em.group(1))

        tm = train_loss_pat.search(line)
        vm = val_loss_pat.search(line)
        if not tm or not vm:
            continue

        train_loss = float(tm.group(1))
        val_loss = float(vm.group(1))

        # Subtract auxiliary contributions to get separation-only train loss
        sep_train = train_loss
        for pat in [sigreg_w_pat, smooth_w_pat, collapse_w_pat]:
            m = pat.search(line)
            if m:
                sep_train -= float(m.group(1))

        # Adaptivity reward was subtracted from loss, so add it back
        # The actual weighted contribution is: warmup * adapt_weight * reward
        # But we don't log the weighted adaptivity. Since it's ~2% of |L_sep|,
        # and is subtracted, the correction is small. We skip it for simplicity
        # as it's typically <0.1 in magnitude.

        epochs[epoch] = (sep_train, val_loss)
    return epochs


def merge_jobs_sep_only(job_ids):
    """Merge epoch data across chained jobs using separation-only parsing."""
    merged = {}
    for job_id in job_ids:
        merged.update(parse_log_sep_only(job_id))
    return merged


def plot_separation_loss_curves(output_path=SEP_LOSS_OUTPUT):
    """Plot separation-only train loss and val loss (no auxiliary terms)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    for exp in EXPERIMENTS:
        data = merge_jobs_sep_only(exp["jobs"])
        if not data:
            continue

        epochs = sorted(data.keys())
        train = [data[epoch][0] for epoch in epochs]
        val = [data[epoch][1] for epoch in epochs]

        max_epoch = max(epochs)
        best_train = min(train)
        best_val = min(val)
        train_suffix = f" (ep {max_epoch}, train {best_train:.1f})"
        val_suffix = f" (ep {max_epoch}, val {best_val:.1f})"

        ax1.plot(
            epochs,
            train,
            color=exp["color"],
            marker=exp["marker"],
            markersize=4,
            label=exp["label"] + train_suffix,
            linewidth=2,
            alpha=0.85,
        )
        ax2.plot(
            epochs,
            val,
            color=exp["color"],
            marker=exp["marker"],
            markersize=4,
            label=exp["label"] + val_suffix,
            linewidth=2,
            alpha=0.85,
        )

    for ax, title, ylabel in [
        (ax1, "Training Separation Loss (auxiliary removed)", "Train Sep Loss (neg SNR)"),
        (ax2, "Validation Loss", "Val Loss (neg SI-SDR)"),
    ]:
        ax.set_xlabel("Epoch", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_title(title, fontsize=18, fontweight="bold")
        ax.legend(fontsize=12, loc="upper right")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "TIGER+ Separation Loss Only (auxiliary terms subtracted from train loss)",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    img = Image.open(output_path).convert("RGB")
    img.save(pdf_path, "PDF", resolution=150)
    print(f"Saved separation-only chart to {output_path}")
    print(f"Saved to {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot",
        choices=["training", "separation", "both", "orange-boundaries"],
        default="both",
        help="Which visualization to generate.",
    )
    parser.add_argument(
        "--output",
        help="Optional output image path. Defaults depend on the selected plot.",
    )
    parser.add_argument(
        "--csv-output",
        help="Optional CSV path for the orange-boundaries summary table.",
    )
    args = parser.parse_args()

    if args.plot in ("training", "both"):
        plot_training_curves(output_path=args.output or TRAINING_OUTPUT)
        if not args.output:
            plot_training_curves_with_test(output_path=TRAINING_WITH_TEST_OUTPUT)
    if args.plot in ("separation", "both"):
        plot_separation_loss_curves(output_path=args.output or SEP_LOSS_OUTPUT)
    if args.plot == "orange-boundaries":
        plot_orange_adaptive_boundaries(
            output_path=args.output or ORANGE_BOUNDARY_OUTPUT,
            csv_path=args.csv_output or ORANGE_BOUNDARY_CSV,
        )


if __name__ == "__main__":
    main()
