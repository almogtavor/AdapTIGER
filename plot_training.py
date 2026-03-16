#!/usr/bin/env python3
"""Plot training curves for all TIGER+ experiments from log files."""

import re
import os
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all_jobs_chart.png")

# ── Define experiments ──
# Each experiment: (label, color, marker, list of (job_id, checkpoint_job_id) tuples)
# Jobs in the same experiment are chained (resumed from each other).
# We merge them by keeping the latest data per epoch.
EXPERIMENTS = [
    {
        "label": "Regular TIGER",
        "color": "#2ca02c",
        "marker": "o",
        "jobs": [156483, 157735],
    },
    {
        "label": "Adaptive Boundaries",
        "color": "#d62728",
        "marker": "D",
        "jobs": [175222],
    },
    {
        "label": "Anchor+Offset (Fixed)",
        "color": "#1f77b4",
        "marker": "s",
        "jobs": [175223],
    },
    {
        "label": "Anchor+Offset (Adaptive)",
        "color": "#9467bd",
        "marker": "^",
        "jobs": [175224],
    },
]


def parse_log(job_id):
    """Parse epoch-level data from a training log file."""
    log_path = os.path.join(LOG_DIR, f"train.{job_id}.log")
    if not os.path.exists(log_path):
        return {}

    pattern = re.compile(
        r"epoch (\d+) done.*?"
        r"train_loss=(-[\d.]+).*?"
        r"val_loss/dataloader_idx_0=(-[\d.]+)"
    )

    epochs = {}
    with open(log_path) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                epoch = int(m.group(1))
                train_loss = float(m.group(2))
                val_loss = float(m.group(3))
                epochs[epoch] = (train_loss, val_loss)  # last write wins (dedup DDP)
    return epochs


def merge_jobs(job_ids):
    """Merge epoch data across chained jobs, later jobs override earlier ones."""
    merged = {}
    for jid in job_ids:
        merged.update(parse_log(jid))
    return merged


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    for exp in EXPERIMENTS:
        data = merge_jobs(exp["jobs"])
        if not data:
            continue

        epochs = sorted(data.keys())
        train = [data[e][0] for e in epochs]
        val = [data[e][1] for e in epochs]

        max_epoch = max(epochs)
        best_val = min(val)
        suffix = f" (ep {max_epoch}, val {best_val:.1f})"

        ax1.plot(epochs, train, color=exp["color"], marker=exp["marker"],
                 markersize=4, label=exp["label"] + suffix, linewidth=2, alpha=0.85)
        ax2.plot(epochs, val, color=exp["color"], marker=exp["marker"],
                 markersize=4, label=exp["label"] + suffix, linewidth=2, alpha=0.85)

    for ax, title, ylabel in [(ax1, 'Training Loss', 'Train Loss (neg SI-SDR)'),
                               (ax2, 'Validation Loss', 'Val Loss (neg SI-SDR)')]:
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='lower left')
        ax.grid(True, alpha=0.3)

    fig.suptitle('TIGER+ Training: All Experiments Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT, dpi=150, bbox_inches='tight')
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
