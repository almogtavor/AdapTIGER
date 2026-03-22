#!/usr/bin/env python3
"""Plot training and validation loss from TIGER training logs.

Supports multiple runs for learning-rate comparison.
"""

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Each run is a dict with a label, list of log files (merged by epoch), and colors.
RUNS = [
    {
        "label": "lr=1e-3",
        "logs": ["logs/train.157735.log", "logs/train.167037.log"],
        "train_color": "#2196F3",
        "val_color": "#FF5722",
    },
    {
        "label": "lr=5e-4",
        "logs": ["logs/train.167038.log"],
        "train_color": "#4CAF50",
        "val_color": "#E91E63",
    },
]


def extract_epochs(logfiles):
    """Extract per-epoch metrics from one or more training log files."""
    seen = {}
    for logfile in logfiles:
        with open(logfile, errors="ignore") as f:
            text = f.read()
        pattern = (
            r"\[TRAIN\] epoch (\d+) done.*?"
            r"val_loss/dataloader_idx_0=(-[\d.]+).*?"
            r"lr=([\d.]+).*?"
            r"train_loss_epoch=(-[\d.]+)"
        )
        for ep, val, lr, train in re.findall(pattern, text):
            ep = int(ep)
            if ep not in seen:
                seen[ep] = (float(train), float(val), float(lr))
    return seen


def main():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[3, 1],
                                    sharex=True, gridspec_kw={"hspace": 0.08})

    for run in RUNS:
        data = extract_epochs(run["logs"])
        if not data:
            print(f"No data for {run['label']}, skipping.")
            continue

        epochs = sorted(data.keys())
        train_sisdr = [-data[e][0] for e in epochs]
        val_sisdr = [-data[e][1] for e in epochs]
        lr_vals = [data[e][2] for e in epochs]

        label = run["label"]
        ax1.plot(epochs, train_sisdr, label=f"Train ({label})",
                 color=run["train_color"], linewidth=1.5)
        ax1.plot(epochs, val_sisdr, label=f"Val ({label})",
                 color=run["val_color"], linewidth=1.5)

        # Mark best val epoch per run
        best_ep = min(epochs, key=lambda e: data[e][1])
        best_val = -data[best_ep][1]
        ax1.axvline(best_ep, color=run["val_color"], linestyle="--", alpha=0.4)
        ax1.annotate(f"{best_val:.1f} dB @ ep {best_ep}",
                     xy=(best_ep, best_val), fontsize=7,
                     color=run["val_color"], ha="left",
                     xytext=(best_ep + 1, best_val + 0.3))

        # LR subplot
        ax2.plot(epochs, lr_vals, label=label, linewidth=1.5)

        print(f"[{label}] epochs {epochs[0]}–{epochs[-1]} ({len(epochs)} total)  "
              f"best val SI-SDR: {best_val:.3f} dB @ epoch {best_ep}  "
              f"final val: {val_sisdr[-1]:.3f} dB")

    ax1.set_ylabel("SI-SDR (dB) ↑")
    ax1.set_title("TIGER Training — Learning Rate Comparison")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Learning Rate")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    out = "loss_chart.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
