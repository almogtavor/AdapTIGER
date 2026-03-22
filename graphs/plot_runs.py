import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re
import sys

jobs = {
    '181055': 'Baseline',
    '181056': 'Adaptive+BandMix',
    '181057': 'Router-Warmup',
    '181058': 'BandMix',
}

colors = {
    'Baseline': '#333333',
    'BandMix': '#2196F3',
    'Adaptive+BandMix': '#FF9800',
    'Router-Warmup': '#E91E63',
}

markers = {
    'Baseline': 's',
    'BandMix': 'o',
    'Adaptive+BandMix': '^',
    'Router-Warmup': 'D',
}

fig, ax = plt.subplots(figsize=(10, 6))

for job_id, label in jobs.items():
    log_path = f'logs/train.{job_id}.log'
    epochs = []
    vals = []
    try:
        with open(log_path) as f:
            for line in f:
                m = re.search(r"Epoch (\d+),.*reached (-?\d+\.\d+)", line)
                if m:
                    epochs.append(int(m.group(1)))
                    vals.append(float(m.group(2)))
    except FileNotFoundError:
        continue

    if epochs:
        ax.plot(epochs, vals,
                color=colors[label], marker=markers[label],
                linewidth=2.5, markersize=8, label=label, zorder=3)
        # Annotate last point
        ax.annotate(f'{vals[-1]:.3f}', (epochs[-1], vals[-1]),
                    textcoords="offset points", xytext=(10, 5),
                    fontsize=9, color=colors[label], fontweight='bold')

ax.set_xlabel('Epoch', fontsize=13)
ax.set_ylabel('Validation Loss (neg SI-SDR, lower = better)', fontsize=13)
ax.set_title('TIGER Adaptive Boundaries — Round 3b Training Curves', fontsize=14, fontweight='bold')
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3)
ax.invert_yaxis()  # more negative = better, so invert so "better" is up

plt.tight_layout()
plt.savefig('round3b_curves.png', dpi=150)
print('Saved to round3b_curves.png')
