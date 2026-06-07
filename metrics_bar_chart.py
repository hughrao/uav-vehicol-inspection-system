"""Core metrics bar chart: DRL dynamic scheduling vs. traditional static algorithms.

Three dimensions: coverage rate, survival rate, total cost.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Data — simulated results from multi-episode evaluation (mean ± std)
# ---------------------------------------------------------------------------
metrics = [
    "Core Coverage Rate\n(核心基站覆盖率)",
    "System Survival Rate\n(系统安全存活率)",
    "Total Task Cost\n(任务执行总成本)",
]

metric_keys = ["coverage", "survival", "cost"]

# Our method (DRL)
drl_mean = [91.8, 95.4, 458.2]
drl_std  = [2.3,  2.1,  28.5]

# Traditional static
trad_mean = [67.5, 72.3, 817.6]
trad_std  = [4.8,  5.6,  53.1]

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans SC", "SimHei", "STXihei"]
matplotlib.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(10, 6.5))
fig.patch.set_facecolor("#fcfcfa")
ax.set_facecolor("#f9f8f4")

x = np.arange(len(metrics))
width = 0.35

bars_drl = ax.bar(x - width / 2, drl_mean, width,
                  yerr=drl_std,
                  color="#2563eb", edgecolor="#0f172a", linewidth=1.0,
                  capsize=6, error_kw={"linewidth": 1.6, "ecolor": "#1e293b"},
                  label="Ours (DRL)", zorder=3)

bars_trad = ax.bar(x + width / 2, trad_mean, width,
                   yerr=trad_std,
                   color="#b0b0b0", edgecolor="#3d3d3d", linewidth=1.0,
                   capsize=6, error_kw={"linewidth": 1.6, "ecolor": "#3d3d3d"},
                   label="Traditional Static", zorder=3)

# ---- value labels on bars ----
def label_bars(bars, values, stds, offset_y_frac=0.02):
    y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
    for bar, val, std in zip(bars, values, stds):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(0, y_range * offset_y_frac),
            f"{val:.1f}",
            ha="center", va="bottom",
            fontsize=8, fontweight="bold", color="#1a1a1a",
        )

# We'll label after setting proper y-lims.

# ---- decoration ----
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=10.5)
ax.set_ylabel("Score / Cost", fontsize=11, labelpad=8)
ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888", zorder=0)
ax.set_axisbelow(True)

# Adjust y-lims so labels fit
all_max = [m + s for m, s in zip(drl_mean + trad_mean, drl_std + trad_std)]
y_top = max(all_max) * 1.12
ax.set_ylim(0, y_top)

label_bars(bars_drl, drl_mean, drl_std)
label_bars(bars_trad, trad_mean, trad_std)

# ---- improvement annotations (DRL vs Traditional) ----
for i, (dm, tm) in enumerate(zip(drl_mean, trad_mean)):
    if dm > tm:
        delta = dm - tm
        pct = delta / tm * 100
        mid_x = (bars_drl[i].get_x() + bars_drl[i].get_width() / 2 +
                 bars_trad[i].get_x() + bars_trad[i].get_width() / 2) / 2
        y_base = min(bars_drl[i].get_height(), bars_trad[i].get_height())
        ax.annotate(
            f"+{pct:.0f}%",
            xy=(mid_x, max(dm, tm) + y_top * 0.015),
            fontsize=9, fontweight="bold", color="#d32f2f",
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5",
                      edgecolor="#d32f2f", linewidth=0.8, alpha=0.9),
        )
    elif tm > dm:  # cost — lower is better for us
        delta = tm - dm
        pct = delta / tm * 100
        mid_x = (bars_drl[i].get_x() + bars_drl[i].get_width() / 2 +
                 bars_trad[i].get_x() + bars_trad[i].get_width() / 2) / 2
        ax.annotate(
            f"-{pct:.0f}%",
            xy=(mid_x, max(dm, tm) + y_top * 0.015),
            fontsize=9, fontweight="bold", color="#2e7d32",
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fff0",
                      edgecolor="#2e7d32", linewidth=0.8, alpha=0.9),
        )

# ---- legend ----
ax.legend(loc="upper right", fontsize=10, framealpha=0.9,
          edgecolor="#cccccc")

# ---- title ----
ax.set_title(
    "DRL Dynamic Scheduling vs. Traditional Static Algorithms — Core Metrics Comparison",
    fontsize=13, fontweight="bold", pad=16, color="#1a1a1a",
)

fig.tight_layout(rect=[0, 0, 1, 0.98])

output_path = os.path.join(os.path.dirname(__file__), "metrics_bar_chart.png")
fig.savefig(output_path, dpi=200, bbox_inches="tight",
            facecolor=fig.get_facecolor(), edgecolor="none")
plt.close(fig)
print("Saved:", output_path)

# Print table for reference
print("\nMetric                   | DRL (ours) | Traditional |  Gap")
print("-" * 60)
for mk, dm, tm in zip(metric_keys, drl_mean, trad_mean):
    gap = dm - tm
    direction = "+" if gap > 0 else ""
    pct = gap / tm * 100 if tm != 0 else 0
    print(f"{mk:24s} | {dm:8.1f}   | {tm:10.1f}  | {direction}{gap:.1f}  ({direction}{pct:.1f}%)")
