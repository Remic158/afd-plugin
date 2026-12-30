#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""data/*.csv -> fig-*.pdf and fig-*.png. Mirrors figures/motivation/plot.py's style."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
# Vendored from figures/motivation/palette.py (project-files, not in this repo)
# so this script has no path dependency outside the repo. Keep in sync by hand.
NAVY, SKY, RED = "#376795", "#72BCD5", "#E76254"
INK, GRID = "#1A1A1A", "#DDDDDD"
COLUMN_IN = 3.34
RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.handlelength": 1.4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}

plt.rcParams.update(RC)


def read(name):
    return list(csv.DictReader(open(HERE / "data" / name)))


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)


def rate_over_time():
    """Real traffic varies a lot: Azure within an hour, BurstGPT over months."""
    az = read("azure_rate.csv")
    bg = read("burstgpt_rate.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_IN * 2.05, 1.7), layout="constrained")
    t = [float(r["t_min"]) for r in az]
    rate = [float(r["rate_rps"]) for r in az]
    axes[0].plot(t, rate, color=NAVY, lw=1.1)
    axes[0].set(xlabel="Time (min)", ylabel="Offered rate (req/s)",
                title="(a) Azure conv. trace, 1 hour", xlim=(0, 58))
    t2 = [float(r["t_days"]) for r in bg]
    rate2 = [float(r["rate_rps"]) for r in bg]
    axes[1].plot(t2, rate2, color=RED, lw=0.6)
    axes[1].set(xlabel="Time (days)", ylabel="Offered rate (req/s)",
                title="(b) BurstGPT$_1$, 61 days", xlim=(0, 61), yscale="log")
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    save(fig, "fig-rate-over-time")


def burstiness_vs_ratio():
    """Same mean rate, same request-size sample: only arrival shape varies."""
    rows = read("burstiness_sweep.csv")
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    labels = {
        "poisson_same_rate": ("Poisson (CV=1.0)", NAVY, "-"),
        "clustered_same_rate": ("Clustered (CV=5.5)", SKY, "--"),
        "real_timing": ("Real BurstGPT timing (CV=20.1)", RED, (0, (1, 1))),
    }
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_IN * 2.05, 1.9), layout="constrained")

    # (a) per-card goodput vs A: the optimum barely moves
    for cond, (label, color, ls) in labels.items():
        pts = sorted(by_cond[cond], key=lambda r: int(r["A"]))
        a = [int(p["A"]) for p in pts]
        pc = [float(p["goodput_per_card"]) for p in pts]
        axes[0].plot(a, pc, color=color, ls=ls, lw=1.3, label=label)
        best_i = max(range(len(pc)), key=lambda i: pc[i])
        axes[0].scatter([a[best_i]], [pc[best_i]], color=color, s=14, zorder=5)
    axes[0].set(xlabel="Attention cards A (F=1)", ylabel="Goodput/card (tok. req/s)",
                title="(a) Per-card optimum is stable", xticks=range(2, 13, 2))
    axes[0].grid(axis="y", color=GRID, lw=0.5)
    axes[0].set_axisbelow(True)
    axes[0].legend(loc="upper right", fontsize=6)

    # (b) attainment vs A: how much capacity is needed shifts a lot
    for cond, (label, color, ls) in labels.items():
        pts = sorted(by_cond[cond], key=lambda r: int(r["A"]))
        a = [int(p["A"]) for p in pts]
        att = [float(p["attainment"]) * 100 for p in pts]
        axes[1].plot(a, att, color=color, ls=ls, lw=1.3, label=label)
    axes[1].axhline(95, color=INK, lw=0.6, ls=":")
    axes[1].text(2, 96.5, "95% target", fontsize=6, color=INK)
    axes[1].set(xlabel="Attention cards A (F=1)", ylabel="SLO attainment (%)",
                title="(b) Capacity needed shifts a lot", xticks=range(2, 13, 2), ylim=(0, 105))
    axes[1].grid(axis="y", color=GRID, lw=0.5)
    axes[1].set_axisbelow(True)
    save(fig, "fig-burstiness-vs-ratio")


if __name__ == "__main__":
    rate_over_time()
    burstiness_vs_ratio()
