#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""data/*.csv -> fig-*.pdf and fig-*.png. Mirrors figures/motivation/plot.py's style."""

import csv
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
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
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
    fig, axes = plt.subplots(
        1, 2, figsize=(COLUMN_IN * 2.05, 1.7), layout="constrained"
    )
    t = [float(r["t_min"]) for r in az]
    rate = [float(r["rate_rps"]) for r in az]
    axes[0].plot(t, rate, color=NAVY, lw=1.1)
    axes[0].set(
        xlabel="Time (min)",
        ylabel="Offered rate (req/s)",
        title="(a) Azure conv. trace, 1 hour",
        xlim=(0, 58),
    )
    t2 = [float(r["t_days"]) for r in bg]
    rate2 = [float(r["rate_rps"]) for r in bg]
    axes[1].plot(t2, rate2, color=RED, lw=0.6)
    axes[1].set(
        xlabel="Time (days)",
        ylabel="Offered rate (req/s)",
        title="(b) BurstGPT$_1$, 61 days",
        xlim=(0, 61),
        yscale="log",
    )
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    save(fig, "fig-rate-over-time")


def burstiness_vs_ratio():
    """Each topology at ITS OWN sustained 95%-attainment rate (ratio.py's
    method, applied to real/clustered shapes, not just Poisson): does arrival
    shape move where per-card efficiency peaks? (shape_sweep.csv; supersedes
    an earlier, retracted fixed-demand reading -- see TRAFFIC.md.)"""
    rows = read("shape_sweep.csv")
    by_shape = defaultdict(list)
    for r in rows:
        by_shape[r["shape"]].append(r)
    labels = {
        "poisson": ("Poisson (CV$\\approx$1)", NAVY, "-"),
        "clustered": ("Clustered (CV$\\approx$5.5)", SKY, "--"),
        "real_timing": ("Real BurstGPT timing (CV$\\approx$20)", RED, (0, (1, 1))),
    }
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.1), layout="constrained")
    for shape, (label, color, ls) in labels.items():
        pts = sorted(by_shape[shape], key=lambda r: int(r["A"]))
        a = [int(p["A"]) for p in pts]
        pc = [float(p["goodput_per_card"]) for p in pts]
        ax.plot(a, pc, color=color, ls=ls, lw=1.4, label=label)
    ax.set(
        xlabel="Attention cards A (F=1), each at its own sustained rate",
        ylabel="Goodput/card at 95% SLO (tok. req/s)",
        title="Burstier traffic widens the efficient ratio",
        xticks=range(2, 13, 2),
    )
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=6)
    save(fig, "fig-burstiness-vs-ratio")


def pool_size_over_time():
    """Minimum attention-card pool for 95% attainment, hour by hour, at
    BurstGPT's own native timing -- no rate scaling. Fixed 128/32 tokens
    isolates this from the separate prefill-cap limitation (own section in
    TRAFFIC.md); real-size requests mostly hit that cap instead, which is
    why this uses the fixed-size run, not the real-size one."""
    rate = read("burstgpt_rate.csv")
    pool = read("burstgpt_pool_size_over_time_fixedtok.csv")
    fig, axes = plt.subplots(
        2, 1, figsize=(COLUMN_IN * 1.5, 2.6), sharex=True, layout="constrained"
    )
    t_r = [float(r["t_days"]) for r in rate]
    rate_r = [float(r["rate_rps"]) for r in rate]
    axes[0].plot(t_r, rate_r, color=RED, lw=0.5)
    axes[0].set(
        ylabel="Offered rate\n(req/s)",
        title="(a) BurstGPT$_1$'s own traffic",
        yscale="log",
    )

    t_p = [float(r["hour"]) / 24 for r in pool]
    needed = [int(r["min_cards_for_95pct"]) for r in pool]
    axes[1].plot(t_p, needed, color=NAVY, lw=0.6)
    axes[1].set(
        xlabel="Time (days)",
        ylabel="Attention cards\nneeded (F=1)",
        title="(b) Minimum pool for 95% SLO, fixed 128/32-token requests",
        xlim=(0, 61),
    )
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    save(fig, "fig-pool-size-over-time")


if __name__ == "__main__":
    rate_over_time()
    burstiness_vs_ratio()
    pool_size_over_time()
