#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Isolate arrival-burstiness from offered rate and request size.

Takes one real window's (prompt, output) token samples and replays them under
three arrival-time shapes at the SAME mean rate: the window's own real
timing, a Poisson process (CV=1), and a clustered on/off process. Only the
arrival shape differs between conditions -- the token-size sample is the same
multiset, reshuffled, each time.

    python3 -m afd_sim.traffic.burstiness_control \
        --costs costs_postfix.json --burstgpt /path/BurstGPT_1.csv \
        --start 885600 --end 889200 --scale 24 --out burstiness_sweep.csv

Headline finding from running this (2026-12-30): at a fixed ~30 req/s and a
fixed request-size sample, the per-card-optimal topology barely moves between
Poisson, clustered and real-trace timing (A=7-8 in all three) -- but the
smallest deployment that reaches 95% SLO attainment at that rate goes from
A=8 (Poisson) to beyond A=12 (the real trace's own, much burstier, timing).
Burstiness mostly changes how big the pool must be, not what split is most
efficient once it is that big. See TRAFFIC.md.
"""

from __future__ import annotations

import argparse
import csv
import random

from afd_sim.costs import CostModel
from afd_sim.serve import Arrival
from afd_sim.traffic.loaders import clip, load_burstgpt
from afd_sim.traffic.replay import cv_of_gaps, sweep_topologies


def poisson_times(n: int, rate_rps: float, rng: random.Random) -> list[float]:
    t = 0.0
    out = []
    for _ in range(n):
        t += rng.expovariate(rate_rps)
        out.append(t)
    return out


def clustered_times(
    n: int,
    rate_rps: float,
    rng: random.Random,
    burst_size: int = 40,
    idle_factor: float = 8.0,
) -> list[float]:
    """On/off process: tight bursts of `burst_size` arrivals, then an idle
    gap, sized so the long-run mean rate still matches `rate_rps`."""
    out: list[float] = []
    t = 0.0
    avg_gap = 1.0 / rate_rps
    tight_gap = avg_gap / idle_factor
    while len(out) < n:
        for _ in range(burst_size):
            if len(out) >= n:
                break
            t += rng.expovariate(1.0 / tight_gap)
            out.append(t)
        cycle_target = burst_size * avg_gap
        t += max(cycle_target - tight_gap * burst_size, avg_gap)
    return out[:n]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--costs", required=True)
    p.add_argument("--burstgpt", required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument(
        "--scale", type=float, default=1.0, help="compress gaps by this factor"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.costs, encoding="utf-8") as source:
        costs = CostModel.from_json(source.read())
    rows = load_burstgpt(args.burstgpt)
    win = [
        (t - args.start, clip(prompt, 1800), clip(out, 450))
        for t, prompt, out in rows
        if args.start <= t < args.end
    ]
    real_times = [t / args.scale for t, _, _ in win]
    tokens = [(prompt, out) for _, prompt, out in win]
    window_s = (args.end - args.start) / args.scale
    rate = len(win) / window_s
    rng = random.Random(args.seed)

    conditions = {
        "real_timing": real_times,
        "poisson_same_rate": poisson_times(
            len(win), rate, random.Random(args.seed + 1)
        ),
        "clustered_same_rate": clustered_times(
            len(win), rate, random.Random(args.seed + 2)
        ),
    }

    out_rows = []
    for name, times in conditions.items():
        times = sorted(times)
        dur = times[-1] if times else window_s
        shuffled = tokens[:]
        rng.shuffle(shuffled)
        arrivals = [
            Arrival(t, prompt, out)
            for t, (prompt, out) in zip(times, shuffled, strict=True)
        ]
        cv = cv_of_gaps(times)
        for score in sweep_topologies(costs, arrivals, dur, range(1, 13)):
            out_rows.append(
                {
                    "condition": name,
                    "cv_gaps": round(cv, 3),
                    "A": score.attention,
                    "attainment": round(score.attainment, 4),
                    "goodput_rps": round(score.goodput_rps, 3),
                    "goodput_per_card": round(score.goodput_per_card, 4),
                    "extrapolated": ";".join(score.extrapolated),
                }
            )

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
