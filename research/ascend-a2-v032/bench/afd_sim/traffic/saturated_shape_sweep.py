#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Does arrival SHAPE move the per-card-efficient ratio, holding the shape's
request-size sample fixed? For each shape, binary-search the highest rate
each topology sustains at a target attainment -- the same method
`ratio.py`'s `sustainable()` uses for Poisson -- then see where per-card
goodput peaks across topologies, for that shape.

Rescaling a shape's arrival times uniformly changes its rate without
changing its relative burstiness (coefficient of variation of inter-arrival
gaps is scale-invariant), so this isolates arrival shape from "how much
demand happened to show up in one fixed window" -- which is what the
`burstiness_control.py` first pass conflated. See TRAFFIC.md's "Isolating
burstiness" section for why that first pass is retracted as a measure of the
per-card-optimal ratio, kept only as the method lesson.

    python3 -m afd_sim.traffic.saturated_shape_sweep \
        --costs costs_postfix.json --burstgpt /path/BurstGPT_1.csv \
        --start 885600 --end 889200 --out shape_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import random

from afd_sim.costs import CostModel
from afd_sim.serve import Arrival
from afd_sim.traffic.burstiness_control import clustered_times, poisson_times
from afd_sim.traffic.loaders import clip, load_burstgpt
from afd_sim.traffic.replay import score_topology

STEPS = 10


def sustainable_per_card(costs, template_times, tokens, attention, low=0.1, high=400.0):
    """Highest rate meeting 95% attainment, found by uniformly rescaling
    `template_times` (base rate = N / template_times[-1])."""
    base_rate = len(template_times) / template_times[-1]
    best = None
    for _ in range(STEPS):
        mid = (low + high) / 2
        factor = mid / base_rate
        times = [t / factor for t in template_times]
        arrivals = [Arrival(t, p, o) for t, (p, o) in zip(times, tokens, strict=True)]
        dur = times[-1]
        score = score_topology(costs, arrivals, dur, attention)
        if score.attainment >= 0.95:
            low, best = mid, score
        else:
            high = mid
    return best


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--costs", required=True)
    p.add_argument("--burstgpt", required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--max-attention", type=int, default=12)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(args.costs, encoding="utf-8") as source:
        costs = CostModel.from_json(source.read())
    rows = load_burstgpt(args.burstgpt)
    win = [
        (t - args.start, clip(prompt, 1800), clip(out, 450))
        for t, prompt, out in rows
        if args.start <= t < args.end
    ]
    real_times = sorted(t for t, _, _ in win)
    tokens = [(prompt, out) for _, prompt, out in win]
    n = len(win)
    base_rate = n / real_times[-1]
    rng = random.Random(args.seed)

    shapes = {
        "real_timing": real_times,
        "poisson": sorted(poisson_times(n, base_rate, random.Random(args.seed + 1))),
        "clustered": sorted(
            clustered_times(n, base_rate, random.Random(args.seed + 2))
        ),
    }

    out_rows = []
    for name, template in shapes.items():
        shuffled = tokens[:]
        rng.shuffle(shuffled)
        for a in range(1, args.max_attention + 1):
            score = sustainable_per_card(costs, template, shuffled, a)
            if score is None:
                continue
            out_rows.append(
                {
                    "shape": name,
                    "A": a,
                    "sustainable_rate_rps": round(
                        score.goodput_rps / score.attainment, 3
                    ),
                    "attainment": round(score.attainment, 4),
                    "goodput_per_card": round(score.goodput_per_card, 4),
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
