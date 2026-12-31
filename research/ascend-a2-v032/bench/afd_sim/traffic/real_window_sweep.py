#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Slice real trace windows (as-is, no rate scaling) and sweep topologies.

    python3 -m afd_sim.traffic.real_window_sweep \
        --costs costs_postfix.json --azure /path/AzureLLMInferenceTrace_conv.csv \
        --burstgpt /path/BurstGPT_1.csv --out results.json

Headline finding from running this (2026-12-30): at native Azure-trace prompt
sizes (median ~1000 tokens, far above the 128 used everywhere else in this
project), TTFT attainment never reaches 95% at ANY topology up to 12:1 -- the
256-row prefill-dispatch cap, not the A:F ratio, is the bottleneck. See
TRAFFIC.md.
"""

from __future__ import annotations

import argparse
import json

from afd_sim.costs import CostModel
from afd_sim.serve import Arrival
from afd_sim.traffic.loaders import clip, load_azure_conv, load_burstgpt
from afd_sim.traffic.replay import (
    best_by_attainment,
    best_by_per_card_goodput,
    cv_of_gaps,
    sweep_topologies,
)


def window_arrivals(rows, start, end, prompt_cap=1800, output_cap=450):
    return [
        Arrival(t - start, clip(p, prompt_cap), clip(o, output_cap))
        for t, p, o in rows
        if start <= t < end
    ]


def run(costs: CostModel, rows, start: float, end: float, name: str) -> dict:
    arrivals = window_arrivals(rows, start, end)
    window_s = end - start
    scores = sweep_topologies(costs, arrivals, window_s, range(1, 13))
    return {
        "name": name,
        "n": len(arrivals),
        "offered_rate_rps": round(len(arrivals) / window_s, 3) if window_s else 0.0,
        "cv_gaps": cv_of_gaps([a.t for a in arrivals]),
        "min_cards_for_95pct_slo": best_by_attainment(scores),
        "best_ratio_by_per_card_goodput": best_by_per_card_goodput(scores),
        "per_a": {
            s.attention: {
                "attainment": round(s.attainment, 4),
                "goodput_rps": round(s.goodput_rps, 3),
                "goodput_per_card": round(s.goodput_per_card, 4),
                "extrapolated": s.extrapolated,
            }
            for s in scores
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--costs", required=True)
    p.add_argument("--azure", help="path to AzureLLMInferenceTrace_conv.csv")
    p.add_argument("--burstgpt", help="path to BurstGPT_1.csv")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(args.costs, encoding="utf-8") as source:
        costs = CostModel.from_json(source.read())
    results = []

    if args.azure:
        azure = load_azure_conv(args.azure)
        bin_s = 120.0
        nb = int(azure[-1][0] // bin_s)
        counts = [
            (i, len([1 for t, _, _ in azure if i * bin_s <= t < (i + 1) * bin_s]))
            for i in range(nb)
        ]
        busiest = max(counts, key=lambda c: c[1])[0]
        quietest = min((c for c in counts if c[1] > 5), key=lambda c: c[1])[0]
        mid = sorted(counts, key=lambda c: c[1])[len(counts) // 2][0]
        for label, idx in [
            ("azure_busiest_2min", busiest),
            ("azure_quietest_2min", quietest),
            ("azure_median_2min", mid),
        ]:
            results.append(run(costs, azure, idx * bin_s, (idx + 1) * bin_s, label))

    if args.burstgpt:
        burst = load_burstgpt(args.burstgpt)
        for label, s, e in [
            ("burstgpt_busiest_hour", 846000.0, 849600.0),
            ("burstgpt_quiet_hour", 1591200.0, 1594800.0),
        ]:
            results.append(run(costs, burst, s, e, label))

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
