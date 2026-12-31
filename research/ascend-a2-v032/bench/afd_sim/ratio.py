#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Goodput and SLO attainment against the A:F ratio, from a calibrated model.

    python3 -m afd_sim.ratio --costs costs.json --topology 2:2 --topology 14:2 \
        --max-num-seqs 16 --max-num-batched-tokens 256 --kv-tokens 174720 \
        --prompt-tokens 128 --output-tokens 32 --slo-ttft 1.0 --slo-tpot 0.4 \
        --ttft-overhead 0.0
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from typing import Any

import analyze

from afd_sim.costs import CostModel, StepLoad
from afd_sim.serve import Deployment, poisson, simulate

RATE_SEARCH_STEPS = 12


def saturated_tokens_per_card(
    costs: CostModel, attention: int, ffn: int, batch: int, context: float
) -> float:
    """Decode tokens/s per card with every Attention slot full, no queueing."""
    load = StepLoad(attention, ffn, batch, batch * attention, batch * context)
    return batch * attention / costs.step_seconds(load) / (attention + ffn)


def best_ratio(
    costs: CostModel, batch: int, context: float, max_attention: int, ffn: int = 1
) -> int:
    """Attention size that maximises saturated throughput per card at this FFN."""
    return max(
        range(1, max_attention + 1),
        key=lambda a: saturated_tokens_per_card(costs, a, ffn, batch, context),
    )


def evaluate(
    deployment: Deployment,
    costs: CostModel,
    rate_rps: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    arrivals = poisson(
        rate_rps,
        args.duration,
        args.prompt_tokens,
        args.output_tokens,
        args.seed,
        args.geometric_output,
    )
    slo = {"ttft_s": args.slo_ttft, "tpot_s": args.slo_tpot}
    records = simulate(
        deployment, costs, arrivals, args.ttft_overhead, rate_rps, args.duration, slo
    )
    requests = records[1:]
    good = sum(analyze.meets_slo(r, slo) for r in requests)
    ttfts = [analyze.ttft(r) or math.nan for r in requests]
    return {
        "topology": f"{deployment.attention}:{deployment.ffn}",
        "ratio": deployment.attention / deployment.ffn,
        "rate_rps": rate_rps,
        "slo_attainment": good / len(requests) if requests else math.nan,
        "goodput_rps": good / args.duration,
        "goodput_rps_per_card": good / args.duration / deployment.cards,
        "ttft_p99": analyze.quantile(ttfts, 0.99),
        "extrapolated": records[0]["extrapolated"],
        "assumed": records[0]["assumed_parameters"],
    }


def sustainable(
    deployment: Deployment, costs: CostModel, args: argparse.Namespace
) -> dict[str, Any] | None:
    """Highest offered rate that still meets the attainment target."""
    low, high, best = 0.0, args.max_rate, None
    for _ in range(RATE_SEARCH_STEPS):
        middle = (low + high) / 2
        result = evaluate(deployment, costs, middle, args)
        if result["slo_attainment"] >= args.attainment:
            low, best = middle, result
        else:
            high = middle
    return best


def over_seeds(
    deployment: Deployment, costs: CostModel, args: argparse.Namespace
) -> dict[str, Any]:
    """Average the sustainable rate over arrival realizations.

    One realization is not enough: at these rates the seed moves per-card goodput
    by about 1%, which is the same size as the difference between neighbouring
    ratios near the optimum. Reporting a single seed invites reading a peak into
    noise, so the spread is reported beside the mean.
    """
    runs = []
    base = args.seed
    for index in range(args.seeds):
        args.seed = base + index * 17
        found = sustainable(deployment, costs, args)
        if found:
            runs.append(found)
    args.seed = base
    if not runs:
        return {
            "topology": f"{deployment.attention}:{deployment.ffn}",
            "goodput_rps": 0.0,
        }
    out = dict(runs[-1])
    for key in ("rate_rps", "goodput_rps", "goodput_rps_per_card", "slo_attainment"):
        out[key] = statistics.mean(r[key] for r in runs)
    spread = [r["goodput_rps_per_card"] for r in runs]
    out["goodput_rps_per_card_stdev"] = (
        statistics.stdev(spread) if len(spread) > 1 else 0.0
    )
    out["seeds"] = len(runs)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--topology", action="append", required=True, help="A:F")
    parser.add_argument("--max-num-seqs", type=int, required=True)
    parser.add_argument("--max-num-batched-tokens", type=int, required=True)
    parser.add_argument("--kv-tokens", type=int, required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--geometric-output", action="store_true")
    parser.add_argument("--slo-ttft", type=float, required=True)
    parser.add_argument("--slo-tpot", type=float, required=True)
    parser.add_argument(
        "--ttft-overhead",
        type=float,
        required=True,
        help="first-token time beyond the prefill steps, seconds",
    )
    parser.add_argument("--attainment", type=float, default=0.99)
    parser.add_argument("--max-rate", type=float, default=100.0)
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--seeds",
        type=int,
        default=8,
        help="arrival realizations to average; 1 reports a single seed and its "
        "noise will swamp differences between neighbouring ratios",
    )
    args = parser.parse_args()
    with open(args.costs, encoding="utf-8") as fh:
        costs = CostModel.from_json(fh.read())
    for text in args.topology:
        attention, ffn = (int(x) for x in text.split(":"))
        deployment = Deployment(
            attention,
            ffn,
            args.max_num_seqs,
            args.max_num_batched_tokens,
            args.kv_tokens,
        )
        print(json.dumps(over_seeds(deployment, costs, args)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
