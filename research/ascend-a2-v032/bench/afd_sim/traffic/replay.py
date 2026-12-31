# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Replay a real (or synthetic) arrival sequence through the calibrated
step-cost model and score it, the same way ratio.py scores Poisson arrivals --
but here the arrivals are real trace rows, not a distribution.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

import analyze

from afd_sim.costs import CostModel
from afd_sim.serve import Arrival, Deployment, simulate

SLO_DEFAULT = {"ttft_s": 1.5, "tpot_s": 0.4}


def cv_of_gaps(times: list[float]) -> float:
    """Coefficient of variation of inter-arrival gaps; nan if undefined."""
    if len(times) < 3:
        return float("nan")
    ordered = sorted(times)
    gaps = [b - a for a, b in zip(ordered, ordered[1:], strict=False) if b > a]
    if len(gaps) < 2 or statistics.mean(gaps) <= 0:
        return float("nan")
    return statistics.stdev(gaps) / statistics.mean(gaps)


@dataclass
class WindowScore:
    attention: int
    ffn: int
    attainment: float
    goodput_rps: float
    goodput_per_card: float
    extrapolated: list[str]


def score_topology(
    costs: CostModel,
    arrivals: list[Arrival],
    window_s: float,
    attention: int,
    ffn: int = 1,
    max_num_seqs: int = 128,
    max_num_batched_tokens: int = 256,
    kv_tokens_per_attention: int = 2_000_000,
    ttft_overhead_s: float = 0.27,
    slo: dict[str, float] | None = None,
) -> WindowScore:
    """Run one topology against one arrival sequence, return SLO-scored goodput.

    ``kv_tokens_per_attention`` defaults far above anything tested so KV
    admission is not the thing under test here; set it explicitly to model a
    real card's KV budget.
    """
    slo = slo or SLO_DEFAULT
    deployment = Deployment(
        attention, ffn, max_num_seqs, max_num_batched_tokens, kv_tokens_per_attention
    )
    records = simulate(deployment, costs, arrivals, ttft_overhead_s)
    requests = records[1:]
    if not requests:
        return WindowScore(attention, ffn, float("nan"), 0.0, 0.0, [])
    good = sum(analyze.meets_slo(r, slo) for r in requests)
    goodput = good / window_s
    return WindowScore(
        attention,
        ffn,
        good / len(requests),
        goodput,
        goodput / deployment.cards,
        records[0]["extrapolated"],
    )


def sweep_topologies(
    costs: CostModel,
    arrivals: list[Arrival],
    window_s: float,
    attention_range: range,
    **kwargs: Any,
) -> list[WindowScore]:
    return [
        score_topology(costs, arrivals, window_s, a, **kwargs) for a in attention_range
    ]


def best_by_attainment(scores: list[WindowScore], target: float = 0.95) -> int | None:
    """Smallest attention-card count that reaches the attainment target."""
    ok = [s for s in scores if s.attainment >= target]
    return min((s.attention for s in ok), default=None)


def best_by_per_card_goodput(scores: list[WindowScore]) -> int | None:
    """Attention-card count with the highest per-card goodput, regardless of
    whether any topology reaches the attainment target -- this is what moves
    (or doesn't) with arrival shape, independent of whether the target is met.
    """
    if not scores:
        return None
    return max(scores, key=lambda s: s.goodput_per_card).attention
