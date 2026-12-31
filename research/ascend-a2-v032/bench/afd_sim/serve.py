# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Step-level simulation of the serving loop, writing the harness's run format.

One iteration is one lockstep pass of every Attention rank, which is how
synchronous AFD runs. Output is the same JSONL that ``replay.py`` writes, so
``analyze.py`` computes TTFT, TPOT, goodput and SLO attainment for simulated and
measured runs with the same code.
"""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from typing import Any

from afd_sim.costs import CostModel, Pipeline, StepLoad

SCHEMA = 1


@dataclass(frozen=True)
class Deployment:
    attention: int
    ffn: int
    # Engine limits. They are launch flags, so they are stated, never defaulted.
    max_num_seqs: int
    max_num_batched_tokens: int
    kv_tokens_per_attention: int

    @property
    def cards(self) -> int:
        return self.attention + self.ffn


@dataclass(frozen=True)
class Arrival:
    t: float
    prompt_tokens: int
    output_tokens: int


@dataclass
class _Request:
    index: int
    arrival: Arrival
    prefilled: int = 0
    token_times: list[float] | None = None

    @property
    def generated(self) -> int:
        return len(self.token_times or ())

    @property
    def context(self) -> int:
        return self.prefilled + self.generated


class _Rank:
    def __init__(self, deployment: Deployment) -> None:
        self.limits = deployment
        self.waiting: deque[_Request] = deque()
        self.running: list[_Request] = []
        self.kv_reserved = 0

    def admit(self) -> None:
        """FCFS. Reserves the full final length, so nothing is ever preempted."""
        while self.waiting and len(self.running) < self.limits.max_num_seqs:
            head = self.waiting[0].arrival
            need = head.prompt_tokens + head.output_tokens
            if self.kv_reserved + need > self.limits.kv_tokens_per_attention:
                return
            self.kv_reserved += need
            self.running.append(self.waiting.popleft())

    def plan(self) -> list[tuple[_Request, int]]:
        """Rows per request this step: decodes first, prefill in what is left."""
        budget = self.limits.max_num_batched_tokens
        out: list[tuple[_Request, int]] = []
        for request in self.running:
            if request.generated and budget:
                out.append((request, 1))
                budget -= 1
        for request in self.running:
            if not request.generated and budget:
                rows = min(budget, request.arrival.prompt_tokens - request.prefilled)
                out.append((request, rows))
                budget -= rows
        return out


def poisson(
    rate_rps: float,
    duration_s: float,
    prompt_tokens: int,
    output_tokens: int,
    seed: int,
    geometric_output: bool = False,
) -> list[Arrival]:
    """Poisson arrivals; output length fixed, or geometric with that mean."""
    rng = random.Random(seed)
    out: list[Arrival] = []
    t = rng.expovariate(rate_rps)
    while t < duration_s:
        length = output_tokens
        if geometric_output:
            length = 1 + int(rng.expovariate(1.0 / max(output_tokens - 1, 1)))
        out.append(Arrival(t, prompt_tokens, length))
        t += rng.expovariate(rate_rps)
    return out


def simulate(
    deployment: Deployment,
    costs: CostModel,
    arrivals: list[Arrival],
    ttft_overhead_s: float,
    rate_rps: float | None = None,
    duration_s: float | None = None,
    slo: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Return run records. ``ttft_overhead_s`` is added to first tokens only."""
    if costs.pipeline is not Pipeline.SERIAL:
        raise ValueError("the serving loop models serial (non-overlapped) AFD only")
    # Fail on an undetermined cost before doing any work.
    size = deployment.attention
    costs.step_seconds(StepLoad(size, deployment.ffn, 1, size, 1))
    ranks = [_Rank(deployment) for _ in range(deployment.attention)]
    requests = [_Request(i, a) for i, a in enumerate(sorted(arrivals, key=_by_time))]
    for request in requests:
        need = request.arrival.prompt_tokens + request.arrival.output_tokens
        if need > deployment.kv_tokens_per_attention:
            raise ValueError(f"request {request.index} can never fit the KV cache")
    pending = deque(requests)
    outside: set[str] = set()
    now = 0.0
    while pending or any(r.running or r.waiting for r in ranks):
        if not any(r.running or r.waiting for r in ranks):
            now = max(now, pending[0].arrival.t)
        while pending and pending[0].arrival.t <= now:
            request = pending.popleft()
            target = min(ranks, key=lambda r: len(r.waiting) + len(r.running))
            target.waiting.append(request)
        plans = []
        for rank in ranks:
            rank.admit()
            plans.append(rank.plan())
        rows = [sum(n for _, n in plan) for plan in plans]
        load = StepLoad(
            attention=deployment.attention,
            ffn=deployment.ffn,
            rows_max=max(rows),
            rows_total=sum(rows),
            context_max=max(sum(r.context for r, _ in plan) for plan in plans),
        )
        outside.update(item.split("=")[0] for item in costs.extrapolates(load))
        now += costs.step_seconds(load)
        for rank, plan in zip(ranks, plans, strict=True):
            for request, count in plan:
                _advance(rank, request, count, now)
    return [
        {
            "type": "run",
            "schema": SCHEMA,
            "run_id": f"sim-{deployment.attention}a{deployment.ffn}f",
            "system": "afd",
            "simulated": True,
            "assumed_parameters": costs.assumed(),
            "extrapolated": sorted(outside),
            "topology": {"attention": deployment.attention, "ffn": deployment.ffn},
            "trace": {
                "name": "simulated",
                "rate_rps": rate_rps,
                "duration_s": duration_s,
            },
            "slo": slo,
        },
        *(_record(r, ttft_overhead_s) for r in requests),
    ]


def _by_time(arrival: Arrival) -> float:
    return arrival.t


def _advance(rank: _Rank, request: _Request, rows: int, now: float) -> None:
    if request.token_times is None:
        request.prefilled += rows
        if request.prefilled < request.arrival.prompt_tokens:
            return
        request.token_times = []
    request.token_times.append(now)
    if request.generated >= request.arrival.output_tokens:
        rank.running.remove(request)
        rank.kv_reserved -= (
            request.arrival.prompt_tokens + request.arrival.output_tokens
        )


def _record(request: _Request, ttft_overhead_s: float) -> dict[str, Any]:
    times = [t + ttft_overhead_s for t in request.token_times or ()]
    return {
        "type": "request",
        "id": f"r{request.index:06d}",
        "t_arrival": request.arrival.t,
        "t_sent": request.arrival.t,
        "t_first_token": times[0],
        "t_last_token": times[-1],
        "token_times": times,
        "prompt_tokens": request.arrival.prompt_tokens,
        "output_tokens": request.arrival.output_tokens,
        "status": "ok",
        "http_status": 200,
        "error": None,
    }


def write_run(path: str, records: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
