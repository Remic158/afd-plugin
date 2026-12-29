#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Fit the step-cost parameters to measured runs.

    python3 -m afd_sim.calibrate runs/sweep-*.jsonl --holdout 7:1 --out costs.json

Reads the run files ``replay.py`` writes, or ``probe.py`` sweeps (``.json``). In
a run file the token-to-token gap of a request is the engine's step time, and
the requests in flight at that moment say what the step carried. Parameters the
data cannot separate are reported and left unset, never guessed.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations

import analyze
import numpy as np

from afd_sim.costs import (
    SERIAL_PARAMETERS,
    CostModel,
    Parameter,
    Status,
    StepLoad,
    load_quantities,
    serial_features,
)

CONTEXT_BIN_TOKENS = 256
RANK_TOLERANCE = 1e-9
# Below this many standard errors a fitted slope is indistinguishable from zero.
SIGNIFICANT_STDERRS = 2.0


@dataclass(frozen=True)
class Point:
    """One calibration condition: a step load and the time it was measured at."""

    load: StepLoad
    step_s: float
    steps: float  # how many engine steps the value averages over
    spread_s: float  # standard deviation across those steps
    source: str

    @property
    def ratio(self) -> str:
        return f"{self.load.attention}:{self.load.ffn}"


def points_from_run(run: analyze.Run) -> list[Point]:
    """Decode-step points from one run file.

    A gap counts only if nothing was prefilling during it and it lies outside
    every resize window. Rows and context are assumed evenly spread over the
    Attention ranks, because the client cannot see the router's choice; send
    request counts that divide by the Attention size.
    """
    served = [r for r in run.requests if r.get("token_times") and r["prompt_tokens"]]
    prefills = sorted((r["t_sent"], r["t_first_token"]) for r in served)
    windows = [(w["t_begin"], w["t_end"]) for w in run.windows()]
    blocked = prefills + windows
    buckets: dict[tuple[int, int, int, int], list[tuple[float, float]]]
    buckets = defaultdict(list)
    for record in served:
        times = record["token_times"]
        for start, end in zip(times, times[1:], strict=False):
            if any(b < end and e > start for b, e in blocked):
                continue
            middle = (start + end) / 2
            active = [
                r for r in served if r["t_first_token"] <= middle <= r["t_last_token"]
            ]
            context = sum(
                r["prompt_tokens"] + bisect_right(r["token_times"], middle)
                for r in active
            )
            attention, ffn = _topology_at(run, middle)
            key = (
                attention,
                ffn,
                len(active),
                int(context / attention // CONTEXT_BIN_TOKENS),
            )
            buckets[key].append((end - start, context / attention))
    points = []
    for (attention, ffn, active_count, _), samples in sorted(buckets.items()):
        gaps = [gap for gap, _ in samples]
        points.append(
            Point(
                load=StepLoad(
                    attention=attention,
                    ffn=ffn,
                    rows_max=math.ceil(active_count / attention),
                    rows_total=active_count,
                    context_max=statistics.fmean(c for _, c in samples),
                ),
                step_s=statistics.median(gaps),
                # Every active request sees the same step, so gaps repeat it.
                steps=len(gaps) / active_count,
                spread_s=statistics.pstdev(gaps),
                source=str(run.meta.get("run_id")),
            )
        )
    return points


def points_from_probe(path: str) -> list[Point]:
    """Points from a ``probe.py`` sweep. Coarser than bursts; prefer run files.

    The probe reports one mean per request, and in a closed loop those means
    include steps where a newcomer was prefilling. The step cost is linear, so
    the mean step time is matched to the mean step load, prefill rows included.
    That ignores uneven load across ranks and trusts prompt sizes the probe only
    approximates.
    """
    with open(path, encoding="utf-8") as fh:
        sweep = json.load(fh)
    sizes = dict(part.split("=") for part in sweep["topology"].split(","))
    attention, ffn = int(sizes["attention"]), int(sizes["ffn"])
    output = sweep["output_tokens"]
    points = []
    for cell in sweep["cells"]:
        if not cell["completed"]:
            continue
        in_flight, prompt = cell["concurrency"], cell["prompt_tokens"]
        rows = in_flight * (prompt + output - 1) / output
        points.append(
            Point(
                load=StepLoad(
                    attention=attention,
                    ffn=ffn,
                    rows_max=max(rows / attention, rows / in_flight),
                    rows_total=rows,
                    context_max=math.ceil(in_flight / attention)
                    * (prompt + output / 2),
                ),
                step_s=cell["per_token_s_mean"],
                steps=cell["completed"] * (output - 1) / in_flight,
                spread_s=math.nan,
                source=path,
            )
        )
    return points


def load_points(path: str) -> list[Point]:
    if path.endswith(".jsonl"):
        return points_from_run(analyze.Run(path))
    return points_from_probe(path)


def _topology_at(run: analyze.Run, t: float) -> tuple[int, int]:
    sizes = dict(run.meta["topology"])
    for window in run.windows():
        if window["t_end"] <= t and window["http_status"] == 200:
            sizes[window["role"]] = window["to_size"]
    return sizes["attention"], sizes["ffn"]


def fit(points: list[Point]) -> CostModel:
    """Weighted least squares with coefficients held non-negative."""
    model = CostModel()
    names, confounded = separable_parameters([p.load for p in points])
    design = np.array([[serial_features(p.load)[n] for n in names] for p in points])
    target = np.array([p.step_s for p in points])
    weight = np.sqrt([p.steps for p in points])
    scale = np.abs(design).max(axis=0)
    a = design / scale * weight[:, None]
    b = target * weight
    coefficients = _nonnegative_lstsq(a, b)
    residual = b - a @ coefficients
    freedom = len(points) - len(names)
    if freedom > 0:
        variance = float(residual @ residual) / freedom
        errors = np.sqrt(np.diag(np.linalg.inv(a.T @ a)) * variance) / scale
    else:
        errors = np.full(len(names), math.inf)
    for name, value, error in zip(names, coefficients / scale, errors, strict=True):
        absorbed = [other for other, into in confounded.items() if name in into]
        status = Status.LUMPED if absorbed else Status.MEASURED
        note = f"includes {', '.join(absorbed)}" if absorbed else ""
        if name != "step_fixed_s" and value < SIGNIFICANT_STDERRS * error:
            note = (note + "; " if note else "") + "not distinguishable from zero"
        stderr = float(error) if math.isfinite(error) else None
        model.parameters[name] = Parameter(name, float(value), stderr, status, note)
    for name, into in confounded.items():
        model.parameters[name].note = f"data cannot separate it from {', '.join(into)}"
    quantities = [load_quantities(p.load) for p in points]
    model.calibrated_range = {
        key: (min(q[key] for q in quantities), max(q[key] for q in quantities))
        for key in quantities[0]
    }
    return model


def separable_parameters(
    loads: list[StepLoad],
) -> tuple[list[str], dict[str, list[str]]]:
    """Split parameters into those these loads can fit, and the confounded rest.

    A parameter is kept if its column adds rank to the ones already kept.
    Each rejected one maps to the kept parameters that reproduce its column.
    """
    kept: list[str] = []
    rejected: dict[str, list[str]] = {}
    columns = {
        n: np.array([serial_features(load)[n] for load in loads])
        for n in SERIAL_PARAMETERS
    }
    columns = {n: c / np.abs(c).max() for n, c in columns.items()}
    for name in SERIAL_PARAMETERS:
        column = columns[name]
        if not kept:
            kept.append(name)
            continue
        basis = np.stack([columns[k] for k in kept], axis=1)
        mix, *_ = np.linalg.lstsq(basis, column, rcond=None)
        if np.linalg.norm(column - basis @ mix) > RANK_TOLERANCE * len(loads):
            kept.append(name)
        else:
            rejected[name] = [
                k for k, m in zip(kept, mix, strict=True) if abs(m) > RANK_TOLERANCE
            ]
    return kept, rejected


def _nonnegative_lstsq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact for the handful of columns here: try every support set."""
    count = a.shape[1]
    best, best_error = np.zeros(count), float(b @ b)
    for size in range(1, count + 1):
        for support in combinations(range(count), size):
            part, *_ = np.linalg.lstsq(a[:, support], b, rcond=None)
            if (part < 0).any():
                continue
            miss = b - a[:, support] @ part
            if float(miss @ miss) < best_error:
                best, best_error = np.zeros(count), float(miss @ miss)
                best[list(support)] = part
    return best


def compare(model: CostModel, points: list[Point]) -> list[dict[str, float | str]]:
    """Predicted against measured step time, for points the fit may not have seen."""
    out: list[dict[str, float | str]] = []
    for point in points:
        predicted = model.step_seconds(point.load)
        out.append(
            {
                "topology": point.ratio,
                "rows": point.load.rows_total,
                "context_per_attention": round(point.load.context_max),
                "measured_s": point.step_s,
                "predicted_s": predicted,
                "error": predicted / point.step_s - 1.0,
            }
        )
    return out


def report(model: CostModel) -> str:
    lines = []
    for name in SERIAL_PARAMETERS:
        p = model.parameters[name]
        value = "-" if p.value is None else f"{p.value:.3e}"
        error = "-" if p.stderr is None else f"{p.stderr:.1e}"
        lines.append(f"  {name:<15} {p.status:<9} {value:>10} +/- {error:<8} {p.note}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument(
        "--holdout",
        action="append",
        default=[],
        help="topology A:F kept out of the fit and predicted",
    )
    parser.add_argument("--out", help="write the fitted model as JSON")
    parser.add_argument("--points", help="write the extracted points as JSONL")
    args = parser.parse_args()
    points = [p for path in args.runs for p in load_points(path)]
    if args.points:
        with open(args.points, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(asdict(p)) + "\n" for p in points)
    seen = [p for p in points if p.ratio not in args.holdout]
    held = [p for p in points if p.ratio in args.holdout]
    if not seen:
        sys.exit("no usable decode steps in these runs")
    model = fit(seen)
    print(f"{len(seen)} points fitted, {len(held)} held out")
    print(report(model))
    for title, group in (("fitted", seen), ("held out", held)):
        if group and not model.unset():
            errors = [abs(float(r["error"])) for r in compare(model, group)]
            print(
                f"  {title}: median error {statistics.median(errors):.1%}, "
                f"worst {max(errors):.1%}"
            )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(model.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
