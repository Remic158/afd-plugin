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

CONTEXT_BIN_TOKENS = 2048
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
    if not served:
        return []
    first = np.array([r["t_first_token"] for r in served])
    last = np.array([r["t_last_token"] for r in served])
    prompts = np.array([r["prompt_tokens"] for r in served])
    lengths = np.array([len(r["token_times"]) for r in served])
    start = np.concatenate([r["token_times"][:-1] for r in served])
    end = np.concatenate([r["token_times"][1:] for r in served])
    middle = (start + end) / 2
    windows = [(w["t_begin"], w["t_end"]) for w in run.windows()]
    blocked_from = np.sort([r["t_sent"] for r in served] + [b for b, _ in windows])
    blocked_to = np.sort(np.concatenate([first, [e for _, e in windows]]))
    # When the engine empties, a request's last two tokens can arrive together,
    # about a millisecond apart. That gap is not a step, so none of them count.
    final = np.concatenate(
        [
            np.arange(1, len(r["token_times"])) == len(r["token_times"]) - 1
            for r in served
        ]
    )
    clean = ~final & (
        np.searchsorted(blocked_from, end)
        == np.searchsorted(blocked_to, start, side="right")
    )
    started, finished = np.argsort(first), np.argsort(last)
    n_started = np.searchsorted(first[started], middle, side="right")
    n_finished = np.searchsorted(last[finished], middle)
    emitted = np.searchsorted(
        np.sort(np.concatenate([r["token_times"] for r in served])),
        middle,
        side="right",
    )
    active = n_started - n_finished
    context = (
        _prefix_sums(prompts[started])[n_started]
        - _prefix_sums((prompts + lengths)[finished])[n_finished]
        + emitted
    )
    buckets: dict[tuple[int, int, int, int], list[tuple[float, float]]]
    buckets = defaultdict(list)
    for i in np.flatnonzero(clean):
        attention, ffn = _topology_at(run, middle[i])
        per_rank = float(context[i]) / attention
        key = (attention, ffn, int(active[i]), int(per_rank // CONTEXT_BIN_TOKENS))
        buckets[key].append((float(end[i] - start[i]), per_rank))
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


def _prefix_sums(values: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(values)])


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


def fit(points: list[Point], pinned: dict[str, float] | None = None) -> CostModel:
    """Weighted least squares with coefficients held non-negative.

    A pinned parameter is fixed at a value measured elsewhere — typically inside
    one boot, where this sweep's between-boot offset cannot reach it. Its
    contribution is subtracted from the observed step times and it is taken out
    of the free set, so the remaining parameters absorb only what is left.
    """
    pinned = pinned or {}
    model = CostModel()
    names, confounded = separable_parameters(
        [p.load for p in points], exclude=set(pinned)
    )
    design = np.array([[serial_features(p.load)[n] for n in names] for p in points])
    target = np.array(
        [
            p.step_s - sum(v * serial_features(p.load)[k] for k, v in pinned.items())
            for p in points
        ]
    )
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
    for name, value in pinned.items():
        model.assume(name, value, "pinned to a value measured within one boot")
    for name, into in confounded.items():
        model.parameters[name].note = (
            f"data cannot separate it from {', '.join(into)}"
            if into
            else "absent from every calibrated topology"
        )
        model.parameters[name].mirrors = into
    quantities = [load_quantities(p.load) for p in points]
    model.calibrated_range = {
        key: (min(q[key] for q in quantities), max(q[key] for q in quantities))
        for key in quantities[0]
    }
    return model


def separable_parameters(
    loads: list[StepLoad], exclude: set[str] | None = None
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Split parameters into those these loads can fit, and the confounded rest.

    A parameter is kept if its column adds rank to the ones already kept.
    Each rejected one maps to the mix of kept parameters reproducing its column.
    """
    free = [n for n in SERIAL_PARAMETERS if n not in (exclude or set())]
    kept: list[str] = []
    rejected: dict[str, dict[str, float]] = {}
    columns = {
        n: np.array([serial_features(load)[n] for load in loads]) for n in free
    }
    scale = {n: float(np.abs(c).max()) or 1.0 for n, c in columns.items()}
    columns = {n: c / scale[n] for n, c in columns.items()}
    for name in free:
        column = columns[name]
        if not kept:
            kept.append(name)
            continue
        basis = np.stack([columns[k] for k in kept], axis=1)
        mix, *_ = np.linalg.lstsq(basis, column, rcond=None)
        if np.linalg.norm(column - basis @ mix) > RANK_TOLERANCE * len(loads):
            kept.append(name)
        else:
            rejected[name] = {
                k: float(m) * scale[name] / scale[k]
                for k, m in zip(kept, mix, strict=True)
                if abs(m) > RANK_TOLERANCE
            }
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
    parser.add_argument(
        "--pin",
        action="append",
        default=[],
        metavar="NAME=SECONDS",
        help="fix a parameter at a value measured elsewhere, e.g. "
        "attn_card_s=0.0035, and fit the rest around it",
    )
    args = parser.parse_args()
    points = [p for path in args.runs for p in load_points(path)]
    if args.points:
        with open(args.points, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(asdict(p)) + "\n" for p in points)
    seen = [p for p in points if p.ratio not in args.holdout]
    held = [p for p in points if p.ratio in args.holdout]
    if not seen:
        sys.exit("no usable decode steps in these runs")
    pinned = {k: float(v) for k, v in (part.split("=") for part in args.pin)}
    model = fit(seen, pinned)
    print(f"{len(seen)} points fitted, {len(held)} held out")
    print(report(model))
    for title, group in (("fitted", seen), ("held out", held)):
        usable = [p for p in group if not model.undetermined(p.load)]
        if len(usable) < len(group):
            print(f"  {title}: {len(group) - len(usable)} points undetermined")
        if usable:
            errors = [abs(float(r["error"])) for r in compare(model, usable)]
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
