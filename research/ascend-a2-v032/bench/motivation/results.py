# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Validate raw runs before computing efficiencies or estimating capacity."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from analyze import Run, meets_slo

PHASES = ((0, 120), (120, 300), (300, 480))


def score(path, c, rows, duration, before, after):
    run = Run(str(path))
    s = run.summary()
    requests = sorted(run.requests, key=lambda x: x["id"])
    if not run.meta["drain_before_run"].get("drained"):
        raise ValueError("Unverified drain")
    if len(requests) != len(rows) or run.meta["trace"]["requests"] != len(rows):
        raise ValueError("Incomplete request records")
    if not s["client_lag_ok"]:
        raise ValueError(f"Invalid client lag p99 {s['client_lag_p99']:.3f}s")
    for i, (r, (t, _, output)) in enumerate(zip(requests, rows, strict=True)):
        if r["id"] != f"r{i:06d}" or abs(t - r["t_arrival"]) > 0.000002:
            raise ValueError("Unexpected ID or arrival")
        if c.scales and r["status"] == "refused" and r["http_status"] == 503:
            continue
        if (
            r["status"] != "ok"
            or not r["prompt_tokens"]
            or r["output_tokens"] != output
            or not r["token_times"]
        ):
            raise ValueError(
                f"Response {r['id']}: {r.get('error') or 'usage/length mismatch'}"
            )
    hits = after["prefix_cache_hits"] - before["prefix_cache_hits"]
    queries = after["prefix_cache_queries"] - before["prefix_cache_queries"]
    if (
        hits < 0
        or queries < 0
        or hits > queries
        or (not c.cache and (hits or before["prefix_cache_hits"]))
    ):
        raise ValueError(f"Unexpected prefix counters: hits={hits}, queries={queries}")
    if not c.cache and any(
        sample["metrics"].get("vllm:prefix_cache_hits_total", 0) != 0
        for sample in run.samples
    ):
        raise ValueError("Unexpected prefix hit during replay")
    if c.cache and c.kind == "repeat" and hits == 0:
        raise ValueError("Cache control produced no reuse")
    windows = s["windows"]
    if len(windows) != len(c.scales):
        raise ValueError("Missing scale window")
    for w, spec in zip(windows, c.scales, strict=True):
        target, when = spec.split("@")
        if (
            w["http_status"] != 200
            or f"{w['role']}:{w['to_size']}" != target
            or abs(w["t_begin"] - int(when)) > 1
        ):
            raise ValueError(f"Scale failed or late: {w}")
    horizon = max(duration, max(r["t_last_token"] or r["t_sent"] for r in requests))
    cards = (c.a + c.f) * horizon
    if c.scales:
        grow, shrink = windows
        if grow["t_end"] >= shrink["t_begin"] or shrink["t_end"] > duration:
            raise ValueError("Overlapping or incomplete resize")
        # Charge extra ranks from scale-out request until scale-in completes.
        cards += 2 * (shrink["t_end"] - grow["t_begin"])
    served = [r for r in requests if r["status"] == "ok"]
    good = [r for r in requests if meets_slo(r, run.slo)]
    result = dict(
        study=c.study,
        seed=c.seed,
        topology=f"{c.a}:{c.f}",
        kind=c.kind,
        prompt=c.prompt,
        output=c.output,
        cache=c.cache,
        rate=c.rate,
        requests=len(rows),
        offered_rps=len(rows) / duration,
        offered_window_s=duration,
        span_s=s["duration_s"],
        horizon_s=horizon,
        good=len(good),
        refused=len(rows) - len(served),
        attainment=s["slo_attainment"],
        pass95=s["slo_attainment"] >= 0.95,
        throughput_rps=s["throughput_rps"],
        goodput_rps=s["goodput_rps"],
        card_seconds=cards,
        good_per_card_second=len(good) / cards,
        goodput_per_card=None if windows else s["goodput_rps"] / (c.a + c.f),
        ttft_p50=s["ttft_p50"],
        ttft_p90=s["ttft_p90"],
        ttft_p99=s["ttft_p99"],
        tpot_p50=s["tpot_p50"],
        tpot_p99=s["tpot_p99"],
        prompt_median=median(r["prompt_tokens"] for r in served),
        chunk_count_differs=sum(
            len(r["token_times"]) != r["output_tokens"] for r in served
        ),
        lag_p99=s["client_lag_p99"],
        cache_hits=hits,
        cache_queries=queries,
        cache_fraction=hits / queries if queries else None,
        resize_seconds=[w["seconds"] for w in windows],
        raw=str(path),
    )
    if c.study == "m4":
        for i, (start, end) in enumerate(PHASES):
            result[f"phase{i}_good"] = sum(start <= r["t_arrival"] < end for r in good)
            result[f"phase{i}_requests"] = sum(
                start <= r["t_arrival"] < end for r in requests
            )
    return result


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(out):
    rows = [json.loads(p.read_text()) for p in sorted(Path(out).glob("*/result.json"))]
    if not rows:
        print("No validated results yet")
        return
    save(out / "summary.csv", rows)
    grouped = defaultdict(list)
    m4 = defaultdict(dict)
    for r in rows:
        if r["study"] in ("m1", "m2", "m3"):
            grouped[
                tuple(
                    r[k]
                    for k in ("study", "topology", "kind", "prompt", "output", "seed")
                )
            ].append(r)
        if r["study"] == "m4":
            m4[r["seed"]][r["kind"]] = r
    bounds = []
    for (study, topology, kind, p, o, seed), cells in grouped.items():
        passed = [r for r in cells if r["pass95"]]
        best = max(passed, key=lambda r: r["rate"], default={})
        failed = min((r["rate"] for r in cells if not r["pass95"]), default=None)
        bounds.append(
            dict(
                study=study,
                topology=topology,
                kind=kind,
                prompt=p,
                output=o,
                seed=seed,
                tested=len(cells),
                highest_pass=best.get("rate"),
                lowest_fail=failed,
                goodput_per_card=best.get("goodput_per_card"),
                nonmonotone=bool(best and failed and best["rate"] > failed),
            )
        )
    if bounds:
        save(out / "capacity.csv", bounds)
    estimates = []
    for seed, arms in m4.items():
        if not {"small", "large", "elastic"} <= arms.keys():
            continue
        good = sum(
            arms[k][f"phase{i}_good"] for i, k in enumerate(("small", "large", "small"))
        )
        n = arms["small"]["requests"]
        cards = 5 * 300 + 7 * 180
        estimates.append(
            dict(
                seed=seed,
                kind="instantaneous_phase_estimate",
                good=good,
                requests=n,
                attainment=good / n,
                card_seconds=cards,
                good_per_card_second=good / cards,
            )
        )
    if estimates:
        save(out / "estimated.csv", estimates)
    print(f"{len(rows)} validated runs in {out}/summary.csv", flush=True)
