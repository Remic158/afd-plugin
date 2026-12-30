#!/usr/bin/env python3
"""Derive every reported metric from one or more run files.

Definitions live here and nowhere else, so the two halves of the measurement
work cannot drift apart on what TTFT means.

    python3 analyze.py runs/*.jsonl                  # summary table
    python3 analyze.py --series 1.0 runs/one.jsonl   # per-bucket time series

stdlib only, on purpose: it must run wherever the plots are made.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

# A run whose client fell this far behind measured the client, not the server.
LAG_P99_REJECT_S = 0.05


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile; nan for an empty sample."""
    if not values:
        return math.nan
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def ttft(rec: dict[str, Any]) -> float | None:
    if rec.get("t_first_token") is None or rec.get("t_sent") is None:
        return None
    return rec["t_first_token"] - rec["t_sent"]


def tpot(rec: dict[str, Any]) -> float | None:
    """Mean inter-token time, excluding the final gap.

    The last two tokens arrive together: the engine finishes the request and
    the stream closes in the same breath, so the final gap is around a
    millisecond rather than a step. Averaging it in understates TPOT by one
    step divided by the number of gaps -- 3% at 32 output tokens, and 16% at
    8, which is large enough to read as a real difference between conditions.
    So the final gap is dropped and the rest averaged.

    Needs three tokens: with two there is one gap and it is the dropped one.
    """
    times = rec.get("token_times") or []
    if len(times) < 3:
        return None
    return (times[-2] - times[0]) / (len(times) - 2)


def lag(rec: dict[str, Any]) -> float | None:
    if rec.get("t_sent") is None or rec.get("t_arrival") is None:
        return None
    return rec["t_sent"] - rec["t_arrival"]


def meets_slo(rec: dict[str, Any], slo: dict[str, float]) -> bool:
    """A request is good only if it finished AND stayed inside both bounds.

    Nothing else counts as served. A request that streamed a first token
    quickly and then stalled through a resize window is a violation, which is
    the effect the paper is about.
    """
    if rec.get("status") != "ok":
        return False
    first = ttft(rec)
    if first is None or first > slo["ttft_s"]:
        return False
    per_token = tpot(rec)
    # A request too short to have a TPOT is judged on its TTFT alone.
    return per_token is None or per_token <= slo["tpot_s"]


class Run:
    def __init__(self, path: str) -> None:
        self.path = path
        self.meta: dict[str, Any] = {}
        self.requests: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.samples: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"{path}:{line_no}: unreadable line, skipped", file=sys.stderr
                    )
                    continue
                kind = rec.get("type")
                if kind == "run":
                    self.meta = rec
                elif kind == "request":
                    self.requests.append(rec)
                elif kind == "event":
                    self.events.append(rec)
                elif kind == "sample":
                    self.samples.append(rec)
        if not self.meta:
            sys.exit(f"{path}: no run record; the first line must be one")

    @property
    def slo(self) -> dict[str, float]:
        return self.meta.get("slo") or {"ttft_s": 1.0, "tpot_s": 0.05}

    def windows(self) -> list[dict[str, Any]]:
        """Pair scale_begin with scale_end by (role, to_size), in order."""
        open_events: list[dict[str, Any]] = []
        out: list[dict[str, Any]] = []
        for event in self.events:
            if event.get("name") == "scale_begin":
                open_events.append(event)
            elif event.get("name") == "scale_end":
                match = next(
                    (
                        e
                        for e in open_events
                        if e.get("role") == event.get("role")
                        and e.get("to_size") == event.get("to_size")
                    ),
                    None,
                )
                if match is None:
                    print(
                        f"{self.path}: scale_end with no begin at t={event.get('t')}",
                        file=sys.stderr,
                    )
                    continue
                open_events.remove(match)
                out.append(
                    {
                        "role": event.get("role"),
                        "to_size": event.get("to_size"),
                        "t_begin": match["t"],
                        "t_end": event["t"],
                        "seconds": event["t"] - match["t"],
                        "http_status": event.get("http_status"),
                    }
                )
        for leftover in open_events:
            print(
                f"{self.path}: resize never finished, began t={leftover.get('t')}",
                file=sys.stderr,
            )
        return out

    def observed_duration(self) -> float:
        """Wall seconds the run actually occupied, from the records themselves.

        The recorded ``trace.duration_s`` is the *nominal* duration the client
        was configured with. For a ``--trace FILE`` run it is not the trace's
        span at all -- the file's own timestamps decide that -- so dividing by
        it silently scales throughput and goodput by whatever the default
        happened to be. That cost this project a wrong rate in a reported
        table: four trace runs each divided 4,516 requests by 300 s and
        reported 15.053 req/s for traces that spanned ~132 s.

        So measure it: first arrival to last token, which is the window the
        deployment was under load. Falls back to the nominal duration only
        when the records carry no usable timestamps.
        """
        starts = [
            r["t_arrival"] for r in self.requests if r.get("t_arrival") is not None
        ]
        ends = [
            r[key]
            for r in self.requests
            for key in ("t_last_token", "t_first_token", "t_sent")
            if r.get(key) is not None
        ]
        if not starts or not ends:
            return float(self.meta.get("trace", {}).get("duration_s") or 0)
        return max(ends) - min(starts)

    def summary(self) -> dict[str, Any]:
        lags = [v for v in (lag(r) for r in self.requests) if v is not None]
        lag_p99 = quantile(lags, 0.99)
        ok = [r for r in self.requests if r.get("status") == "ok"]
        ttfts = [v for v in (ttft(r) for r in ok) if v is not None]
        tpots = [v for v in (tpot(r) for r in ok) if v is not None]
        good = [r for r in self.requests if meets_slo(r, self.slo)]
        nominal = float(self.meta.get("trace", {}).get("duration_s") or 0)
        duration = self.observed_duration()
        statuses: dict[str, int] = {}
        for rec in self.requests:
            key = str(rec.get("status"))
            statuses[key] = statuses.get(key, 0) + 1
        return {
            "run_id": self.meta.get("run_id"),
            "system": self.meta.get("system"),
            "topology": self.meta.get("topology"),
            "requests": len(self.requests),
            "statuses": statuses,
            "ttft_p50": quantile(ttfts, 0.50),
            "ttft_p90": quantile(ttfts, 0.90),
            "ttft_p99": quantile(ttfts, 0.99),
            "tpot_p50": quantile(tpots, 0.50),
            "tpot_p99": quantile(tpots, 0.99),
            "output_tokens": sum(r.get("output_tokens") or 0 for r in ok),
            "throughput_rps": len(ok) / duration if duration else math.nan,
            "goodput_rps": len(good) / duration if duration else math.nan,
            "slo_attainment": len(good) / len(self.requests)
            if self.requests
            else math.nan,
            "duration_s": duration,
            "duration_s_nominal": nominal,
            # A trace-driven run records the nominal duration it was *configured*
            # with, which is not the trace's span. Anything over 10% apart means
            # the nominal figure must not be used as a denominator.
            "duration_mismatch": bool(
                nominal and abs(duration - nominal) / nominal > 0.10
            ),
            "client_lag_p99": lag_p99,
            "client_lag_ok": bool(lag_p99 <= LAG_P99_REJECT_S)
            if not math.isnan(lag_p99)
            else False,
            "windows": self.windows(),
        }

    def series(self, bucket: float) -> list[dict[str, Any]]:
        """Per-bucket goodput and SLO attainment, keyed by arrival bucket.

        Bucketing on arrival, not completion, is what makes a window show up
        where it happened rather than where the backlog drained.
        """
        buckets: dict[int, dict[str, Any]] = {}
        for rec in self.requests:
            if rec.get("t_arrival") is None:
                continue
            index = int(rec["t_arrival"] // bucket)
            slot = buckets.setdefault(index, {"n": 0, "good": 0, "ttfts": []})
            slot["n"] += 1
            if meets_slo(rec, self.slo):
                slot["good"] += 1
            first = ttft(rec)
            if first is not None:
                slot["ttfts"].append(first)
        windows = self.windows()
        out: list[dict[str, Any]] = []
        for index in sorted(buckets):
            slot = buckets[index]
            t_mid = (index + 0.5) * bucket
            out.append(
                {
                    "t": round(index * bucket, 3),
                    "requests": slot["n"],
                    "goodput_rps": slot["good"] / bucket,
                    "slo_attainment": slot["good"] / slot["n"]
                    if slot["n"]
                    else math.nan,
                    "ttft_p90": quantile(slot["ttfts"], 0.90),
                    "in_resize": any(
                        w["t_begin"] <= t_mid <= w["t_end"] for w in windows
                    ),
                }
            )
        return out


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return "n/a" if math.isnan(value) else f"{value:.3f}"
    return str(value)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument(
        "--series",
        type=float,
        default=None,
        help="emit a per-bucket time series of this many seconds",
    )
    p.add_argument("--json", action="store_true", help="machine-readable output")
    args = p.parse_args()

    loaded = [Run(path) for path in args.runs]

    if args.series:
        for run in loaded:
            rows = run.series(args.series)
            if args.json:
                print(json.dumps({"run_id": run.meta.get("run_id"), "series": rows}))
                continue
            print(f"\n== {run.meta.get('run_id')} ==")
            print("t\treqs\tgoodput\tslo\tttft_p90\tresize")
            for row in rows:
                print(
                    f"{row['t']:.0f}\t{row['requests']}\t{row['goodput_rps']:.2f}\t"
                    f"{fmt(row['slo_attainment'])}\t{fmt(row['ttft_p90'])}\t"
                    f"{'X' if row['in_resize'] else ''}"
                )
        return 0

    summaries = [run.summary() for run in loaded]
    if args.json:
        print(json.dumps(summaries, indent=2))
        return 0

    for s in summaries:
        print(f"\n== {s['run_id']} ==")
        print(f"  system           {s['system']}  {s['topology']}")
        print(f"  requests         {s['requests']}  {s['statuses']}")
        print(
            f"  TTFT p50/90/99   {fmt(s['ttft_p50'])} / {fmt(s['ttft_p90'])} / "
            f"{fmt(s['ttft_p99'])} s"
        )
        print(f"  TPOT p50/99      {fmt(s['tpot_p50'])} / {fmt(s['tpot_p99'])} s")
        print(f"  throughput       {fmt(s['throughput_rps'])} req/s")
        print(f"  goodput          {fmt(s['goodput_rps'])} req/s")
        print(f"  SLO attainment   {fmt(s['slo_attainment'])}")
        if not s["client_lag_ok"]:
            print(
                f"  ** client lag p99 {fmt(s['client_lag_p99'])} s -- this run may "
                "measure the generator, not the server"
            )
        for w in s["windows"]:
            print(
                f"  resize {w['role']} -> {w['to_size']}: {w['seconds']:.1f} s "
                f"(http {w['http_status']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
