#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Open-loop trace replay against an OpenAI-compatible endpoint.

Writes one JSONL run file in the schema described in SCHEMA.md beside this
file. It measures and records; it computes nothing. Use analyze.py for that.

    python3 replay.py --system afd_elastic --topology attention=2,ffn=2 \
        --model qwen3-moe --rate 8 --duration 600 \
        --scale ffn:1@120 --scale ffn:2@300 \
        --out runs/afd-elastic-qwen3-poisson8.jsonl

The generator is deliberately open loop: arrivals come from the trace, never
from the previous response, because a closed loop cannot show a queue building
during a resize. If it cannot keep up it says so on stderr and the lag is on
every record, so the analysis can throw the run out.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, TextIO

try:
    import aiohttp
except ImportError:  # pragma: no cover - environment problem, not a bug
    sys.exit("aiohttp is required: pip install aiohttp")

SCHEMA = 1


class Writer:
    """Append-only JSONL writer, flushed per line so a killed run is readable."""

    def __init__(self, stream: TextIO) -> None:
        self._fh = stream
        self._lock = asyncio.Lock()

    async def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":"))
        async with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()


def parse_topology(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in filter(None, text.split(",")):
        key, _, value = part.partition("=")
        out[key.strip()] = int(value)
    return out


def parse_scale(text: str) -> tuple[str, int, float]:
    """``ffn:1@120`` -> ("ffn", 1, 120.0)."""
    target, _, at = text.partition("@")
    role, _, size = target.partition(":")
    return role.strip(), int(size), float(at)


def _median(values: list[int]) -> int | None:
    """Median of a trace's sizes, for the run header. None when unsized."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def poisson_arrivals(rate: float, duration: float, seed: int) -> list[Arrival]:
    """Synthetic arrivals carry no sizes, so the global flags apply to all."""
    rng = random.Random(seed)
    times: list[Arrival] = []
    t = 0.0
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            return times
        times.append(Arrival(t))


@dataclass(frozen=True)
class Arrival:
    """When a request arrives, and how big it is if the trace says so.

    ``prompt_tokens``/``output_tokens`` are None when the trace carries only a
    time, which is the older format and still the common case. The caller then
    falls back to the global flags.
    """

    t: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None


def load_arrivals(path: str, duration: float) -> list[Arrival]:
    """Arrivals from a trace file, with per-request sizes when present.

    Two formats. A bare number per line is an arrival time in seconds. A JSONL
    line carries ``arrival`` and may also carry ``prompt_tokens`` and
    ``output_tokens`` (``input_tokens`` and ``completion_tokens`` accepted, since
    that is what BurstGPT and Azure call them).

    Per-request sizes matter more than they look: replaying a real trace's
    *timing* while sending a fixed synthetic request size throws away the
    dimension the simulator says dominates real-world TTFT. Every hardware
    number in this project up to 2026-12-30 was taken at one request shape.
    """
    arrivals: list[Arrival] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if not line.startswith("{"):
                arrivals.append(Arrival(float(line)))
                continue
            rec = json.loads(line)
            prompt = rec.get("prompt_tokens", rec.get("input_tokens"))
            output = rec.get("output_tokens", rec.get("completion_tokens"))
            arrivals.append(
                Arrival(
                    float(rec["arrival"]),
                    int(prompt) if prompt is not None else None,
                    int(output) if output is not None else None,
                )
            )
    arrivals.sort(key=lambda a: a.t)
    return [a for a in arrivals if a.t < duration]


def build_prompt(approx_tokens: int, rng: random.Random) -> str:
    """A prompt of roughly the requested length.

    Deliberately not tokenizer-exact: the server reports the true count in
    usage, and that is what lands on the record. Words are drawn so prefix
    caching cannot collapse different requests into one.
    """
    head = f"Request {rng.randrange(1 << 30)}. Summarize the following notes.\n"
    filler = " ".join(rng.choice(WORDS) for _ in range(max(0, approx_tokens - 16)))
    return head + filler


WORDS = [
    "network",
    "latency",
    "scheduling",
    "throughput",
    "cluster",
    "tensor",
    "expert",
    "routing",
    "cache",
    "replica",
    "kernel",
    "pipeline",
    "batch",
    "token",
    "decode",
    "prefill",
    "attention",
    "gateway",
    "queue",
    "bandwidth",
    "topology",
    "placement",
    "migration",
    "window",
    "drain",
    "resume",
    "capacity",
]


async def one_request(
    session: aiohttp.ClientSession,
    writer: Writer,
    t0: float,
    req_id: str,
    t_arrival: float,
    prompt: str,
    args: argparse.Namespace,
    max_tokens: int | None = None,
) -> None:
    record: dict[str, Any] = {
        "type": "request",
        "id": req_id,
        "t_arrival": round(t_arrival, 6),
        "t_sent": None,
        "t_first_token": None,
        "t_last_token": None,
        "token_times": [],
        "prompt_tokens": None,
        "output_tokens": 0,
        "status": "error",
        "http_status": None,
        "error": None,
    }
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.output_tokens if max_tokens is None else max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.ignore_eos:
        # Fixed output length: otherwise a short completion makes a request
        # cheaper than its neighbours and the per-step cost is averaged over
        # unequal work, which a cost model cannot use.
        body["ignore_eos"] = True
    record["t_sent"] = round(time.monotonic() - t0, 6)
    try:
        async with session.post(
            f"{args.endpoint}/v1/completions",
            json=body,
            timeout=aiohttp.ClientTimeout(total=args.request_timeout),
        ) as resp:
            record["http_status"] = resp.status
            if resp.status != 200:
                record["error"] = (await resp.text())[:500]
                # 503 is how the elastic branch says "currently scaling":
                # a deliberate refusal, not a fault, and the distinction is
                # the whole point of the measurement.
                record["status"] = (
                    "refused" if resp.status < 500 or resp.status == 503 else "error"
                )
            else:
                async for raw in resp.content:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    now = round(time.monotonic() - t0, 6)
                    for choice in chunk.get("choices") or ():
                        if choice.get("text"):
                            record["token_times"].append(now)
                    usage = chunk.get("usage")
                    if usage:
                        record["prompt_tokens"] = usage.get("prompt_tokens")
                        record["output_tokens"] = usage.get("completion_tokens")
                if record["token_times"]:
                    record["t_first_token"] = record["token_times"][0]
                    record["t_last_token"] = record["token_times"][-1]
                    record["status"] = "ok"
                    if not record["output_tokens"]:
                        record["output_tokens"] = len(record["token_times"])
                else:
                    record["error"] = "no tokens received"
    except TimeoutError:
        record["status"] = "timeout"
        record["error"] = f"no completion within {args.request_timeout}s"
    except Exception as exc:  # noqa: BLE001 - a dead endpoint is data, not a crash
        record["error"] = f"{type(exc).__name__}: {exc}"
    await writer.write(record)


async def fire_scale(
    session: aiohttp.ClientSession,
    writer: Writer,
    t0: float,
    role: str,
    size: int,
    at: float,
    args: argparse.Namespace,
) -> None:
    await asyncio.sleep(max(0.0, at - (time.monotonic() - t0)))
    await writer.write(
        {
            "type": "event",
            "name": "scale_begin",
            "t": round(time.monotonic() - t0, 6),
            "role": role,
            "from_size": None,
            "to_size": size,
        }
    )
    status: int | None = None
    message = ""
    try:
        async with session.post(
            f"{args.endpoint}/scale_elastic_ep",
            json={
                "new_data_parallel_size": size,
                "role": role,
                "drain_timeout": args.drain_timeout,
            },
            timeout=aiohttp.ClientTimeout(total=args.drain_timeout + 300),
        ) as resp:
            status = resp.status
            message = (await resp.text())[:300]
    except Exception as exc:  # noqa: BLE001
        message = f"{type(exc).__name__}: {exc}"
    await writer.write(
        {
            "type": "event",
            "name": "scale_end",
            "t": round(time.monotonic() - t0, 6),
            "role": role,
            "from_size": None,
            "to_size": size,
            "http_status": status,
            "message": message,
        }
    )
    print(f"[scale] {role} -> {size}: http={status} {message}", file=sys.stderr)


async def engine_queue_depth(
    session: aiohttp.ClientSession, endpoint: str
) -> int | None:
    """Running + waiting across every engine, or None if /metrics is unreadable."""
    try:
        async with session.get(
            f"{endpoint}/metrics", timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            text = await resp.text()
    except Exception:  # noqa: BLE001
        return None
    total = 0.0
    seen = False
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            try:
                total += float(line.rsplit(" ", 1)[1])
                seen = True
            except (IndexError, ValueError):
                pass
    return int(total) if seen else None


async def wait_for_drain(
    session: aiohttp.ClientSession, endpoint: str, timeout: float
) -> dict[str, Any]:
    """Block until the engine holds nothing.

    Killing a client does not abort what the engine already admitted, so
    without this a run inherits the previous run's backlog and measures it.
    Learned the hard way: a probe at 0.3 rps completed nothing in 76 s because
    26 requests from the run before were still decoding.
    """
    started = time.monotonic()
    last: int | None = None
    while time.monotonic() - started < timeout:
        last = await engine_queue_depth(session, endpoint)
        if last is None:
            return {
                "waited_s": round(time.monotonic() - started, 1),
                "drained": None,
                "note": "/metrics unreadable",
            }
        if last == 0:
            return {"waited_s": round(time.monotonic() - started, 1), "drained": True}
        await asyncio.sleep(2.0)
    return {
        "waited_s": round(time.monotonic() - started, 1),
        "drained": False,
        "queue_depth": last,
    }


async def sample_metrics(
    session: aiohttp.ClientSession,
    writer: Writer,
    t0: float,
    interval: float,
    endpoint: str,
    stop: asyncio.Event,
) -> None:
    wanted = (
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:gpu_cache_usage_perc",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
    )
    while not stop.is_set():
        try:
            async with session.get(
                f"{endpoint}/metrics", timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                text = await resp.text()
            metrics: dict[str, float] = {}
            for line in text.splitlines():
                if line.startswith("#"):
                    continue
                name = line.split("{", 1)[0].split(" ", 1)[0]
                if name in wanted:
                    try:
                        value = float(line.rsplit(" ", 1)[1])
                        if name == "vllm:gpu_cache_usage_perc":
                            metrics[name] = max(metrics.get(name, 0.0), value)
                        else:
                            metrics[name] = metrics.get(name, 0.0) + value
                    except (IndexError, ValueError):
                        pass
            if metrics:
                await writer.write(
                    {
                        "type": "sample",
                        "t": round(time.monotonic() - t0, 6),
                        "metrics": metrics,
                    }
                )
        except Exception:  # noqa: BLE001 - sampling must never kill a run
            pass
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval)


async def main_async(args: argparse.Namespace) -> int:
    prompt_seed = args.seed if args.prompt_seed is None else args.prompt_seed
    rng = random.Random(prompt_seed)
    arrivals = (
        load_arrivals(args.trace, args.duration)
        if args.trace
        else poisson_arrivals(args.rate, args.duration, args.seed)
    )
    if not arrivals:
        sys.exit("trace produced no arrivals")

    prompts = None
    if args.prepare_prompts:
        prompts = [
            build_prompt(
                a.prompt_tokens if a.prompt_tokens is not None else args.prompt_tokens,
                rng,
            )
            for a in arrivals
        ]

    drain: dict[str, Any] = {"skipped": True}
    if args.wait_drain > 0:
        async with aiohttp.ClientSession() as probe:
            drain = await wait_for_drain(probe, args.endpoint, args.wait_drain)
        if drain.get("drained") is False:
            print(
                f"[warn] engine still holds {drain.get('queue_depth')} requests after "
                f"{drain['waited_s']}s; this run starts behind a backlog",
                file=sys.stderr,
            )

    if args.require_drain and drain.get("drained") is not True:
        sys.exit(f"Cannot verify empty engine before replay: {drain}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        writer = Writer(stream)
        t0 = time.monotonic()
        run_id = args.run_id or os.path.splitext(os.path.basename(args.out))[0]
        await writer.write(
            {
                "type": "run",
                "schema": SCHEMA,
                "run_id": run_id,
                "t0_unix": time.time(),
                "system": args.system,
                "topology": parse_topology(args.topology),
                "model": args.model_path or args.model,
                "served_model_name": args.model,
                "endpoint": args.endpoint,
                "trace": {
                    "name": "file" if args.trace else "poisson",
                    "path": args.trace,
                    "rate_rps": None if args.trace else args.rate,
                    "duration_s": args.duration,
                    "seed": args.seed,
                    "prompt_seed": prompt_seed,
                    "requests": len(arrivals),
                    # The flags, which apply to any arrival the trace left unsized.
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                    # And what the trace itself supplied, so a reader can tell a
                    # real-size replay from a fixed-shape one without re-parsing
                    # every record. A run with sized=0 is a fixed-shape run.
                    "sized_requests": sum(
                        1 for a in arrivals if a.prompt_tokens is not None
                    ),
                    "prompt_tokens_median": _median(
                        [
                            a.prompt_tokens
                            for a in arrivals
                            if a.prompt_tokens is not None
                        ]
                    ),
                    "output_tokens_median": _median(
                        [
                            a.output_tokens
                            for a in arrivals
                            if a.output_tokens is not None
                        ]
                    ),
                },
                "slo": {"ttft_s": args.slo_ttft, "tpot_s": args.slo_tpot},
                "notes": args.notes,
                "drain_before_run": drain,
            }
        )

        connector = aiohttp.TCPConnector(limit=0)
        stop = asyncio.Event()
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks: list[asyncio.Task[None]] = []
            for spec in args.scale or ():
                role, size, at = parse_scale(spec)
                tasks.append(
                    asyncio.create_task(
                        fire_scale(session, writer, t0, role, size, at, args)
                    )
                )
            if args.metrics_interval > 0:
                tasks.append(
                    asyncio.create_task(
                        sample_metrics(
                            session,
                            writer,
                            t0,
                            args.metrics_interval,
                            args.endpoint,
                            stop,
                        )
                    )
                )

            inflight: list[asyncio.Task[None]] = []
            worst_lag = 0.0
            for index, arrival in enumerate(arrivals):
                t_arrival = arrival.t
                delay = t_arrival - (time.monotonic() - t0)
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    worst_lag = max(worst_lag, -delay)
                prompt = (
                    prompts[index]
                    if prompts is not None
                    else build_prompt(
                        arrival.prompt_tokens
                        if arrival.prompt_tokens is not None
                        else args.prompt_tokens,
                        rng,
                    )
                )
                inflight.append(
                    asyncio.create_task(
                        one_request(
                            session,
                            writer,
                            t0,
                            f"r{index:06d}",
                            t_arrival,
                            prompt,
                            args,
                            arrival.output_tokens,
                        )
                    )
                )
            if worst_lag > 0.05:
                print(
                    f"[warn] generator lagged by up to {worst_lag:.3f}s; "
                    "this run may measure the client, check t_sent - t_arrival",
                    file=sys.stderr,
                )
            print(
                f"[replay] all {len(arrivals)} requests sent, draining", file=sys.stderr
            )
            await asyncio.gather(*inflight)
            # Stop the sampler before waiting on the background tasks: it loops
            # until this is set, so gathering first deadlocks at the end of a run.
            stop.set()
            await asyncio.gather(*tasks)
    print(f"[replay] wrote {args.out}", file=sys.stderr)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--model-path", default=None, help="full model id for the record")
    p.add_argument(
        "--system", required=True, choices=["colocated", "pd", "afd", "afd_elastic"]
    )
    p.add_argument("--topology", default="", help="e.g. attention=2,ffn=2")
    p.add_argument(
        "--rate", type=float, default=4.0, help="Poisson arrivals per second"
    )
    p.add_argument("--duration", type=float, default=300.0)
    p.add_argument(
        "--trace", default=None, help="file of arrival times, overrides --rate"
    )
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument(
        "--prompt-seed", type=int, help="independent prompt stream (defaults to --seed)"
    )
    p.add_argument(
        "--prepare-prompts",
        action="store_true",
        help="generate prompts before starting the clock",
    )
    p.add_argument(
        "--require-drain",
        action="store_true",
        help="abort if queue depth is unknown or nonzero",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--slo-ttft", type=float, default=1.0)
    p.add_argument("--slo-tpot", type=float, default=0.05)
    p.add_argument(
        "--scale", action="append", help="resize mid-run, e.g. ffn:1@120 (repeatable)"
    )
    p.add_argument("--drain-timeout", type=int, default=600)
    p.add_argument("--request-timeout", type=float, default=900.0)
    p.add_argument("--metrics-interval", type=float, default=1.0)
    p.add_argument(
        "--wait-drain",
        type=float,
        default=300.0,
        help="seconds to wait for the engine to empty before starting; 0 skips",
    )
    p.add_argument("--run-id", default=None)
    p.add_argument("--notes", default="")
    p.add_argument(
        "--ignore-eos",
        action="store_true",
        help="generate exactly --output-tokens tokens, EOS or not",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
