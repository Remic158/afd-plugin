#!/usr/bin/env python3
"""Closed-loop cost probe: per-step cost against concurrency and context length.

A deliberate counterpart to replay.py. The replay client is open loop because
only an open loop shows a queue building during a resize; this one holds a
*fixed* number of requests in flight, which is what you want when the question
is "what does a step cost at batch size N" rather than "what happens to
arrivals". It also yields the saturation point, since throughput stops rising
once the deployment is full.

    python3 probe.py --model qwen3-moe --concurrency 1,2,4,8,16 \
        --prompt-tokens 128,512,2048 --output-tokens 32 --out sweep.json

Reports, per cell: per-token latency (the inverse of per-request decode rate),
aggregate output tokens/s, and TTFT. Writes JSON for the simulator to read.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from typing import Any

try:
    import aiohttp
except ImportError:  # pragma: no cover
    sys.exit("aiohttp is required: pip install aiohttp")

WORDS = (
    "network latency scheduling throughput cluster tensor expert routing cache "
    "replica kernel pipeline batch token decode prefill attention gateway queue "
    "bandwidth topology placement migration window drain resume capacity"
).split()


def build_prompt(approx_tokens: int, rng: random.Random) -> str:
    head = f"Request {rng.randrange(1 << 30)}. Summarize the following notes.\n"
    filler = " ".join(rng.choice(WORDS) for _ in range(max(0, approx_tokens - 16)))
    return head + filler


async def one(
    session: aiohttp.ClientSession, args: argparse.Namespace, prompt: str
) -> dict[str, Any] | None:
    """One streamed request; returns its timings or None if it failed."""
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.output_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.ignore_eos:
        # Fixed output length: otherwise a short completion makes a request
        # cheaper than its neighbours and the per-step cost is averaged over
        # unequal work, which a cost model cannot use.
        body["ignore_eos"] = True
    sent = time.monotonic()
    first: float | None = None
    last: float | None = None
    tokens = 0
    try:
        async with session.post(
            f"{args.endpoint}/v1/completions",
            json=body,
            timeout=aiohttp.ClientTimeout(total=args.request_timeout),
        ) as resp:
            if resp.status != 200:
                return None
            async for raw in resp.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                now = time.monotonic()
                for choice in chunk.get("choices") or ():
                    if choice.get("text"):
                        tokens += 1
                        first = now if first is None else first
                        last = now
    except Exception:  # noqa: BLE001
        return None
    if first is None or last is None or tokens < 2:
        return None
    return {
        "ttft": first - sent,
        "decode_s": last - first,
        "tokens": tokens,
        "per_token": (last - first) / (tokens - 1),
    }


async def cell(
    session: aiohttp.ClientSession,
    args: argparse.Namespace,
    concurrency: int,
    prompt_tokens: int,
) -> dict[str, Any]:
    """Hold `concurrency` requests in flight for `--per-cell` completions."""
    rng = random.Random(args.seed)
    results: list[dict[str, Any]] = []
    failures = 0
    started = time.monotonic()
    inflight: set[asyncio.Task[dict[str, Any] | None]] = set()

    def launch() -> None:
        inflight.add(
            asyncio.create_task(one(session, args, build_prompt(prompt_tokens, rng)))
        )

    for _ in range(concurrency):
        launch()
    # Warm-up completions are discarded: the first batch pays for any lazy
    # allocation the engine still has to do at this shape.
    warmup_left = args.warmup
    while len(results) < args.per_cell:
        done, pending = await asyncio.wait(
            inflight, return_when=asyncio.FIRST_COMPLETED
        )
        inflight = set(pending)
        for task in done:
            outcome = task.result()
            if outcome is None:
                failures += 1
            elif warmup_left > 0:
                warmup_left -= 1
            else:
                results.append(outcome)
            if len(results) + len(inflight) < args.per_cell + concurrency:
                launch()
        if time.monotonic() - started > args.cell_timeout:
            break
    for task in inflight:
        task.cancel()
    await asyncio.gather(*inflight, return_exceptions=True)

    elapsed = time.monotonic() - started
    if not results:
        return {
            "concurrency": concurrency,
            "prompt_tokens": prompt_tokens,
            "completed": 0,
            "failures": failures,
            "note": "no successful requests",
        }
    per_token = [r["per_token"] for r in results]
    tokens_out = sum(r["tokens"] for r in results)
    return {
        "concurrency": concurrency,
        "prompt_tokens": prompt_tokens,
        "completed": len(results),
        "failures": failures,
        "elapsed_s": round(elapsed, 2),
        "per_token_s_p50": round(statistics.median(per_token), 4),
        "per_token_s_mean": round(statistics.fmean(per_token), 4),
        "ttft_s_p50": round(statistics.median(r["ttft"] for r in results), 4),
        "output_tokens_per_s": round(tokens_out / elapsed, 2),
        # The headline for the simulator: seconds of wall clock per decode step
        # at this batch size. Per-request per-token latency IS the step time
        # when every in-flight request decodes in lockstep, which is what a
        # continuous-batching engine does once the batch is full.
        "step_s_p50": round(statistics.median(per_token), 4),
    }


async def main_async(args: argparse.Namespace) -> int:
    concurrencies = [int(x) for x in args.concurrency.split(",")]
    prompts = [int(x) for x in args.prompt_tokens.split(",")]
    out: dict[str, Any] = {
        "endpoint": args.endpoint,
        "model": args.model,
        "topology": args.topology,
        "output_tokens": args.output_tokens,
        "per_cell": args.per_cell,
        "warmup": args.warmup,
        "notes": args.notes,
        "cells": [],
    }
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        for prompt_tokens in prompts:
            for concurrency in concurrencies:
                print(
                    f"[probe] concurrency={concurrency} prompt={prompt_tokens} ...",
                    file=sys.stderr,
                    flush=True,
                )
                result = await cell(session, args, concurrency, prompt_tokens)
                out["cells"].append(result)
                print(f"[probe]   {json.dumps(result)}", file=sys.stderr, flush=True)
                with open(args.out, "w", encoding="utf-8") as fh:
                    json.dump(out, fh, indent=2)
    print(f"[probe] wrote {args.out}", file=sys.stderr)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--topology", default="")
    p.add_argument("--concurrency", default="1,2,4,8,16")
    p.add_argument("--prompt-tokens", default="128")
    p.add_argument("--output-tokens", type=int, default=32)
    p.add_argument("--per-cell", type=int, default=8,
                   help="successful completions to measure per cell")
    p.add_argument("--warmup", type=int, default=2,
                   help="completions to discard before measuring")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--request-timeout", type=float, default=900.0)
    p.add_argument("--cell-timeout", type=float, default=600.0)
    p.add_argument("--notes", default="")
    p.add_argument("--ignore-eos", action="store_true",
                   help="generate exactly --output-tokens tokens, EOS or not")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
