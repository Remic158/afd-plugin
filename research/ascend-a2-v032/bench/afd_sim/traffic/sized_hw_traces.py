#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Build size-carrying JSONL hardware-confirmation traces.

The original hardware-confirmation files (hw_confirm_real_timing.txt,
hw_confirm_poisson_timing.txt) carry arrival times only -- replay.py's
--trace flag took bare timestamps, with request size fixed by global
flags, so a per-request length could not be expressed. Once replay.py
grew per-line sizes (a JSONL line may carry prompt_tokens/output_tokens,
or the input_tokens/completion_tokens spelling Azure and BurstGPT use),
this script rebuilds the same windows WITH their real sizes attached, so
hardware runs can finally test request-size effects, not just arrival
timing, and still compare directly against the batch already run.

    python3 -m afd_sim.traffic.sized_hw_traces \
        --burstgpt /path/BurstGPT_1.csv --azure /path/AzureLLMInferenceTrace_conv.csv \
        --poisson-times hw_confirm_poisson_timing.txt --out-dir .

Writes three files:
  - hw_confirm_real_timing_sized.jsonl: the same BurstGPT window
    [885600, 889200), scaled by /24, as the original bare-arrival file --
    each arrival paired with its own real (prompt_tokens, output_tokens).
  - hw_confirm_poisson_timing_sized.jsonl: the existing rate-matched
    Poisson arrival times, paired with the SAME multiset of sizes as the
    real file (shuffled with a fixed seed), so only arrival-time shape
    differs between the two BurstGPT files -- size is held constant.
  - hw_confirm_azure_busiest_2min_sized.jsonl: Azure's busiest 2-minute
    window (same selection as real_window_sweep.py), sizes clipped to the
    same caps (1800/450) used there, for direct comparison. This is the
    window whose simulated TTFT attainment never reaches 95% at any
    topology up to 12:1 -- the claim most worth confirming on hardware.
"""

from __future__ import annotations

import argparse
import json
import os
import random

from afd_sim.traffic.loaders import clip, load_azure_conv, load_burstgpt

BURSTGPT_WINDOW = (
    885600.0,
    889200.0,
    24.0,
)  # start, end, scale -- matches burstiness_control.py


def write_jsonl(path: str, rows: list[tuple[float, int, int]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for arrival, p, o in rows:
            fh.write(
                json.dumps(
                    {
                        "arrival": round(arrival, 6),
                        "prompt_tokens": p,
                        "output_tokens": o,
                    }
                )
                + "\n"
            )
    print(f"wrote {path}: {len(rows)} requests")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--burstgpt", required=True, help="path to BurstGPT_1.csv")
    p.add_argument(
        "--azure", required=True, help="path to AzureLLMInferenceTrace_conv.csv"
    )
    p.add_argument(
        "--poisson-times",
        required=True,
        help="existing hw_confirm_poisson_timing.txt (bare seconds, one per line)",
    )
    p.add_argument("--out-dir", default=".")
    p.add_argument("--seed", type=int, default=20261230)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    start, end, scale = BURSTGPT_WINDOW

    burst = load_burstgpt(args.burstgpt)
    real_rows = [
        ((t - start) / scale, p_, o_) for t, p_, o_ in burst if start <= t < end
    ]
    real_rows.sort(
        key=lambda r: r[0]
    )  # key=, not bare sorted(): ties must keep real arrival order, not break by size
    write_jsonl(
        os.path.join(args.out_dir, "hw_confirm_real_timing_sized.jsonl"), real_rows
    )

    with open(args.poisson_times, encoding="utf-8") as source:
        poisson_times = sorted(float(line) for line in source)
    if len(poisson_times) != len(real_rows):
        raise SystemExit(
            f"poisson/real counts differ: {len(poisson_times)} vs {len(real_rows)} "
            "-- is --poisson-times rate-matched to this same window?"
        )
    sizes = [(p_, o_) for _, p_, o_ in real_rows]
    rng = random.Random(args.seed)
    rng.shuffle(sizes)
    poisson_rows = list(
        zip(poisson_times, [s[0] for s in sizes], [s[1] for s in sizes], strict=True)
    )
    write_jsonl(
        os.path.join(args.out_dir, "hw_confirm_poisson_timing_sized.jsonl"),
        poisson_rows,
    )

    azure = load_azure_conv(args.azure)
    bin_s = 120.0
    nb = int(azure[-1][0] // bin_s)
    counts = [
        (i, len([1 for t, _, _ in azure if i * bin_s <= t < (i + 1) * bin_s]))
        for i in range(nb)
    ]
    busiest_idx = max(counts, key=lambda c: c[1])[0]
    a_start = busiest_idx * bin_s
    azure_rows = [
        (t - a_start, clip(p_, 1800), clip(o_, 450))
        for t, p_, o_ in azure
        if a_start <= t < a_start + bin_s
    ]
    azure_rows.sort(key=lambda r: r[0])  # key=, not bare sorted(): see note above
    write_jsonl(
        os.path.join(args.out_dir, "hw_confirm_azure_busiest_2min_sized.jsonl"),
        azure_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
