# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Raw device-to-device bandwidth between two NPUs, as a baseline.

`move_bench.py peer` measures what ConneX's expert mover achieves, which
includes its per-tensor read loop: one read per (layer, parameter), so 96
reads per expert on Qwen3-30B-A3B. This measures the same bytes as a single
contiguous copy, so the two together separate the fabric from the framing.

    python raw_d2d.py --devices 0,1 --gib 3.5 --reps 3
    python raw_d2d.py --devices 0,1 --gib 3.5 --chunk-mib 9  # mover-like
"""
from __future__ import annotations

import argparse
import json
import time

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--gib", type=float, default=3.5)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--chunk-mib", type=float, default=0.0,
                        help="copy in chunks of this size instead of one call")
    args = parser.parse_args()

    import torch_npu  # noqa: F401  (registers torch.npu)

    src_id, dst_id = (int(d) for d in args.devices.split(","))
    total = int(args.gib * (1 << 30))
    src = torch.empty(total, dtype=torch.uint8, device=f"npu:{src_id}")
    dst = torch.empty(total, dtype=torch.uint8, device=f"npu:{dst_id}")
    src.fill_(7)
    torch.npu.synchronize(src_id)
    torch.npu.synchronize(dst_id)

    chunk = int(args.chunk_mib * (1 << 20)) or total
    seconds = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        for off in range(0, total, chunk):
            end = min(off + chunk, total)
            dst[off:end].copy_(src[off:end], non_blocking=True)
        torch.npu.synchronize(dst_id)
        torch.npu.synchronize(src_id)
        seconds.append(time.perf_counter() - t0)

    best = min(seconds)
    print(json.dumps({
        "case": "raw-d2d",
        "devices": [src_id, dst_id],
        "bytes": total,
        "chunk_bytes": chunk,
        "calls_per_rep": (total + chunk - 1) // chunk,
        "seconds": seconds,
        "best_gib_per_s": total / best / (1 << 30),
        "bytes_verified": bool(torch.equal(dst[:1024].to("cpu"), src[:1024].to("cpu"))),
    }, indent=2))


if __name__ == "__main__":
    main()
