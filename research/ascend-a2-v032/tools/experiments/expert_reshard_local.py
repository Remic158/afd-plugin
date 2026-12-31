# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Can a surviving FFN rank re-shard its own experts in place, and how fast?

The resize mechanism this paper proposes keeps a surviving FFN process alive so
its experts never go back to disk. The cross-process half is measured: the
ConneX port moves one rank's 27 GiB of Qwen3 experts between two live FFN
processes in 2.02 s, against 119.8 s to read the same weights off a checkpoint.

The *local* half has never been measured, and it has a constraint the
cross-process half does not. On an FFN 2 -> 1 shrink the survivor must end up
holding all 128 experts -- 56.87 GiB, measured at 64,334 of 65,536 MB on a
910B2, 98% of the card. It starts holding 64 of them, 27 GiB. So a naive
"allocate the new full-size tensors, then copy" needs 27 + 57 = 84 GiB on a
64 GB card and cannot work. The reallocation has to walk layer by layer:
Qwen3-30B-A3B has 48 layers, so one layer's full expert set is 1.18 GiB and the
survivor's half of it is 0.59 GiB, which is the only transient headroom needed.

This script measures that walk on one card, with no model and no vLLM:

  phase 1  allocate a 64-expert-per-layer set, 48 layers  (the survivor's state)
  phase 2  for each layer, allocate the 128-expert tensor, copy this rank's 64
           experts into their slots, free the old tensor, and record peak memory
  phase 3  verify every copied slot against a per-expert fingerprint

What it bounds: the device-side cost of re-sharding, which is the part no
transport can remove. What it does NOT cover: the other 64 experts, which come
from the leaving rank over the mover, and the communicator rebuild.

Shapes are Qwen3-30B-A3B's: hidden 2048, moe_intermediate 768, 128 experts,
gate_up (2 x 768, 2048) and down (2048, 768) per expert per layer, bf16. That is
4.72 M parameters an expert a layer, 453 MB an expert over 48 layers, 56.87 GiB
for 128 -- which is the number the baseline's weight load actually reads.

    python3 expert_reshard_local.py --card 0
    python3 expert_reshard_local.py --card 0 --layers 8   # quick shape check
"""

from __future__ import annotations

import argparse
import os
import time

HIDDEN = 2048
MOE_INTERMEDIATE = 768
NUM_EXPERTS = 128
NUM_LAYERS = 48


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def gib(num_bytes: float) -> float:
    return num_bytes / (1024**3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--layers", type=int, default=NUM_LAYERS)
    parser.add_argument("--experts", type=int, default=NUM_EXPERTS)
    parser.add_argument(
        "--empty-cache",
        action="store_true",
        help=(
            "return each layer's freed blocks to the device after copying, "
            "instead of leaving them in the caching allocator"
        ),
    )
    parser.add_argument(
        "--ffn-ranks",
        type=int,
        default=2,
        help=(
            "the pool size being shrunk FROM; the survivor holds 1/this of the experts"
        ),
    )
    args = parser.parse_args()

    # CANN reads this when its libraries load, not at aclInit.
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.card)
    import torch
    import torch_npu  # noqa: F401

    device = torch.device("npu:0")
    dtype = torch.bfloat16
    local = args.experts // args.ffn_ranks

    per_expert_layer = (2 * MOE_INTERMEDIATE * HIDDEN + HIDDEN * MOE_INTERMEDIATE) * 2
    log(
        f"card {args.card}: {args.layers} layers, {local} -> {args.experts} experts, "
        f"{per_expert_layer / 1e6:.2f} MB an expert a layer, "
        f"target {gib(per_expert_layer * args.experts * args.layers):.2f} GiB"
    )
    free_at_start, total = torch.npu.mem_get_info()
    log(f"card reports {gib(free_at_start):.1f} GiB free of {gib(total):.1f} GiB")

    # Phase 1: the survivor's own half, one pair of tensors a layer. Real
    # vLLM stores experts as one stacked tensor a layer, which is what makes
    # a slot-indexed view possible and a per-expert reallocation impossible.
    log("phase 1: allocating the survivor's own experts")
    t0 = time.monotonic()
    gate_up = [
        torch.empty((local, 2 * MOE_INTERMEDIATE, HIDDEN), dtype=dtype, device=device)
        for _ in range(args.layers)
    ]
    down = [
        torch.empty((local, HIDDEN, MOE_INTERMEDIATE), dtype=dtype, device=device)
        for _ in range(args.layers)
    ]
    # Fingerprint every expert so the copy can be verified rather than assumed.
    # bfloat16 carries 8 mantissa bits, so it represents integers exactly only
    # to 256: a combined ``layer * 1000 + slot`` tag rounds and 106 of 256 slots
    # compare unequal even after a correct copy. Write the two coordinates
    # separately instead, each inside the exact range.
    for layer in range(args.layers):
        for slot in range(local):
            gate_up[layer][slot].fill_(float(slot))
            gate_up[layer][slot][0][0] = float(layer)
            down[layer][slot].fill_(float(slot))
            down[layer][slot][0][0] = float(layer + 100)
    torch.npu.synchronize()
    log(f"phase 1 done in {time.monotonic() - t0:.2f}s")
    free_after_own, _ = torch.npu.mem_get_info()
    log(f"holding {gib(free_at_start - free_after_own):.2f} GiB of experts")

    # Phase 2: the layer-by-layer walk. The old tensor is dropped as soon as
    # its rows are copied, so transient headroom is one layer's own half.
    log("phase 2: re-sharding layer by layer")
    peak_used = 0
    t0 = time.monotonic()
    copy_s = 0.0
    alloc_s = 0.0
    for layer in range(args.layers):
        a0 = time.monotonic()
        new_gate_up = torch.empty(
            (args.experts, 2 * MOE_INTERMEDIATE, HIDDEN), dtype=dtype, device=device
        )
        new_down = torch.empty(
            (args.experts, HIDDEN, MOE_INTERMEDIATE), dtype=dtype, device=device
        )
        torch.npu.synchronize()
        alloc_s += time.monotonic() - a0

        c0 = time.monotonic()
        # This rank's experts keep the low slots; the leaving rank's go above.
        new_gate_up[:local].copy_(gate_up[layer])
        new_down[:local].copy_(down[layer])
        torch.npu.synchronize()
        copy_s += time.monotonic() - c0

        gate_up[layer] = new_gate_up
        down[layer] = new_down
        if args.empty_cache:
            # Without this the walk peaks ~6 GiB above its final size: the old
            # half-size tensors are freed but the caching allocator keeps their
            # blocks, and they do not fit the next layer's full-size request.
            # Returning them each layer drops the transient to 0.19 GiB and
            # makes the next allocation cheap, because the blocks come back.
            torch.npu.empty_cache()
        free_now, _ = torch.npu.mem_get_info()
        peak_used = max(peak_used, free_at_start - free_now)
    reshard_s = time.monotonic() - t0
    log(
        f"phase 2 done in {reshard_s:.2f}s "
        f"(allocate {alloc_s:.2f}s, copy {copy_s:.2f}s), "
        f"peak held {gib(peak_used):.2f} GiB"
    )

    # Phase 3: the copy has to be right, not just fast.
    log("phase 3: verifying every copied slot")
    bad = 0
    for layer in range(args.layers):
        for slot in range(local):
            if float(gate_up[layer][slot][0][0]) != float(layer):
                bad += 1
            if float(gate_up[layer][slot][0][1]) != float(slot):
                bad += 1
            if float(down[layer][slot][0][0]) != float(layer + 100):
                bad += 1
            if float(down[layer][slot][0][1]) != float(slot):
                bad += 1
    log(f"phase 3: {bad} mismatched slots")

    moved = gib(per_expert_layer * local * args.layers)
    log(
        f"RESULT reshard_s={reshard_s:.2f} alloc_s={alloc_s:.2f} copy_s={copy_s:.2f} "
        f"moved_gib={moved:.2f} copy_gib_s={moved / max(copy_s, 1e-9):.1f} "
        f"peak_gib={gib(peak_used):.2f} mismatches={bad}"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
