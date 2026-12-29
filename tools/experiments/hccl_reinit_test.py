# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Does a kept Ascend process really fail to re-join a new HCCL group?

This tests the one sentence the whole elastic baseline rests on. From
afd_plugin/elastic/ffn.py:

    On Ascend, a reused FFN actor process cannot re-establish its HCCL
    communicators across a world-size change: the rootInfo rendezvous of a
    kept rank never meets the fresh rank's (hcclCommInitRootInfoConfig stalls
    until the 180 s timeout), so every NPU resize replaces the whole actor set
    with fresh processes (weight reload ~15 s per rank).

That workaround costs 119.8 s of the 138.9 s FFN 2->1 window on Qwen3 -- 86% --
while creating communicators in a *fresh* process costs 0.90 s. So the question
worth a day of anyone's time is whether the stall is a property of HCCL or an
artefact of what a kept rank fails to tear down first.

Three roles, each its own process:

  keeper  card 0  phase 1 with partner, then DESTROY, then phase 2 with joiner
  partner card 1  phase 1 only, then exits -- this is the rank that goes away
  joiner  card 2  phase 2 only, started fresh -- this is the rank that arrives

Phase 2 is a kept rank meeting a fresh one over a new rootInfo, which is exactly
the case the comment says stalls. If it completes, the baseline is paying two
minutes to avoid something avoidable, and keeping weights resident across a
resize becomes a mechanism rather than a hope. If it stalls, the blocker is real
at the HCCL level and the mechanism has to work around it instead.

Run (three terminals or three background shells, same box):

    python3 hccl_reinit_test.py keeper  --rundir /tmp/hccl-reinit
    python3 hccl_reinit_test.py partner --rundir /tmp/hccl-reinit
    python3 hccl_reinit_test.py joiner  --rundir /tmp/hccl-reinit

The joiner waits for the keeper's "phase1 done" marker, so order does not
matter. Every phase is bounded: a stall shows up as a timeout, not a hang.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

PHASE1_PORT = 29571
PHASE2_PORT = 29572
# Warm-up cycles get their own ports and store files so none of them can be
# mistaken for either real phase.
PRIOR_PORT_BASE = 29580


def log(role: str, message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {role}: {message}", flush=True)


def wait_for(path: Path, timeout: float, role: str) -> bool:
    """Block until path appears. Returns False on timeout rather than hanging."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.5)
    log(role, f"TIMEOUT waiting for {path.name} after {timeout:.0f}s")
    return False


def join_group(
    role: str,
    rank: int,
    world: int,
    port: int,
    timeout: float,
    init: str = "tcp",
    rundir: Path | None = None,
):
    """Create a fresh process group and prove it works with one all_reduce."""
    import torch
    import torch.distributed as dist

    if init == "file":
        # Matches the FFN actors, which rendezvous over file:///tmp/vllm_dist_*.
        # The file must not exist or torch reuses the old rendezvous, which
        # would hide exactly the failure under test.
        assert rundir is not None
        init_method = f"file://{rundir / f'rendezvous_{port}'}"
    else:
        init_method = f"tcp://127.0.0.1:{port}"
    log(role, f"init_process_group rank={rank} world={world} via {init_method}")
    start = time.monotonic()
    dist.init_process_group(
        backend="hccl",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=__import__("datetime").timedelta(seconds=timeout),
    )
    log(role, f"init_process_group returned in {time.monotonic() - start:.2f}s")

    # The group exists but its communicator does not until a collective runs:
    # torch_npu builds the HCCL comm lazily, so this all_reduce is the real test.
    start = time.monotonic()
    tensor = torch.ones(8, dtype=torch.float32).npu() * (rank + 1)
    dist.all_reduce(tensor)
    torch.npu.synchronize()
    took = time.monotonic() - start
    expected = sum(range(1, world + 1))
    got = float(tensor[0].item())
    ok = abs(got - expected) < 1e-3
    verdict = "OK" if ok else "WRONG"
    log(role, f"all_reduce in {took:.2f}s -> {got} (expected {expected}) {verdict}")
    return ok


def destroy_group(role: str) -> None:
    """Tear down everything a kept rank could still be holding.

    The comment blames the kept rank's rootInfo rendezvous, so this is the
    variable under test: if teardown here is complete and phase 2 still stalls,
    the stall is HCCL's. torch_npu has no public API to drop a communicator
    without the group, so destroy_process_group plus an allocator release is as
    far as a kept process can go.
    """
    import torch
    import torch.distributed as dist

    start = time.monotonic()
    dist.destroy_process_group()
    torch.npu.empty_cache()
    log(role, f"destroy_process_group + empty_cache in {time.monotonic() - start:.2f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["keeper", "partner", "joiner"])
    parser.add_argument("--rundir", default="/tmp/hccl-reinit")
    parser.add_argument(
        "--card",
        type=int,
        default=None,
        help="override the card: keeper 0, partner 1, joiner 2",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="per-phase bound; the comment cites a 180 s HCCL stall",
    )
    parser.add_argument(
        "--phase2-world",
        type=int,
        default=2,
        help="keeper and joiner: world size of the second group. The comment "
        "says the stall happens 'across a world-size change', so 2 tests only a "
        "new peer at the same size and 3 tests the size changing too -- launch "
        "that many joiners, with --rank 1, 2, ... and distinct --card",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=1,
        help="joiner: its rank in the second group",
    )
    parser.add_argument(
        "--prior-cycles",
        type=int,
        default=0,
        help=(
            "keeper and partner: join and destroy a group this many times "
            "before the measured phases, to give the keeper the communicator "
            "history a real FFNActor has (DP, EP and the MC2 AFD groups) "
            "before it is asked to re-join"
        ),
    )
    parser.add_argument(
        "--init",
        choices=["tcp", "file"],
        default="tcp",
        help="rendezvous transport. The FFN actors use file:// "
        "(distributed_init_method=file:///tmp/vllm_dist_...), so 'file' is the "
        "one that matches what the plugin actually does",
    )
    args = parser.parse_args()

    default_card = {"keeper": 0, "partner": 1, "joiner": 2}[args.role]
    card = default_card if args.card is None else args.card
    # CANN reads this when its libraries load, not at aclInit, so it has to be
    # set before torch_npu is imported -- hence the import inside the functions.
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(card)

    rundir = Path(args.rundir)
    rundir.mkdir(parents=True, exist_ok=True)
    phase1_done = rundir / "phase1_done"
    partner_gone = rundir / "partner_gone"

    log(args.role, f"card {card}, rundir {rundir}")

    # Why --prior-cycles exists. The first version of this test passed: a keeper
    # that had created exactly ONE process group destroyed it and re-joined a
    # new, differently sized one in 9.4 s. Inside real vLLM the same move fails
    # (hcclCommInitRootInfoConfig parameter error, EI0015 "no rank can connect
    # to the root node"), and it fails from a boot state as well as after a
    # shrink, so it is not residue from a previous resize. The remaining
    # difference is communicator *history*: a kept FFNActor has created and
    # destroyed several groups -- the DP group, the EP group and the MC2 AFD
    # groups -- before it is asked to re-join. These cycles reproduce that. If
    # EI0015 appears here, the cause is a process's HCCL history; if it does
    # not, the cause is the actor's device state instead, and the next place to
    # look is whether MC2 buffers bound to the old group are still held.
    for cycle in range(args.prior_cycles):
        port = PRIOR_PORT_BASE + cycle
        ok = join_group(
            args.role,
            rank=0 if args.role == "keeper" else 1,
            world=2,
            port=port,
            timeout=args.timeout,
            init=args.init,
            rundir=rundir,
        )
        destroy_group(args.role)
        log(args.role, f"prior cycle {cycle} {'OK' if ok else 'FAILED'}")
        if not ok:
            return 1

    if args.role == "partner":
        ok = join_group(
            "partner",
            rank=1,
            world=2,
            port=PHASE1_PORT,
            timeout=args.timeout,
            init=args.init,
            rundir=rundir,
        )
        destroy_group("partner")
        partner_gone.touch()
        log("partner", f"exiting, phase 1 {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1

    if args.role == "joiner":
        if not wait_for(phase1_done, timeout=600, role="joiner"):
            return 2
        ok = join_group(
            "joiner",
            rank=args.rank,
            world=args.phase2_world,
            port=PHASE2_PORT,
            timeout=args.timeout,
            init=args.init,
            rundir=rundir,
        )
        log("joiner", f"phase 2 {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1

    # keeper
    ok1 = join_group(
        "keeper",
        rank=0,
        world=2,
        port=PHASE1_PORT,
        timeout=args.timeout,
        init=args.init,
        rundir=rundir,
    )
    log("keeper", f"phase 1 {'OK' if ok1 else 'FAILED'}")
    if not ok1:
        return 1
    destroy_group("keeper")
    wait_for(partner_gone, timeout=120, role="keeper")
    phase1_done.touch()
    log(
        "keeper",
        f"phase 2: same process, new group of {args.phase2_world}, fresh peers"
        " -- the case under test",
    )
    try:
        ok2 = join_group(
            "keeper",
            rank=0,
            world=args.phase2_world,
            port=PHASE2_PORT,
            timeout=args.timeout,
            init=args.init,
            rundir=rundir,
        )
    except Exception as exc:  # noqa: BLE001 - the stall surfaces as whatever HCCL raises
        log("keeper", f"phase 2 RAISED: {type(exc).__name__}: {exc}")
        return 1
    log(
        "keeper",
        f"VERDICT: a kept process re-joining a new group {'WORKS' if ok2 else 'FAILS'}",
    )
    return 0 if ok2 else 1


if __name__ == "__main__":
    sys.exit(main())
