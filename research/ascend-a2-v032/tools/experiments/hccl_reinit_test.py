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

WHAT SIX ARMS OF THIS TEST ESTABLISHED (2026-12-29, 8x 910B2, CANN 9.3.0.P253)

Every arm PASSED, so none of them reproduces the deployment's failure:

  --prior-cycles 0 / 2 / 4        communicator history
  --host 127.0.0.1 / 172.17.0.3   loopback vs the container's own address
  --concurrent-groups 3           several comms on one device, destroyed together
  --buffer-mb 2048                the HcclCommInitRootInfoConfig path

The test also reaches zero communicators in every arm, because destroy_group()
calls destroy_process_group() with no argument, which takes the default world
group too -- the same thing cleanup_dist_env_and_memory() does in the actor
(verified in the vLLM 0.32 tree we run: destroy_distributed_environment calls
torch.distributed.destroy_process_group() unqualified). So "the kept process
holds no communicator" is necessary-looking but NOT sufficient.

What the deployment does and this test cannot: the real failure's plog says HCCP's
host-side socket control block is gone (`RsPeerGetIfnum: gRsCb is NULL`), so
GetLocalHostIP fails, so the rootInfo published carries `server[0.0.0.0]`, so no
peer can dial the root and its topo-exchange server times out after 120 s. In
this test GetLocalHostIP never appears in the plog at all, which at the default
log level means it was called and succeeded. So whatever empties gRsCb lives in
executor.shutdown() or around it, not in the distributed teardown a bare process
can imitate. Do not spend more box time varying this test; log a real release at
ASCEND_GLOBAL_LOG_LEVEL=1 instead.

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
    host: str = "127.0.0.1",
    buffer_mb: int | None = None,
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
        init_method = f"tcp://{host}:{port}"
    log(role, f"init_process_group rank={rank} world={world} via {init_method}")
    # The plugin's connectors pass hccl_buffer_size, which selects
    # HcclCommInitRootInfoConfig over the plain rootInfo init. The Config
    # variant is the one the failing deployment dies in, so the bare test needs
    # to be able to take it. Measured: with options a bare keeper DOES take it
    # (topoinfo_exchange and RootInfoConfig appear in its plog) and succeeds
    # anyway, so the Config path alone does not break a kept process.
    options = None
    if buffer_mb is not None:
        import torch_npu

        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {"hccl_buffer_size": buffer_mb}
        log(role, f"passing hccl_buffer_size={buffer_mb} MB")
    start = time.monotonic()
    dist.init_process_group(
        backend="hccl",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=__import__("datetime").timedelta(seconds=timeout),
        pg_options=options,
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

    # Name the communicator. torch_npu's ProcessGroupHCCL caches comms per
    # DEVICE key rather than per group, so if destroying a group does not evict
    # that entry, a kept process creating a new group on the same device gets
    # the retired communicator back and never rendezvouses at all. That is both
    # observed failures at once: a silent stall from a fresh rank's side, which
    # waits for a participant that never calls init, and a parameter error when
    # the survivor is root, since the stale comm's root info is what goes out.
    # The same name across two differently-named groups is the signature.
    try:
        backend = dist.distributed_c10d._world.default_pg._get_backend(
            torch.device("npu")
        )
        # The NAME is the group's name, identical in every process -- every arm
        # printed group_name_0, fresh processes included -- so it cannot show
        # reuse. The HANDLE is the comm itself, and it changed across every
        # destroy measured, so torch_npu rebuilds rather than returning a
        # cached comm. Print both; read the handle.
        name = backend.get_hccl_comm_name(rank)
        try:
            handle = backend.get_hccl_comm(rank)
        except Exception as exc2:
            handle = f"<no handle: {exc2}>"
        log(role, f"hccl comm name = {name} handle = {handle}")
    except Exception as exc:  # pragma: no cover - diagnostic only
        log(role, f"could not read the comm name: {exc}")
    return ok


def make_subgroups(role: str, world: int, count: int) -> list:
    """Create `count` extra communicators on this device, alongside the default.

    This is one thing a real FFNActor does that sequential --prior-cycles does
    not: it holds SEVERAL communicators on one device at once -- the DP group,
    the EP group, CAMP2P's `afd` and, on an FFN rank, `afd_moe` -- and then
    destroys them together. Measured: three concurrent subgroups destroyed
    together did NOT reproduce the failure either.
    """
    import torch
    import torch.distributed as dist

    groups = []
    for i in range(count):
        g = dist.new_group(ranks=list(range(world)), backend="hccl")
        tensor = torch.ones(8, dtype=torch.float32).npu()
        dist.all_reduce(tensor, group=g)
        torch.npu.synchronize()
        groups.append(g)
        log(role, f"subgroup {i} live, all_reduce -> {float(tensor[0].item())}")
    return groups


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
        "--host",
        default="127.0.0.1",
        help=(
            "rendezvous host for --init tcp. The FFN actors rendezvous on the "
            "container's own address rather than loopback; both were measured "
            "and both pass"
        ),
    )
    parser.add_argument(
        "--buffer-mb",
        type=int,
        default=None,
        help=(
            "pass hccl_buffer_size to every group, as the plugin's connectors "
            "do, selecting HcclCommInitRootInfoConfig over the plain init"
        ),
    )
    parser.add_argument(
        "--concurrent-groups",
        type=int,
        default=0,
        help=(
            "create this many extra communicators on the same device alongside "
            "phase 1's, all live at once, before the teardown"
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
            host=args.host,
            buffer_mb=args.buffer_mb,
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
            host=args.host,
            buffer_mb=args.buffer_mb,
        )
        if args.concurrent_groups and ok:
            make_subgroups("partner", 2, args.concurrent_groups)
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
            host=args.host,
            buffer_mb=args.buffer_mb,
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
        host=args.host,
        buffer_mb=args.buffer_mb,
    )
    log("keeper", f"phase 1 {'OK' if ok1 else 'FAILED'}")
    if not ok1:
        return 1
    if args.concurrent_groups:
        make_subgroups("keeper", 2, args.concurrent_groups)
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
            host=args.host,
            buffer_mb=args.buffer_mb,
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
