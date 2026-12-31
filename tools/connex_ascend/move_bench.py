# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Move expert weights between Ascend NPUs with ConneX's expert mover.

The AFD elastic branch rebuilds the whole FFN actor pool for every resize and
reloads expert weights from the checkpoint; on Qwen3-30B-A3B at 2A2F that is
a 138.9 s window for FFN 2->1. ConneX's ``connex.ep`` moves experts between
live ranks instead, with one-sided reads. This script measures what that
movement costs on this hardware, with ConneX's own ``EPController`` driving
it, so the two can be compared directly.

Synthetic expert tensors match the model's geometry, so the bytes per expert
are the real ones without needing a checkpoint or a served deployment.

    # one process, two NPUs, HCCS device-to-device
    python move_bench.py peer --devices 0,1 --layers 48 --slots 8 --experts 4

    # two processes, HCCL send/recv standing in for a one-sided read
    torchrun --nproc_per_node 2 move_bench.py hccl --layers 48 --slots 8

    # ConneX's placement epochs and repair planning over NPU tensors
    python move_bench.py control --devices 0,1 --layers 4 --slots 4

Qwen3-30B-A3B (the paper's model): 48 MoE layers, 128 experts, hidden 2048,
moe_intermediate_size 768 -- 9 MiB per expert per layer in bf16, 432 MiB per
expert over all layers, so 64 experts (one rank of a 2F pool) is 27 GiB.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from npu_transport import DEVICE_TYPE, PG_BACKEND  # noqa: E402  (same switches)
from expert_store_npu import NPUExpertStore, expert_bytes  # noqa: E402
from npu_transport import HCCLReadTransport, NPUPeerTransport  # noqa: E402

# Qwen3-30B-A3B
HIDDEN = 2048
MOE_INTERMEDIATE = 768
NUM_EXPERTS = 128
NUM_LAYERS = 48


class _NoDevice:
    """Stand-in for ``torch.npu`` in a CPU dry run of the same code paths."""

    @staticmethod
    def set_device(_device) -> None:
        pass

    @staticmethod
    def synchronize(*_args) -> None:
        pass


def _npu():
    if DEVICE_TYPE != "npu":
        return _NoDevice
    import torch_npu  # noqa: F401

    return torch.npu


def slot_value(owner: int, layer: int, param: int, slot: int) -> float:
    """The value filling one slot: distinct per owner, layer, param and slot,
    so a move can be verified bit for bit against where it came from."""
    return float(owner * 1000 + layer * 8 + param * 2) + slot / 64.0


def expert_tensors(slots: int, layers: int, device: torch.device, owner: int = 0,
                   hidden: int = HIDDEN, inter: int = MOE_INTERMEDIATE,
                   dtype: torch.dtype = torch.bfloat16) -> list[list[torch.Tensor]]:
    """``[layer][param] -> tensor[slots, ...]``, laid out like vLLM's experts."""
    out = []
    for layer in range(layers):
        params = [torch.empty(slots, 2 * inter, hidden, dtype=dtype, device=device),
                  torch.empty(slots, hidden, inter, dtype=dtype, device=device)]
        for param, tensor in enumerate(params):
            for slot in range(slots):
                tensor[slot].fill_(slot_value(owner, layer, param, slot))
        out.append(params)
    return out


def _report(name: str, moved_experts: int, per_expert: int, seconds: float,
            extra: dict | None = None) -> dict:
    total = moved_experts * per_expert
    rec = {
        "case": name,
        "experts_moved": moved_experts,
        "bytes_per_expert": per_expert,
        "bytes_total": total,
        "seconds": seconds,
        "gib_per_s": total / seconds / (1 << 30) if seconds else None,
        "seconds_for_64_experts": seconds / moved_experts * 64 if moved_experts else None,
        **(extra or {}),
    }
    print(json.dumps(rec, indent=2))
    return rec


def run_peer(args) -> dict:
    """Two NPUs in one process: ConneX's mover over HCCS device-to-device."""
    from connex.ep import Move

    devices = [int(d) for d in args.devices.split(",")]
    if len(devices) != 2:
        raise SystemExit("--devices needs exactly two NPU ids for the peer case")
    npu = _npu()

    stores, transports = [], []
    for rank, dev in enumerate(devices):
        npu.set_device(dev)
        device = torch.device(f"{DEVICE_TYPE}:{dev}")
        transport = NPUPeerTransport(name=f"ep-r{rank}", device=device)
        store = NPUExpertStore(
            rank, expert_tensors(args.slots, args.layers, device, owner=rank), transport
        )
        transports.append(transport)
        stores.append(store)

    per_expert = expert_bytes(stores[0])
    peers = {0: stores[0].describe(), 1: stores[1].describe()}
    # Pull experts that live on rank 0's slots into rank 1's slots: every
    # layer of each expert, exactly what a repair or a shrink would move.
    moved = min(args.experts, args.slots)
    moves = [Move(layer, expert, args.slots + expert, expert, -1)
             for expert in range(moved)
             for layer in range(args.layers)]

    npu.set_device(devices[1])
    npu.synchronize()
    t0 = time.perf_counter()
    results = stores[1].apply_moves(moves, peers, args.slots)
    seconds = time.perf_counter() - t0
    failures = [(m, err) for m, ok, err in results if not ok]
    if failures:
        raise SystemExit(f"{len(failures)} moves failed, first: {failures[0]}")

    # Correctness: the destination slot must now hold rank 0's bytes, which
    # differ from what rank 1 had there. Stores index their tensors by
    # *local* slot; a Move's dst is global.
    ok = True
    for expert in range(moved):
        for layer in range(args.layers):
            for param in range(len(stores[0].layers[layer])):
                want = slot_value(0, layer, param, expert)
                got = stores[1].layers[layer][param][expert]
                if not torch.equal(got.to("cpu"), torch.full_like(got, want).to("cpu")):
                    ok = False
                    break
    return _report("peer-hccs", moved, per_expert, seconds,
                   {"bytes_verified": ok, "devices": devices,
                    "transport_stats": dict(transports[1].stats)})


def run_hccl(args) -> dict:
    """Two processes: a read is a control RPC plus an HCCL send/recv."""
    import torch.distributed as dist
    from connex.ep import Move

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 2:
        raise SystemExit("the hccl case runs with exactly two processes")
    npu = _npu()
    device_id = int(os.environ.get("LOCAL_RANK", rank))
    npu.set_device(device_id)
    device = torch.device(f"{DEVICE_TYPE}:{device_id}")
    dist.init_process_group(backend=PG_BACKEND, rank=rank, world_size=world)

    base_port = int(os.environ.get("CONNEX_NPU_BASE_PORT", "7701"))
    control = {r: f"tcp://127.0.0.1:{base_port + r}" for r in range(world)}
    transport = HCCLReadTransport(rank, world, control, device=device_id)
    store = NPUExpertStore(
        rank, expert_tensors(args.slots, args.layers, device, owner=rank), transport
    )
    per_expert = expert_bytes(store)

    # Every collective the run needs is issued here, from the main thread of
    # every rank, before the owner starts serving: a group built later from
    # the service thread would wait for a main thread that is not in it.
    transport.init_groups()
    moved = min(args.experts, args.slots)
    descr = [None, None]
    dist.all_gather_object(descr, store.describe())
    peers = {0: descr[0], 1: descr[1]}

    seconds = 0.0
    if rank == 0:
        # Rank 0 owns the experts and only answers reads. It must not sit in
        # a collective while it serves.
        transport.serve()
        if not transport.finished.wait(timeout=args.serve_timeout):
            print(json.dumps({"rank": 0, "error": "reader never finished"}))
            raise SystemExit(1)
    if rank == 1:
        moves = [Move(layer, expert, args.slots + expert, expert, -1)
                 for expert in range(moved)
                 for layer in range(args.layers)]
        npu.synchronize()
        t0 = time.perf_counter()
        results = store.apply_moves(moves, peers, args.slots)
        seconds = time.perf_counter() - t0
        failures = [(m, err) for m, ok, err in results if not ok]
        if failures:
            transport.tell_finished(control[0])
            print(json.dumps({"failed": len(failures), "first": str(failures[0])}))
            raise SystemExit(1)
        verified = True
        for expert in range(moved):
            for layer in range(args.layers):
                for param in range(len(store.layers[layer])):
                    want = slot_value(0, layer, param, expert)
                    got = store.layers[layer][param][expert]
                    if not torch.equal(got.to("cpu"), torch.full_like(got, want).to("cpu")):
                        verified = False
        transport.tell_finished(control[0])
    rec = {}
    if rank == 1:
        rec = _report("hccl-two-process", moved, per_expert, seconds,
                      {"bytes_verified": verified,
                       "transport_stats": dict(transport.stats)})
    transport.close()
    dist.destroy_process_group()
    return rec


def run_control(args) -> dict:
    """ConneX's placement table, epochs and repair over NPU tensors."""
    from connex.ep import DOWN, UP, EPController, LocalEngine, PlacementTable

    devices = [int(d) for d in args.devices.split(",")]
    npu = _npu()
    stores, transports = [], []
    for rank, dev in enumerate(devices):
        npu.set_device(dev)
        device = torch.device(f"{DEVICE_TYPE}:{dev}")
        transport = NPUPeerTransport(name=f"ep-r{rank}", device=device)
        transports.append(transport)
        stores.append(NPUExpertStore(rank, expert_tensors(args.slots, args.layers, device),
                                     transport))

    # One copy of each expert, spread over the ranks, with spare slots -- the
    # AFD-like case where losing a rank loses experts outright and repair has
    # somewhere to put them.
    experts = args.slots
    total_slots = args.slots * len(devices)
    row = [-1] * total_slots
    for expert in range(experts):   # expert e on rank e % R, spare slots left over
        rank = expert % len(devices)
        row[rank * args.slots + expert // len(devices)] = expert
    engine = LocalEngine(stores, experts)
    engine.loader = lambda layer, expert: [
        torch.full_like(stores[0].layers[layer][p][0], float(expert))
        for p in range(len(stores[0].layers[layer]))
    ]
    table = PlacementTable(experts, len(devices), args.slots,
                           [list(row) for _ in range(args.layers)])
    controller = EPController(table, engine)
    controller.push()
    controller.refresh_peers()

    events = []
    t0 = time.perf_counter()
    events.append(controller.drain_rank(1))
    events.append(controller.join_rank(1))
    events.append(controller.fail_rank(1))
    total = time.perf_counter() - t0
    rec = {
        "case": "control-plane",
        "devices": devices,
        "epochs_applied": engine.applied,
        "events": [{k: v for k, v in e.items() if k != "event"} | {"event": e["event"]}
                   for e in events],
        "uncovered_after": len(table.uncovered()),
        "rank_states": {str(r): s for r, s in table.rank_state.items()},
        "seconds": total,
    }
    print(json.dumps(rec, indent=2))
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=("peer", "hccl", "control"))
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--layers", type=int, default=NUM_LAYERS)
    parser.add_argument("--slots", type=int, default=8,
                        help="expert slots per rank (memory: slots * layers * 9 MiB)")
    parser.add_argument("--experts", type=int, default=4, help="experts to move")
    parser.add_argument("--serve-timeout", type=float, default=900.0,
                        help="seconds the owner waits for the reader (hccl case)")
    parser.add_argument("--out", default=None, help="write the record as JSON")
    args = parser.parse_args()

    record = {"peer": run_peer, "hccl": run_hccl, "control": run_control}[args.case](args)
    if args.out and record:
        with open(args.out, "w") as handle:
            json.dump(record, handle, indent=2)


if __name__ == "__main__":
    main()
