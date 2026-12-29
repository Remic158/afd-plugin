# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Dry run of the FFN shrink handover, on CPU, in one process.

The survivor of a 2->1 shrink grows its slot table from 64 to 128 and fills
the new half from the leaving rank, one layer at a time -- the asymmetric
case upstream's scalar ``slots_per_rank`` cannot express. Small shapes, real
structure. Run it before taking cards:

    CONNEX_NPU_DEVICE_TYPE=cpu python reshard_check.py
"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CONNEX_NPU_DEVICE_TYPE", "cpu")
from connex.ep.placement import Move
from expert_store_npu import NPUExpertStore, SlotLayout, reshard_fetch
from npu_transport import NPUPeerTransport

LAYERS, SLOTS, PARAMS = 6, 8, 2          # small shapes, real structure
ROWS = (4, 3)

def fill(owner, layer, param, slot):
    return float(owner * 10_000 + layer * 100 + param * 10 + slot)

def tensors(owner, slots):
    out = []
    for l in range(LAYERS):
        ps = []
        for p in range(PARAMS):
            t = torch.empty(slots, ROWS[p], dtype=torch.float32)
            for s in range(slots):
                t[s].fill_(fill(owner, l, p, s))
            ps.append(t.contiguous())
        out.append(ps)
    return out

# rank 1 is leaving and keeps its 8 slots; rank 0 survives and grows to 16
leaver = NPUExpertStore(1, tensors(1, SLOTS), NPUPeerTransport(name="leaver"))
survivor_old = tensors(0, SLOTS)
survivor = NPUExpertStore(0, survivor_old, NPUPeerTransport(name="survivor"))

layout = SlotLayout({0: 2 * SLOTS, 1: SLOTS})
assert layout.owner(0) == 0 and layout.owner(15) == 0 and layout.owner(16) == 1
assert layout.local(16) == 0 and layout.local(23) == 7
print("layout ok:", layout, "total", layout.total)

# every expert of the leaving rank moves into the survivor's new upper half
moves = [Move(l, SLOTS + s, SLOTS + s, layout.base(1) + s, -1)
         for l in range(LAYERS) for s in range(SLOTS)]

prepared = {}
def prepare_layer(layer):
    old = survivor.layers[layer]
    new = []
    for p, o in enumerate(old):
        t = torch.zeros(2 * SLOTS, ROWS[p], dtype=o.dtype)
        t[:SLOTS].copy_(o)                      # this rank's own experts
        new.append(t.contiguous())
    prepared[layer] = new
    return new

out = reshard_fetch(survivor, moves, {1: leaver.describe()}, layout,
                    prepare_layer, empty_cache=False)
bad = [(m, e) for m, ok, e in out if not ok]
assert not bad, bad
assert len(out) == LAYERS * SLOTS, len(out)

errors = 0
for l in range(LAYERS):
    for p in range(PARAMS):
        t = survivor.layers[l][p]
        assert t.shape[0] == 2 * SLOTS
        for s in range(SLOTS):                  # own half untouched
            if not torch.equal(t[s], torch.full((ROWS[p],), fill(0, l, p, s))):
                errors += 1
        for s in range(SLOTS):                  # new half came from rank 1
            if not torch.equal(t[SLOTS + s], torch.full((ROWS[p],), fill(1, l, p, s))):
                errors += 1
print("slots verified, mismatches:", errors)
assert errors == 0

# the old scalar API cannot express this: one slots_per_rank for both sides
# What upstream's scalar API does with the same moves: dst 8..15 divided by
# slots_per_rank=8 names rank 1, so this rank claims none of them. No error,
# no outcome rows, nothing moved -- the destination half stays as it was and
# the caller is told nothing.
scalar = survivor.apply_moves(moves, {1: leaver.describe()}, SLOTS)
print("scalar API returned", len(scalar), "outcomes for", len(moves), "moves")
assert scalar == [], "expected the scalar API to silently move nothing"

print("reads:", survivor.stats.get("remote_bytes"), "bytes")
print("OK")
