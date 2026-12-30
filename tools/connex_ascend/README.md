# ConneX on Ascend, under AFD

Porting [ConneX](https://github.com/HeterInfra/connex) (SIGCOMM 2026,
Apache-2.0, `pip install connex-ai`) to Ascend NPUs on this codebase, and
what the port says about attention/FFN disaggregation.

ConneX calls itself "endpoint mobility primitives for dynamic LLM serving":
communication endpoints that join, leave, fail and migrate with traffic in
flight. Nine serving scenarios are marked validated in its own README; the
tenth, attention/FFN disaggregation, is marked **Roadmap: no attention/FFN-specific
code yet** (`docs/overview.md`). So this is not a comparison of two systems
that both do AFD -- it is a port of a P/D-era mobility layer onto a newer
disaggregation axis, and a record of what it buys and where it stops.

Short version: **it buys the expensive half.** Its mover carries a whole FFN
rank's experts between two live FFN processes in 2.02 s where the baseline
resize spends 119.8 s reading the same weights off disk. What it cannot buy is
failure recovery -- and the reason is now narrower than this file first claimed.
Ascend's one-sided READ **works on this box**, verified at 19.50 GiB/s with no
fabric configuration at all (section 1), so what is left is that ConneX's own
read path has no Ascend backend written for it. A software gap, and one the
probe in `hixl_probe/` shows is fillable.

## Layout

| File | What it is |
|---|---|
| `npu_transport.py` | Ascend data planes for ConneX's one-sided read surface: `NPUPeerTransport` (one process, several NPUs, HCCS device-to-device) and `HCCLReadTransport` (between processes: a control RPC plus HCCL `send`/`recv`) |
| `expert_store_npu.py` | `NPUExpertStore`, which fixes `ExpertStore`'s CUDA-only stream sync, and `store_from_moe_layers` for binding it to a live AFD FFN worker |
| `move_bench.py` | Moves expert weights between NPUs with ConneX's own `EPController` and reports bandwidth; also runs ConneX's placement epochs over NPU tensors |
| `raw_d2d.py` | Raw HCCS device-to-device baseline, so the mover's framing cost can be separated from the fabric's |
| `reshard_check.py` | CPU dry run of the shrink handover: a 64-slot source read into a 128-slot destination, layer by layer -- the asymmetric case upstream cannot express |
| `hixl_probe/` | A two-process C++ probe that answers whether CANN's HIXL can do a **real one-sided READ** on this box with no device-NIC configuration. It can: 27 GiB in 1.38 s, bytes verified |
| `results/` | The JSON each run writes, as measured on 910B2 cards 6 and 7 |

Install on the box without disturbing the pinned torch:

```bash
pip install --no-deps --target /data/connex/site connex-ai   # then PYTHONPATH=/data/connex/site
```

`connex-ai`'s `install_requires` names `torch`, and vllm-ascend hard-asserts
torch 2.10.0 in CMake, so a resolver that is allowed to move torch takes the
AFD deployment down. `--no-deps` is not optional here. `pyzmq`, `msgpack`
and `safetensors` must be present; they already were.

Every path in here can be dry-run with no NPU:
`CONNEX_NPU_DEVICE_TYPE=cpu CONNEX_NPU_PG_BACKEND=gloo`. Do that before
taking cards -- it is what caught the service-thread deadlock described in
`HCCLReadTransport`'s docstring.

## Measured on 910B2, 2026-12-29

Cards 6 and 7, Qwen3-30B-A3B geometry (48 MoE layers, 128 experts, hidden
2048, moe_intermediate 768, bf16 -- 9 MiB per expert per layer, 432 MiB per
expert over all layers, **27 GiB for one FFN rank's 64 experts**). Every run
verifies the moved bytes against the source owner's expected values, so a
transfer that silently moved nothing would fail rather than post a number.

| what | GiB/s | 27 GiB = one FFN rank's experts |
|---|---|---|
| raw HCCS copy, one call | 19.5 | 1.4 s |
| raw HCCS, expert-sized 9 MiB chunks (399 calls) | 15.7 | 1.7 s |
| ConneX mover, one process, 64 experts x 48 layers (6,144 reads) | 11.0 | 2.45 s |
| **ConneX mover, two processes over HCCL, same shape** | **13.3** | **2.02 s** |
| **HIXL one-sided READ, two processes, owner passive** | **19.5** | **1.38 s** |

Against **119.8 s**, which is what the baseline FFN 2->1 resize spends
loading those same weights from the checkpoint -- 86% of its 138.9 s window.
Every figure here is more than fifty times faster than the disk.

The last row is the one that changed the argument, and it arrived last: a true
one-sided read, where the owner registers memory and then **does not
participate**, is not only possible here but **faster than our RPC path and at
the raw-copy ceiling** -- 27 GiB in 1.38 s against the mover's 2.02 s, every
byte compared. See section 1.

The 8-expert runs are kept in `results/` because the comparison with them is
the most interesting thing in the table:

| case | 8 experts (3.4 GiB) | 64 experts (27 GiB) |
|---|---|---|
| one process, HCCS `copy_` | 10.9 GiB/s | 11.0 GiB/s |
| two processes, HCCL RPC | 5.6 GiB/s | **13.3 GiB/s** |

* **The one-process path is overhead-bound and scales linearly.** An
  8-expert move extrapolated to 2.48 s for 64; the real move took 2.45 s. The
  mover issues one read per (layer, parameter) -- 6,144 reads of 4.5 MiB for
  64 experts -- and raw device-to-device in similar chunks reaches
  15.7 GiB/s, so the gap between 15.7 and 11.0 is ConneX's per-read
  bookkeeping, not the link. That is why `raw_d2d.py` exists: without it the
  mover's number has no ceiling to be compared against.
* **The two-process path is setup-bound, and the extrapolation from 8
  experts was wrong by 2.4x.** Its fixed cost -- the per-pair process groups,
  the ZeroMQ control round trips, the first `send`/`recv` pair warming the
  communicator -- is a constant that 27 GiB amortizes and 3.4 GiB does not.
  Run it at the real size or do not quote it.
* **So the deployment-shaped case is the faster one.** Real FFN ranks are
  separate processes, which is the two-process case, and at full size it beats
  the single-process one (13.3 vs 11.0 GiB/s) because HCCL's `send`/`recv`
  moves a 4.5 MiB range with less per-call work than a cross-device `copy_`
  plus two stream syncs. The number that belongs in the paper is **2.02 s**.

`torch.npu.can_device_access_peer(0, 1)` is True on this box, so a
cross-device `copy_` goes over HCCS rather than through host memory. On a
box without peer access the one-process number would collapse toward the
two-process one.

## What ports cleanly

**The control plane, unchanged.** `connex.directory`, `connex.front_router`,
`connex.epc_client` and `connex.elastic` are pure Python over ZeroMQ,
msgpack and numpy. Nothing in them touches a device. Logical endpoint ids,
leases, membership events, the route cache with epochs and `ElasticPeerSet`'s
join/leave/migrate handling all run on an Ascend host as they do anywhere
else. Confirmed running on the box, not merely inspected.

**The placement model.** `connex.ep.placement` (`PlacementTable`, epochs,
`plan_repair`, routable masks) is arithmetic over integer maps. It is
device-independent and it is the most useful thing in the repository for our
purposes: a versioned statement of which rank may serve which expert, with a
two-epoch protocol that guarantees no step mixes two placements.
`move_bench.py control` drives `drain_rank`, `join_rank` and `fail_rank`
through `EPController` over NPU-shaped tensors; each advances an epoch with
no failed moves and no uncovered expert.

**The expert mover, with one fix.** `connex.ep.mover.ExpertStore` addresses
expert weights as `w[slot]` per layer and pulls rows from a peer into a local
slot. The addressing is device-neutral and vllm-ascend's `RoutedExperts`
exposes exactly the slot-indexed views it needs (`get_expert_weights()`, the
same views Ascend EPLB moves). The fix is in `expert_store_npu.py`.

One API trap worth recording: `ExpertStore` keeps its index tensors by
*local* slot while `Move.dst` is a *global* slot id. Verifying a move against
`dst` directly reads out of bounds, or silently reads the wrong slot on a
larger table.

## What does not port, and why

### 1. One-sided reads: available after all, and faster than the RPC we built

**This section was wrong twice and is now measured.** It first said Ascend has
no one-sided reads. It then said the capability exists but our container cannot
reach it. Both were inferences; the third version is a run. Ascend *does* have
one-sided transfer, it is present in the stack we are running, **and it works
here with no fabric configuration at all.** CANN 9.3.0.P253 on this box ships **HIXL** (`libcann_hixl.so`,
`include/hixl/hixl.h`, a Python binding) and the **ADXL** engine headers, and
the primitive is first-class rather than implied. `include/hixl/hixl_types.h:61`:

```c
enum TransferOp { READ, WRITE };
```

with `TransferSync` / `TransferAsync(const AscendString &remote_engine,
TransferOp operation, const std::vector<TransferOpDesc> &op_descs, ...)`,
`RegisterMem(const MemDesc &, MemType, MemHandle &)`, and a `TransferOpDesc`
carrying a `uintptr_t remote_addr`. Register memory, then issue a READ against a
named remote engine at a remote address: RDMA-read semantics, which is exactly
what ConneX's design asks for. `libhccl.so` also carries `HcclGetRemoteBuff`,
`HcclChannelGetRemoteMems`, `HcclCommMemReg` and `HcclDevMemAcquire` -- found
with `strings` and `grep -rl`, **not** with `nm -D --defined-only`, which shows
none of them, so anyone re-checking with nm alone will wrongly conclude they are
absent. vllm-ascend's own KV-pool guide documents Mooncake's
`protocol: ascend` path -- HIXL underneath -- on the **800I/800T A2 series**,
which is this chip, and describes "HCCL one-sided connections" created lazily
with a one-sided listen port. So the capability exists on this hardware
generation and is shipped in the CANN we are running.

**And it runs on this box with no device NIC at all, which is the part nobody
expected.** This container has no `/etc/hccn.conf`, no `hccn_tool`, only `eth0`
and `lo` in `/sys/class/net`, and `npu-smi info -t ip -i 0` answers "This device
does not support querying ip" -- so the A2 direct-transmission path documented
for this series (`HCCL_IF_IP`, `HCCL_SOCKET_IFNAME`,
`HCCL_INTRA_ROCE_ENABLE=1`) cannot be brought up, and
`mooncake-transfer-engine-npu` 0.3.14.post1 is installed and unusable. The
reason that turns out not to matter is in `hixl.h:40`: **a HIXL engine is named
by a host address**, `host_ip:host_port` or `host_ip`, with the RDMA settings as
*options* rather than prerequisites, and `MemType` offering `MEM_DEVICE`.

`hixl_probe/` tests exactly that, in the shape a one-sided read has to have. The
owner initializes on `127.0.0.1:40291` so it listens, fills a device buffer with
a known pattern, registers it `MEM_DEVICE` with `local_only = false`, publishes
its device pointer, and **then does nothing** -- a read that needed the owner to
act would not be one-sided. The reader initializes on `127.0.0.1`, connects,
registers its own device buffer and issues
`TransferSync(remote, READ, {local_addr, remote_addr, len})`. On cards 6 and 7:

```
capability CLIENT_SERVER_COMM=1 AUTO_CONNECT=1
Connect -> 0 (SUCCESS)
READ iter 0: 1.3872 s, 19.46 GiB/s
VERIFY PASS: 0 mismatched bytes of 28991029248
READ iter 1: 1.3845 s, 19.50 GiB/s
```

**27 GiB -- one FFN rank's 64 experts -- read one-sidedly in 1.38 s, every byte
compared against the owner's pattern.** Reproduced independently on a second run
by the thread that owns the box, from a separate build and with the box idle:
**1.3846 s, 19.50 GiB/s, 0 mismatched bytes of 28,991,029,248** against 1.3845 s
and 19.50 here. Two hands, four figures.
 That is faster than our RPC mover's
2.02 s and sits at the raw `copy_` ceiling of 19.5 GiB/s, which says the
one-sided path costs nothing over a local device-to-device copy. A 452 MiB
single-expert read measured the same rate (19.44 GiB/s), so it is not a
large-transfer artefact.

**What that leaves, stated as the two things it actually is.** First, the gap is
now entirely ConneX's: `connex-rs` is Rust over UCX with RDMA and GPUDirect and
has **no Ascend backend**, so reaching HIXL from ConneX means writing one. That
is real work, but the probe is 234 lines and the existence proof is done.
Second, **the probe is same-host**: both processes are on one node, which is the
AFD case here, where FFN ranks are processes on one box. A *cross-node*
one-sided read would need the device NICs this container does not have, so
nothing here shows that a multi-node failover works, and the write-up should not
imply it.

Our own `HCCLReadTransport` predates this result, and it is kept because it is
what the measurements in this file were taken with:
`HCCLReadTransport` implements a "read" as an RPC: the reader asks the owner
for a byte range over ZeroMQ and the owner answers with `dist.send` while the
reader posts `dist.recv`. The bytes cross the same fabric, and for a
*planned* move that is sufficient, and at full size it is the fastest path we
measured: 13.3 GiB/s, 2.02 s for a whole FFN rank's experts.

It is not sufficient for the reason ConneX is one-sided. Its own design notes
say a dead owner must surface as an error within a timeout instead of a hang,
which is what lets a transfer finish for the survivors and what lets a reader
pull state out of a peer that is already failing. An RPC-served read needs
the owner alive, scheduled and cooperating -- and now we know that is a property
of **our transport**, not of the hardware, because the HIXL path above asks
nothing of the owner once its memory is registered.

**So the gap that survives the port is a software one, and it is ConneX's.**
With the transport as shipped in this directory, experts can be pulled from a
rank that is *leaving* but not from one that has *failed*, because an RPC needs
a live owner. With HIXL underneath instead, the owner does not participate, so
that restriction goes -- and the paper should say that the limitation is
**ConneX having no Ascend backend for its read path**, not anything about the
accelerator or the fabric.

Two honest residuals. The HIXL path is **measured but not integrated**: nothing
in `expert_store_npu.py` uses it yet, so "2.02 s" remains the number for the
working port and "1.38 s" is the number for the transport underneath it. And it
is **same-host only** here, which covers AFD's FFN ranks but says nothing about
failover across nodes, where the missing device NICs would matter again.

### 2. The shrink handover cannot be expressed in upstream's API at all

This one was found by building the call site the elastic path will use, and
it is the sharpest "ported but not usable" result in here.

`apply_moves` takes **one scalar `slots_per_rank`** and uses it for both ends
of a move: `m.dst % slots_per_rank` for the destination and
`m.src % slots_per_rank` for the source. That is exactly the assumption a
resize breaks. During an FFN 2->1 shrink the survivor holds 128 slots and the
rank it is reading from still holds 64, so no single scalar describes both
sides, and global slot ids stop being `rank * slots_per_rank + local`.

The failure mode is the worst available: handed the correct moves with the
survivor's own count, `m.dst // slots_per_rank` names the *other* rank, this
rank claims none of the moves, and `apply_moves` returns an **empty list** --
no error, no outcome rows, nothing moved, destination slots left as they
were. `reshard_check.py` asserts that no-op so it cannot come back.

`SlotLayout` replaces the scalar with a count per rank, and
`NPUExpertStore._apply_moves_layout` resolves both ends through it.

A second shape assumption sits behind it: `layers`, the flat byte views and
the transport registrations are all bound in `__init__`, and `describe()`
publishes raw `data_ptr()` values -- but a shrink must *reallocate* each
layer's expert tensor to the larger slot count, so the storage the store was
built on stops existing part way through. `rebind_layer` re-registers one
layer's new storage mid-handover, and `reshard_fetch` drives the order that
keeps this inside a 64 GB card:

> per layer: allocate the full-size tensors and copy this rank's own experts
> in, rebind the store, run that layer's moves, return the freed blocks.

Each constraint in that order was measured rather than guessed. Allocating in
bulk cannot work at all -- 27 GiB plus 54 GiB is 81 GiB on a 64 GB card, and
the card at one FFN rank was already 98% full. The per-layer walk only fits
if the freed half-size blocks are **returned**: with them left in the caching
allocator the walk peaks about 6 GiB above its final footprint, because a
freed 64-slot block does not fit the next 128-slot request; with them
returned it peaks 0.19 GiB above. The walk itself costs 0.26 s for 48 layers,
of which the copy of this rank's own 27 GiB is 0.05 s -- HBM speed, as it
should be, since that half never leaves the card.

### 3. Three CUDA assumptions that fail silently rather than loudly

Each of these is a CUDA call guarded by a device-type test that an NPU
simply fails, so the code does nothing instead of raising:

* `ExpertStore.apply_moves` drains the device stream only when
  `device.type == "cuda"`. On an NPU the local slot-to-slot copies and the
  checkpoint loads are asynchronous and never waited for, so the controller
  publishes a destination slot as routable while its weights are still in
  flight. This is a correctness bug, not a performance one, and it is
  invisible in any test whose tensors are on CPU. Fixed in `NPUExpertStore`.
* `ExpertStore`'s CUDA-IPC peer-to-peer fast path keys on `is_cuda`, so it is
  skipped. The Ascend equivalent (device-to-device `copy_` between two
  devices of one process) is in `NPUPeerTransport`.
* `connex.pd.dataplane.is_device_ptr` asks `libcuda` whether a pointer is
  device memory, and answers False for every NPU pointer. The PD path then
  treats device memory as host memory, including in the zero-copy threshold
  logic that its own comments say segfaults when it is wrong.

A port that only ran the test suite would ship all three, because the suite
is CPU-only. They are the concrete answer to "how much work is a backend
port": not the transport, which is a few hundred lines, but the silent
device-type guards scattered through code that was never meant to meet a
third accelerator.

### 4. Granularity: mobility assumes a re-pointable connection

ConneX moves an endpoint by changing where its logical id resolves to: the
peer reconnects, in-flight steps are re-sent, nothing else in the deployment
is aware. That works because its data plane is connection-oriented
point-to-point RDMA, so a connection can be torn down and rebuilt against a
new address while the rest of the system keeps running.

AFD's attention/FFN exchange is a **collective** over the whole A+F pool,
executed every layer -- 48 times per token on Qwen3-30B-A3B, 144 collectives
per token counting the FFN pool's own gather and reduce-scatter. HCCL
communicators are built from a `rootInfo` rendezvous and their membership is
fixed at creation. So ConneX's primitives move work between endpoints at
*request* granularity -- a PD handover, a pipeline-stage failover, an agent
session migration, each of them "keep this request correct while its endpoint
changes" -- and AFD's problem is "keep a collective correct while its
membership changes mid-step". `connex.ep` is the closest thing in the
repository and it is still placement *within* a fixed EP group: it changes
which rank serves an expert, never how many ranks the all-to-all spans.

That remains a real mismatch of models. What it is **not** is a reason the
port cannot help, and an earlier draft of this file said it was. It is also
not what blocked a kept actor from rejoining: that turned out to be
process-global state in the serving stack, not communicator membership. Keep
the two apart -- the granularity mismatch is about what ConneX's primitives
express, and it would stand even on a fabric that allowed membership changes
freely.

## What the port is worth to the paper

**It addresses the expensive half of the window, and the expensive half is
most of the window.** The baseline FFN 2->1 resize on Qwen3-30B-A3B takes
138.9 s, of which 119.8 s (86%) is one FFN card reading 56.87 GiB of experts
off disk into a fresh process. Everything else together -- drain, pause, Ray
placement, actor spawn, CPU binding, resume -- is under 15 s, and creating
and warming the HCCL communicators inside that is 0.90 s. ConneX's mover
carries the surviving rank's 27 GiB between two live FFN processes in
**2.02 s**. That is not a marginal improvement on the dominant term; it
removes it.

Stated precisely, because the mechanism is resharding and not "keeping the
weights": a 2->1 shrink takes the survivor from 64 local experts to 128, so
its MoE tensors are reallocated and the new half filled either way. What
keeping the process alive buys is the *source* of that half -- the leaving
peer's memory rather than the checkpoint. So of the 56.87 GiB the baseline
reads, 27 GiB is the half that changes owner and is what the mover carries,
and the other 27 GiB is the survivor's own, never written and never read
again. A grow reshards the same volume in the other direction, which is why
both directions land near two seconds and neither is free.

**Scope, so the two halves of the paper are not conflated.** This is an
argument about 27 GiB that currently comes off disk once per resize. It is
not an argument about the steady-state exchange: at 2A2F that payload is
about 12 MiB per step in 128 KiB messages, which is latency-bound, so its
floor is 96 collectives times a fixed per-collective cost and more bandwidth
buys nothing there. Expert movement is a bandwidth problem; the per-token
exchange is not.

**What the shrink then projects to, as of 2026-12-29 21:47.** The arithmetic
is now built from measured terms, with one substitution rather than a sum. A
matched warm FFN 2->1 shrink took **66.0 s**, of which **48.15 s** was reading
weights; everything else is 17.85 s and already includes the communicator
rebuild. Replace the weight read with the measured movement -- 2.02 s over
this mover plus 0.26 s of local re-shard -- and the window projects to
**about 20 s**, against 66.0 s warm and 138.9 s cold.

Call it a projection, not a result: no shrink has yet run end to end with the
weights resident. Two things about the 17.85 s are worth knowing before
citing it. Its sub-terms are intervals between adjacent server-log lines, so
each absorbs anything unlogged inside it, and only the weight load prints a
duration of its own. And the kept-rank communicator question is settled
rather than bracketed: the process that survived that shrink created its AFD
groups and warmed its HCCL communicators in **0.906 s**, against 0.870 s for
the matched fresh process -- within 4%. So the 9.4 s from the bare
three-process test was mostly a keeper waiting for joiners, which has no
counterpart in a shrink, and it does not belong in this arithmetic.

That last point also bounds what this work is worth. A kept rank rebuilding
its own communicators in under a second means the shrink path has no fabric
cost left to optimise: transport and re-shard together are 2.3 s of a 20 s
projection, and the rest is pause, Ray placement, warm-up and resume. Moving
bytes faster is finished work; the remaining window is orchestration.

**Retracted from an earlier draft of this file:** that ConneX "cannot touch
the communicator half" and that "porting it is the demonstration, not the
fix". Both rested on the upstream comment at `afd_plugin/elastic/ffn.py:92`,
which says a kept FFN actor cannot re-establish its HCCL communicators across
a world-size change and stalls to the 180 s timeout. That case was then
tested directly: a process joined a group of 2, its partner left, it
destroyed its process group and joined a **new group of 3** with two fresh
peers over the same `file://` rendezvous -- 0.22 s to tear down, 9.4 s to a
correct collective on all three ranks, no stall. That 9.4 s has since been
superseded for the shrink direction by the 0.906 s above, and most of it was
the keeper waiting for joiners; it survives only as evidence that a
differently-sized rejoin is permitted at all. That experiment is separate work (branch
`a2-mc2-connector`, `VLLM_AFD_KEEP_FFN_ACTORS=1`).

**And the two pieces fit together rather than competing.** Keeping weights
resident across a resize needs more than the switch, because the FFN resize
path calls `release_roles()` on every actor *before* deciding who survives:
the executor is torn down and the weights freed, so a kept process reloads
from disk regardless. Sparing the survivors that teardown is exactly the
window in which a mover can hand experts over card to card. ConneX supplies
the mover and the placement epochs that make the handover safe to route
against; the plugin has to supply the survivor who is still holding the
weights when it starts.

**Which direction that is available in, as of 2026-12-30 00:18.** Keeping FFN
actors alive was tested inside the real deployment. For most of a night the two
directions did not behave alike -- a shrink re-entered and served, a grow failed
every time from a clean boot -- and the cause turned out to be worth more than
the symptom.

**A kept process cannot re-enter a collective init that is guarded by
process-global state it still holds.** `vllm_ascend.distributed.parallel_state`
keeps eleven module-level group globals, and
`init_ascend_model_parallel()` opens with `if model_parallel_initialized():
return`, where that predicate is `_MC2 is not None`. The only production caller
of `destroy_ascend_model_parallel()` anywhere in the stack is the FaaS platform
path, and vLLM's `cleanup_dist_env_and_memory()` has no way to reach it. So a
surviving FFN actor finished its release with `_MC2` still set, returned early
on re-init, and **created none of the Ascend groups while the fresh rank created
all of them.** Those are `new_group` calls, collective over the whole world, so
the newcomer blocked on one the survivor would never join -- with the store
connections established in both directions and nothing to log on either side.

Calling `destroy_ascend_model_parallel()` on a survivor before
`cleanup_dist_env_and_memory()` fixes it: **grow 4:1 -> 4:2 now returns 200 in
93.8 s with no rendezvous errors**, with two FFN pids in the run rather than
four, and the survivor logging that the globals *were* set when it released. The
shrink arm of the same build still works, at 74.6 s against 66.0 s and 77.1 s
measured earlier, so the fix costs the working direction nothing measurable --
and at 2:2 it logged one reset per survivor, so every kept actor observed was
carrying that global.

Three things that were ruled out along the way, recorded so a reader does not
re-derive them: HCCL window size and `HCCL_BUFFSIZE` alignment (a grow failed at
2048/512, 512/512, 256/256 and with no `pg_options` at all); device memory (the
card is ~60 GB free throughout, since release empties it in 11 s); and arrival
skew, killed twice over -- `HCCL_CONNECT_TIMEOUT` raised from CANN's 120 s floor
to 600 s still failed at 637.7 s, and the working run shows the **same 27 s
skew** between the two ranks as every failing one. The
`gRsCb is NULL` / `GetLocalHostIP` / `server[0.0.0.0]` lines that looked like the
cause belong to a teardown plog written minutes after the failure, and are
absent from a successful shrink's plog entirely.

**What this means for the mover, and the distinction matters.** The grow path is
now *reachable* -- a fresh rank can join a group with a survivor -- but it is not
yet cheap: `release_role` still tears down the executor, so the survivor reloaded
weights for 30.54 s, and 93.8 s is a working grow rather than a fast one.

The two directions also need the handover pointed opposite ways, which is worth
settling before either is built. On a **shrink** the survivor must *acquire* the
leaving rank's 27 GiB, so the handover runs survivor-as-reader. On a **grow** the
survivor *sheds* half its experts and needs nothing, while the newcomer must
acquire 27 GiB -- so it runs newcomer-as-reader, and it requires the survivor to
still hold the half it is about to give up until the newcomer has read it. That
ordering is exactly what ConneX's two-epoch placement protocol is for: route away
from a slot, copy, then publish the destination as routable.

As the path stands, a grow reads the same 27 GiB **twice**: the survivor reloads
the experts it already had, because the executor teardown precedes the decision
about who survives, and the newcomer then reads from disk the very half the
survivor was holding moments earlier. In wall-clock terms only the second read
costs anything -- the survivor's 30.54 s sits entirely inside the newcomer's and
finishes about 14 s earlier, with both connector inits then landing within a
millisecond of each other -- so the redundant read is wasted I/O rather than
wasted window. It still pins the call-site constraint: **the shed cannot happen in
`release_role`**, because the half being shed is what the newcomer needs; it has
to happen after the newcomer is in the group.

**The baseline these are measured against, with error bars.** Three
shrink/grow cycles on one 2:2 boot, warm cache, replace-all path: shrink
**72.1 s mean** (70.5, 75.4, 70.5 -- 6.8% spread) and grow **88.3 s mean**
(92.7, 87.1, 85.2 -- 8.5%). Quote the means, not a single window: any one figure
carries about +-4% before anything in the deployment changes. The grow's three
points **decrease monotonically**, which is a trend rather than scatter -- most
likely the page cache still warming across cycles -- so 85.2 s is not a warm
floor and should not be quoted as one.

Against that range, the kept-actor arms (grow 93.8 s, shrink 74.6 s) sit inside
it or at its top. So the model-parallel reset **buys reachability and no time**,
which is what the executor teardown predicts and is now a measurement rather than
a prediction.

**And under load it costs the same requests, which is the number this port is
aimed at.** The C1 FFN cycle was re-run at 8 req/s with the kept actors enabled,
3,920 requests per arm, against the same control:

| | control | FFN cycle, kept actors |
|---|---|---|
| refused | 0 | **1,449 = 36.96%** |
| resize windows | -- | 82.3 s + 92.9 s = **175.2 s (36.5% of 480 s)** |
| TPOT p50 | 0.264 s | 0.263 s |
| goodput | 7.379 req/s | 4.856 req/s |

Three readings, and the third is the one that matters here. The **refusal
fraction equals the window fraction for the third time** (36.96% against 36.5%),
and **within this one run the goodput ratio, the served-rate ratio and
1 - the refusal fraction agree to three decimals: 0.630, 0.630, 0.6304.** That is
the same law demonstrated inside a single run rather than across two, which is
the stronger form of it.
**Keeping the actors alive does not reduce refusals**: 37.0% against the
published 34.3%, windows 175.2 s against 161.5 s. That is inside the baseline
spread above and the boot followed a container restart, so it should be written
as no measurable improvement rather than as a regression -- but it must not be
written as a benefit. At a matched 1.5 s TTFT bound the goodput ratio is **0.630
against the replace-all run's 0.657**, 2.7 points worse, which is the same
2.7 points as the gap between their refusal fractions.

*Withdrawn from the first version of this paragraph*: "the goodput ratio is 0.658
against 0.657, so the reading reproduces exactly". Those two figures were scored
at **different TTFT bounds** -- 1.0 s here, because `analyze.py` scores against
the bound recorded in the trace, against 1.5 s for the baseline -- so they were
never comparable, and the agreement was the bound flattering the kept-actor arm
by three points. Caught by the coordinator. What does reproduce across all three
code paths is refusal fraction against window fraction (22% / 21.2%,
34.3% / 33.6%, 36.96% / 36.5%).

And the reason is in the run's own log, which is why this is evidence rather than
a null result. **The survivor reloads weights in both directions even with the
actors kept** -- `Loading weights took 53.75 seconds` at the shrink and
`38.37 seconds` at the grow, with the newcomer's own read taking 22.12 s --
exactly as `release_role` tearing down the executor predicts.

Put as a share rather than as "the window is still a weight read", which
overstates it. **In this kept-actor run** the longest single weight read covers
**53.75 s of the 82.3 s shrink window (65%)** and **38.37 s of the 92.9 s grow
window (41%)**, warm page cache throughout. The replace-all baseline at the same
load -- a different run, windows 72.9 s and 88.6 s, and the one the motivation
figure plots -- gives **61% and 38%**. Name the run beside either pair; they are
not two estimates of one quantity. So a weight read is the largest term in every
window measured and the majority of only the shrink; the remainder -- drain, pause, Ray, import, warm-up,
resume -- is what no transport can touch. It is still the term the 2.02 s
transfer replaces, and nothing in the resize path has begun to avoid it.

**And the ordering is cache-dependent, which the projections below have to
carry.** In this run the survivor finished *last* at the grow, 17 s after the
newcomer (02:53:23 against 02:53:40) -- the reverse of the `mpreset-grow` arm the
51.5 s projection is built on, where the survivor's 30.54 s hid inside the
newcomer's 44.27 s. The order flipped because this newcomer read from a warm
cache (22.12 s against 44.27 s) while the survivor's reload stayed long. So "the
survivor's reload is free in wall-clock terms" holds only while the newcomer's
read is the slower of the two, and replacing the newcomer's read with a 2.02 s
transfer is precisely what stops that being true. Replacing only the newcomer's
read would leave the survivor's ~38 s standing.

**The honest ceiling, which a reviewer will find if we do not state it.** That
93.8 s grow breaks down from its own timestamps as roughly 8 s of drain, pause and
release; **7.9 s of Ray actor spawn**; **23.9 s of Python, torch and vLLM import**
in the newcomer; **46.7 s between the newcomer's distributed-init announce and the
end of its weight read**; and 7.4 s of connector group creation and first
dispatch.

Two numbers inside that last term, and the distinction decides the arithmetic:
vLLM's own loader reports **44.27 s** for the read, while **46.7 s** is what the
window pays, the extra 2.4 s being model construction and runner setup that
happens whether the weights arrive from a disk or a fabric. The mover replaces the
44.27 s, not the 46.7 s. So that interval becomes 2.4 s of setup plus 2.02 s of
transfer, about 4.4 s, and the grow projects to **≈51.5 s** -- of which **31.8 s
is creating a process and importing torch.**

**That projection assumes the survivor keeps its weights, and today it does not.**
The resize fires both reads at once -- the survivor's starts at 00:16:34.04 and the
newcomer's at 00:16:34.24, **200 ms apart** -- so the survivor's 30.54 s is free
only because the newcomer's 44.27 s runs 14 s longer and hides it. None of it
precedes the newcomer's read, so all of it is exposed the moment that read goes
away: the gate from the newcomer's announce to connector init is 48.7 s today, and
with the mover the survivor still cannot finish before 32.8 s after that announce.
So the grow lands at **77.9 s**, not 51.5 s, until the survivor stops reloading:

* mover alone: 93.8 -> **77.9 s**, 15.9 s bought
* mover plus a weights-resident survivor: 93.8 -> **51.5 s**, 42.3 s bought

The two pieces therefore have to land together to be worth either number. Stated
plainly because a reviewer will do this arithmetic: 17% on its own looks thin, and
the same work as the prerequisite for 45% does not.

And the 51.5 s figure itself **assumes the survivor stops reloading**. It does not
account for the survivor's own read, which the `mpreset-grow` arm hid only because
that newcomer read cold and finished 14 s later; in the kept-actor run, with a warm
cache, the survivor finished **last**. Replace the newcomer's read with a transfer
of either speed and the survivor's ~38 s becomes the critical path. So the mover
and the weights-resident-survivor fix are not merely better together -- without the
second, the projection is simply wrong.

Either way ConneX removes the largest term and then stops being the bottleneck:
after it lands the dominant cost is process creation and interpreter warm-up,
which no transport can touch. Substituting the one-sided 1.38 s for the mover's
2.02 s moves that projection by six tenths of a second.

Say that carefully, because the obvious overstatement is wrong: **every byte that
has to cross between processes is now effectively free; the bytes that remain are
a process re-reading what it never should have dropped.** The survivor's 38.37 s
weight load at the grow is a disk read, not a wire transfer, and no transport
touches it -- the survivor is not pulling from a peer, it is re-reading weights
it was already holding because `release_role` tore down the executor that owned
them. The fix for that is "stop freeing resident weights", not anything
transport-shaped.

**And the standby question is measured rather than argued, in both halves.** Ray
starts the actor's process **eagerly** -- the newcomer's plog filename puts its
start 3.8 s after the prespawn call, where a lazy start would have shown nothing
until `initialize_role` -- so the two terms are 3.8 s of spawn and 25.2 s of
import, and the import is the one that matters. But a standby created at resize
time buys **nothing**: measured at **90.9 s against a 90.1 s control**, 0.8 s
worse and inside the window spread, because `prespawn()` fires in the same second
as the survivor's release, so the 25.2 s of importing begins only once the old
topology is already gone. Nor can it be fixed by calling it earlier: drain, pause
and release together are about 8 s against 29 s of spawn plus import, so there is
not enough window to hide it in.

What the arithmetic asks for instead is a **permanently warm spare**: a process
that imports once at boot rather than at resize time. That is a different change
from a resize-time prespawn, and it is the only remaining way to reach the
25.2 s.

**On Ascend it costs a reserved card, and that correction matters more than the
idea.** `FFNActor.__init__` reads its accelerator ids from its placement-group
bundle and sets `ASCEND_RT_VISIBLE_DEVICES` at creation, and CANN reads that
variable **at library load**, not at `aclInit` -- which is the same property that
made an actor on a CPU-only bundle unable to resolve a device at all. So the
import *is* the binding: a warm spare is warm for **one** card and holds that
card's bundle for as long as it lives. There is no card-agnostic warm actor to
hand a device later, because Ray cannot reschedule an actor onto another
placement group after creation. The honest trade is **about 29 s of grow window
for one reserved card**, which on this box is often unaffordable: 6:1 already
uses seven of eight, so the spare would occupy the only card a grow could expand
onto.

One variant escapes the trade, and it fits what elasticity is for: **keep the
spare on the card a shrink has just vacated.** In the shrunk state that card is
idle anyway, and a grow back is the likeliest next operation, so the spare costs
nothing exactly when it pays. The common shrink-then-grow cycle gets a nearly
free grow, and only a grow past the previous high-water mark pays the full 29 s.
Unbuilt and unmeasured -- no number should be attached to it yet. The **shrink** has no such ceiling,
because no new process is created at all, and it is also the direction the
published C1 row already measures -- so it is where a before-and-after lands on
numbers a reviewer can check. Two directions, two numbers, and the shrink is the
headline.

The shrink direction remains the simpler case for a different reason: **the whole
handover happens inside the pre-resize communicator.** Every participant, the
survivor and the rank about to leave, is already a member, so the per-pair
subgroups can be built before the world narrows and no new rendezvous is needed
at all.

**And it sharpens what the paper should claim.** "HCCL fixes communicator
membership at creation" is true, and it was never what stopped us. The blocker
was process-global state in the serving stack, surviving a teardown that every
other participant performed by exiting. That is a seamlessness bug of exactly
the kind this paper is about, and it has nothing to do with the network --
which leaves the ConneX limitation below standing on its own, where it belongs.

So the honest summary for the venue is two-sided, and both sides are results:

* **Positive:** a transport layer built for P/D disaggregation ports onto AFD
  far better than its own roadmap suggests, and removes 86% of the resize
  window on real hardware -- measured, bytes verified, with its own
  controller driving the move.
* **Negative, and precise:** it cannot bring its failure-time guarantees
  with it as shipped, because **ConneX's data plane has no Ascend backend** --
  `connex-rs` is UCX/RDMA/GPUDirect -- so our port serves reads by RPC, which
  needs a live owner. Planned resize gets cheap; failure recovery still reads
  the checkpoint. State that as a limitation of **ConneX's port**, not of the
  accelerator: CANN's HIXL does a real one-sided READ on this box, measured at
  **19.50 GiB/s with 27 GiB verified** and with no device NIC configured at
  all, so the capability the design rests on is there and unclaimed. The
  residual is that it is unintegrated, and same-host only here.
  Everything else that blocked a resize on this stack turned out to be
  software state in the serving framework, not the network.

## Status

Written against ConneX `d334cf7` (Dec 2026) and read against vllm-ascend's
`RoutedExperts`. Hardware results in `results/`, measured on 910B2 cards 6
and 7 on 2026-12-29 with the pinned torch 2.10.0 / torch_npu 2.10.0.post7 /
CANN 9.3 stack. `reshard_check.py` is the CPU dry run of the handover and needs no NPU.

Not yet done: a HIXL-backed transport. `hixl_probe/` shows the primitive works
and beats the RPC path (1.38 s against 2.02 s for 27 GiB), but nothing in
`npu_transport.py` calls it yet, so every measurement in this file was taken
over the RPC transport. That is the highest-value next piece of work here, and
it is a `register / connect / TransferSync(READ)` wrapper behind the same
`read_many` surface the store already uses.

Also not yet done: binding `store_from_moe_layers` and `reshard_fetch` to a live
`AFDQwen3MoeForCausalLM` inside a running deployment. `prepare_layer` is
where that binding goes -- the real caller has to point the model's own
expert parameters at the new storage, which nothing in here can do for it.
The elastic resize path itself is deliberately not touched here -- sparing
survivors the executor teardown, and the Ascend model-parallel reset that now
lets a grow complete, are the other half of the same mechanism and are owned
alongside this one.
