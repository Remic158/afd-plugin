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
disaggregation axis, and a record of where it stops.

## Layout

| File | What it is |
|---|---|
| `npu_transport.py` | Ascend data planes for ConneX's one-sided read surface: `NPUPeerTransport` (one process, several NPUs, HCCS device-to-device) and `HCCLReadTransport` (between processes: a control RPC plus HCCL `send`/`recv`) |
| `expert_store_npu.py` | `NPUExpertStore`, which fixes `ExpertStore`'s CUDA-only stream sync, and `store_from_moe_layers` for binding it to a live AFD FFN worker |
| `move_bench.py` | Moves expert weights between NPUs with ConneX's own `EPController` and reports bandwidth; also runs ConneX's placement epochs over NPU tensors |

Install on the box without disturbing the pinned torch:

```bash
pip install --no-deps connex-ai      # pyzmq, msgpack, safetensors by hand if absent
```

`connex-ai`'s `install_requires` names `torch`, and vllm-ascend hard-asserts
torch 2.10.0 in CMake, so a resolver that is allowed to move torch takes the
AFD deployment down. `--no-deps` is not optional here.

## What ports cleanly

**The control plane, unchanged.** `connex.directory`, `connex.front_router`,
`connex.epc_client` and `connex.elastic` are pure Python over ZeroMQ,
msgpack and numpy. Nothing in them touches a device. Logical endpoint ids,
leases, membership events, the route cache with epochs and `ElasticPeerSet`'s
join/leave/migrate handling all run on an Ascend host as they do anywhere
else.

**The placement model.** `connex.ep.placement` (`PlacementTable`, epochs,
`plan_repair`, routable masks) is arithmetic over integer maps. It is
device-independent and it is the most useful thing in the repository for our
purposes: a versioned statement of which rank may serve which expert, with a
two-epoch protocol that guarantees no step mixes two placements.

**The expert mover, with one fix.** `connex.ep.mover.ExpertStore` addresses
expert weights as `w[slot]` per layer and pulls rows from a peer into a local
slot. The addressing is device-neutral and vllm-ascend's `RoutedExperts`
exposes exactly the slot-indexed views it needs (`get_expert_weights()`, the
same views Ascend EPLB moves). The fix is in `expert_store_npu.py`.

## What does not port, and why

### 1. One-sided reads do not exist for us on this hardware

ConneX's data plane is `connex-rs`: Rust over UCX, RDMA, GPUDirect. None of
that exists on Ascend. Its documented fallback is the Mooncake Transfer
Engine, and `mooncake-transfer-engine-npu` is installed on the box -- but
Mooncake's Ascend transports (`ascend_direct`, built on CANN's ADXL/HIXL)
require `/etc/hccn.conf` for the parameter-plane NIC topology, and this
container has no RoCE fabric exposed (no `hccn.conf`, no `hccn_tool`).

What is left is HCCL, which has no remote memory access at all. So
`HCCLReadTransport` implements a "read" as an RPC: the reader asks the owner
for a byte range and the owner answers with `dist.send` while the reader
posts `dist.recv`. The bytes cross the same fabric at the same speed, and for
a *planned* move that is sufficient.

It is not sufficient for the reason ConneX is one-sided. Its own design notes
say a dead owner must surface as an error within a timeout instead of a hang,
which is what lets a transfer finish for the survivors and what lets a reader
pull state out of a peer that is already failing. An RPC-served read needs
the owner alive, scheduled and cooperating. **On Ascend, ConneX's failure-time
primitives degrade to planned-move primitives.** Its elasticity survives the
port; its failover does not.

### 2. Three CUDA assumptions that fail silently rather than loudly

Each of these is a CUDA call guarded by a device-type test that an NPU
simply fails, so the code does nothing instead of raising:

* `ExpertStore.apply_moves` drains the device stream only when
  `device.type == "cuda"`. On an NPU the local slot-to-slot copies and the
  checkpoint loads are asynchronous and never waited for, so the controller
  publishes a destination slot as routable while its weights are still in
  flight. This is a correctness bug, not a performance one, and it is
  invisible in any test whose tensors are on CPU. Fixed in `NPUExpertStore`.
* `ExpertStore`'s CUDA-IPC peer-to-peer fast path keys on `is_cuda`, so it is
  skipped. The Ascend equivalent (`aclrtMemcpy` between two devices of one
  process) is in `NPUPeerTransport`.
* `connex.pd.dataplane.is_device_ptr` asks `libcuda` whether a pointer is
  device memory, and answers False for every NPU pointer. The PD path then
  treats device memory as host memory, including in the zero-copy threshold
  logic that its own comments say segfaults when it is wrong.

### 3. The architectural gap: mobility assumes a re-pointable connection

This is the one that matters for the paper, and it is not a missing feature
but a mismatch of models.

ConneX moves an endpoint by changing where its logical id resolves to: the
peer reconnects, in-flight steps are re-sent, nothing else in the deployment
is aware. That works because its data plane is connection-oriented
point-to-point RDMA, so a connection can be torn down and rebuilt against a
new address while the rest of the system keeps running.

AFD's attention/FFN exchange is a **collective** over the whole A+F pool,
executed every layer -- 48 times per token on Qwen3-30B-A3B, 144 collectives
per token counting the FFN pool's own gather and reduce-scatter. HCCL
communicators are built from a `rootInfo` rendezvous and their membership is
fixed at creation. The upstream elastic RFC states the consequence plainly:
*a kept FFN actor cannot re-establish its HCCL communicators across a
world-size change*, so every NPU resize replaces the entire actor pool with
fresh processes and reloads weights. We measured what that costs on
Qwen3-30B-A3B at 2A2F: attention 2->4 62.6 s, 4->2 19.6 s, FFN 2->1 138.9 s,
1->2 108.9 s, and under load one FFN resize cycle refuses 46% of requests.

So the thing ConneX is for -- changing membership without stopping -- is
precisely the thing its primitives cannot deliver here, because the
obstruction is not in the control plane it replaces but in the collective it
does not touch. Notably, CANN itself has started on the other end of this:
`npu_moe_distribute_dispatch_v2`/`combine_v2` take an `elastic_info` tensor,
i.e. elastic EP plumbed into the MC2 operators themselves. ConneX cannot
reach that, and nothing in a transport-level mobility layer can.

### 4. Granularity

ConneX's primitives move work between endpoints at *request* granularity: a
PD handover, a pipeline-stage failover, an agent session migration. Each is
"keep this request correct while its endpoint changes". AFD's problem is
"keep a collective correct while its membership changes mid-step". The EP
support (`connex.ep`) is the closest thing in the repository and it is still
placement *within* a fixed EP group -- it changes which rank serves an
expert, never how many ranks the all-to-all spans.

## What the port is worth to the paper

Two usable results, one positive and one negative.

**Positive: expert movement is the cheap half, and ConneX shows how to do
it.** The 138.9 s FFN shrink is dominated by reloading expert weights from
the checkpoint into fresh processes. ConneX's mover moves them between live
ranks instead. `move_bench.py` measures that movement on this hardware with
ConneX's own controller driving it; 64 experts of Qwen3-30B-A3B is 27 GiB
(432 MiB per expert over 48 layers), so the comparison is against 138.9 s
directly. If the fabric delivers tens of GiB/s, the weight-reload half of
the window is a second or two of movement, and what remains of the window is
communicator reconstruction.

**Negative, and it is the paper's thesis restated from the outside:** a
transport-level mobility layer built for P/D disaggregation cannot make an
AFD resize seamless, because the cost is not where that layer operates.
Porting it is the demonstration, not the fix.

## Status

Written against ConneX `d334cf7` (Dec 2026) and read against vllm-ascend's
`RoutedExperts`. Hardware results go in `results/` as they are measured.
