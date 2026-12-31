# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""ConneX's expert store on Ascend, and the AFD bridge to it.

``connex.ep.mover.ExpertStore`` is device-agnostic except in three places,
all of which are CUDA calls that silently *do nothing* on an NPU instead of
failing:

1. ``apply_moves`` drains the device stream only when
   ``device.type == "cuda"``. A local slot-to-slot copy on an NPU is
   asynchronous, so the controller would publish the destination slot as
   routable while the copy is still in flight.
2. ``_read_from`` has a CUDA-IPC peer-to-peer fast path. It is skipped on
   Ascend because ``ExpertStore.__init__`` keys ``ipc`` on ``is_cuda``; the
   equivalent (``aclrtMemcpy`` between two devices of one process) lives in
   ``npu_transport.NPUPeerTransport``.
3. ``connex.pd.dataplane.is_device_ptr`` asks ``libcuda`` whether a pointer
   is device memory and answers False for every NPU pointer, which makes the
   PD path treat device memory as host memory.

:class:`NPUExpertStore` fixes (1) and leaves (2) to the transport.
:func:`store_from_moe_layers` builds one from a live AFD FFN worker.

Two further limits are not CUDA assumptions but shape assumptions, and an AFD
FFN shrink violates both. They are fixed here because the alternative is an
interface that cannot express the handover at all:

4. ``apply_moves`` takes one scalar ``slots_per_rank`` and uses it for the
   destination (``m.dst % slots_per_rank``) *and* the source
   (``m.src % slots_per_rank``). During a 2->1 shrink the survivor holds 128
   slots and the rank it reads from still holds 64, so no single scalar
   describes both. :class:`SlotLayout` carries a count per rank instead.
5. ``layers`` and the transport registrations are bound once in
   ``__init__``, and ``describe()`` publishes raw ``data_ptr()`` values. A
   shrink must *reallocate* each layer's expert tensor to the larger slot
   count, so the storage the store was built on stops existing part way
   through. :meth:`NPUExpertStore.rebind_layer` re-registers one layer's new
   storage mid-handover, and :func:`reshard_fetch` drives the per-layer
   order that keeps peak memory at the final footprint.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import torch

from connex.ep.mover import ExpertStore, _bytes_view


class SlotLayout:
    """Global slot ids when ranks hold different numbers of slots.

    ConneX's slot ids are ``rank * slots_per_rank + local``, which assumes
    every rank holds the same number. Mid-resize they do not. Ranks are laid
    out in rank order, each occupying ``count(rank)`` consecutive global ids.
    """

    def __init__(self, counts: Mapping[int, int] | Sequence[int]):
        items = (sorted(counts.items()) if isinstance(counts, Mapping)
                 else list(enumerate(counts)))
        self._count = {}
        self._base = {}
        at = 0
        for rank, n in items:
            if n < 0:
                raise ValueError(f"rank {rank} cannot hold {n} slots")
            self._count[rank] = n
            self._base[rank] = at
            at += n
        self.total = at

    def count(self, rank: int) -> int:
        return self._count[rank]

    def base(self, rank: int) -> int:
        return self._base[rank]

    def owner(self, gslot: int) -> int:
        for rank, base in self._base.items():
            if base <= gslot < base + self._count[rank]:
                return rank
        raise ValueError(f"slot {gslot} is outside the layout (total {self.total})")

    def local(self, gslot: int) -> int:
        return gslot - self._base[self.owner(gslot)]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SlotLayout({self._count!r})"


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    """What ``ExpertStore`` registers with a transport, spelled once."""
    return t.view(-1).view(torch.uint8) if t.dtype != torch.uint8 else t


def _npu() -> object:
    import torch_npu  # noqa: F401  (import registers torch.npu)

    return torch.npu


class NPUExpertStore(ExpertStore):
    """``ExpertStore`` whose moves are complete when ``apply_moves`` returns."""

    def __init__(self, rank: int, layers: list, transport=None):
        # ipc=False: CUDA IPC handles cannot describe NPU memory. Peer
        # device-to-device movement is the transport's job here.
        super().__init__(rank, layers, transport, ipc=False)

    def rebind_layer(self, layer: int, params: Sequence[torch.Tensor]) -> None:
        """Point the store at new storage for one layer, mid-handover.

        A shrink reallocates each layer's expert tensor to the larger slot
        count, so the tensors bound in ``__init__`` stop existing one layer at
        a time. This unregisters the old storage with the transport, rebinds
        the layer, and registers the new -- leaving every other layer, and
        every in-flight read against them, untouched.

        The caller is responsible for the contents: slots this rank already
        owned must be copied into the new tensor before any read lands in it,
        because this does not move bytes.
        """
        params = list(params)
        if len(params) != len(self.layers[layer]):
            raise ValueError(
                f"layer {layer} has {len(self.layers[layer])} parameter tensors, "
                f"got {len(params)}")
        if self.t is not None:
            for old in self.layers[layer]:
                try:
                    self.t.unregister(_as_bytes(old))
                except Exception:  # noqa: BLE001 - transport may not know it
                    pass
        self.layers[layer] = params
        self._flat[layer] = [_bytes_view(p) for p in params]
        if self.t is not None:
            for new in params:
                self.t.register(_as_bytes(new))

    def apply_moves(self, moves, peers, slots_per_rank, loader=None, timeout_ms=None):
        if isinstance(slots_per_rank, SlotLayout):
            out = self._apply_moves_layout(moves, peers, slots_per_rank,
                                           loader=loader, timeout_ms=timeout_ms)
        else:
            out = super().apply_moves(moves, peers, slots_per_rank, loader=loader,
                                      timeout_ms=timeout_ms)
        if self.layers:
            device = self.layers[0][0].device
            if device.type == "npu":  # upstream syncs only for CUDA
                # Upstream syncs only for CUDA, so the local copies and
                # checkpoint loads above may still be in flight here.
                _npu().current_stream(device).synchronize()
        return out


    def _apply_moves_layout(self, moves, peers, layout: SlotLayout,
                            loader=None, timeout_ms=None):
        """``apply_moves`` where each rank may hold a different slot count.

        Same contract as upstream, with ``m.dst`` and ``m.src`` resolved
        through ``layout`` instead of one scalar. The grouping of remote
        reads per (source rank, layer, parameter) is kept, since that is what
        makes one read carry every expert of a tensor.
        """
        from collections import defaultdict

        mine = [m for m in moves if layout.owner(m.dst) == self.rank]
        out = []
        remote = defaultdict(list)
        for m in mine:
            di = layout.local(m.dst)
            if m.src is None:
                if loader is None:
                    out.append((m, False, "no live source and no loader"))
                    continue
                for i, w in enumerate(loader(m.layer, m.expert)):
                    dst = self.layers[m.layer][i]
                    dst[di].copy_(w.to(dst.device, dst.dtype))
                self.stats["checkpoint_loads"] += 1
                out.append((m, True, None))
                continue
            sr = layout.owner(m.src)
            if sr == self.rank:
                si = layout.local(m.src)
                for p in self.layers[m.layer]:
                    p[di].copy_(p[si])
                self.stats["local_copies"] += 1
                out.append((m, True, None))
                continue
            remote[sr].append(m)
        for sr, ms in remote.items():
            peer = peers.get(sr) if sr in peers else peers.get(str(sr))
            err = None
            if peer is None:
                err = f"no address for rank {sr}"
            else:
                try:
                    self._read_from_layout(peer, ms, layout, timeout_ms)
                except Exception as ex:  # noqa: BLE001 - TransferError et al
                    err = repr(ex)
            out.extend((m, err is None, err) for m in ms)
        self.stats["moves"] += len(mine)
        return out

    def _read_from_layout(self, peer, moves, layout: SlotLayout, timeout_ms):
        """``_read_from`` with the source's own slot count.

        No IPC branch: CUDA IPC cannot describe NPU memory, and
        ``NPUPeerTransport`` already moves device to device within a process.
        """
        from collections import defaultdict

        by_tensor = defaultdict(list)  # (layer, param) -> [(src addr, dst off, bytes)]
        for m in moves:
            si, di = layout.local(m.src), layout.local(m.dst)
            for i, (base, rb) in enumerate(peer["layers"][m.layer]):
                if rb != self.row_bytes(m.layer, i):
                    raise ValueError(
                        f"layer {m.layer} param {i}: peer rows are {rb} bytes, "
                        f"ours are {self.row_bytes(m.layer, i)} -- the peer is "
                        "not holding the same expert shape")
                by_tensor[(m.layer, i)].append((base + si * rb, di * rb, rb))
        read_many = getattr(self.t, "read_many", None)
        if read_many is not None:
            read_many(peer["url"],
                      [(self._flat[l][i], ops) for (l, i), ops in by_tensor.items()],
                      timeout_ms=timeout_ms)
        else:
            for (l, i), ops in by_tensor.items():
                self.t.read_batch(peer["url"], ops, self._flat[l][i],
                                  timeout_ms=timeout_ms)
        self.stats["remote_bytes"] += sum(o[2] for ops in by_tensor.values() for o in ops)


def reshard_fetch(store: "NPUExpertStore", moves, peers, layout: SlotLayout,
                  prepare_layer: Callable[[int], Sequence[torch.Tensor]],
                  loader=None, timeout_ms=None, empty_cache: bool = True):
    """Grow each layer's slot table and fill the new half from a peer.

    This is the FFN shrink handover: the surviving rank goes from holding its
    own experts to holding the leaving rank's as well. It is driven one layer
    at a time, because the two tensors cannot both exist for all 48 layers --
    27 GiB plus 54 GiB does not fit a 64 GB card, and the card at one FFN rank
    was measured 98% full.

    Per layer, in this order: ``prepare_layer(layer)`` allocates the
    full-size tensors and copies this rank's existing slots into them (and
    drops its reference to the old ones); the store is rebound so reads land
    in the new storage; that layer's moves run; the freed blocks are returned
    to the driver. The last step matters -- a measurement of this walk peaked
    about 6 GiB above its final footprint when the freed half-size blocks
    stayed in the caching allocator, which does not fit, against 0.19 GiB
    when they were returned.

    ``prepare_layer`` owns allocation deliberately: the real caller has to
    rebind the model's own parameters to the new storage, which only it can
    do. Returns the concatenated per-move outcomes.
    """
    out = []
    by_layer = {}
    for m in moves:
        by_layer.setdefault(m.layer, []).append(m)
    for layer in range(len(store.layers)):
        store.rebind_layer(layer, prepare_layer(layer))
        if by_layer.get(layer):
            out.extend(store.apply_moves(by_layer[layer], peers, layout,
                                         loader=loader, timeout_ms=timeout_ms))
        if empty_cache and store.layers[layer][0].device.type == "npu":
            _npu().empty_cache()
    return out


def store_from_moe_layers(rank: int, moe_layers, transport=None) -> NPUExpertStore:
    """Build a store over a model's MoE layers.

    ``moe_layers`` is vLLM's ``MixtureOfExperts.moe_layers`` -- for AFD on
    Ascend, ``AFDQwen3MoeForCausalLM.moe_layers``, each a vllm-ascend
    ``RoutedExperts`` whose ``get_expert_weights()`` yields per-layer tensors
    indexed by local expert slot (the same views vLLM's own EPLB moves).
    """
    layers = []
    for layer in moe_layers:
        tensors = []
        for weight in layer.get_expert_weights():
            if isinstance(weight, (list, tuple)):
                # vllm-ascend hands back a list of per-expert views for some
                # quant methods; ConneX needs one tensor indexed by slot.
                raise NotImplementedError(
                    "per-expert weight views are not a slot-indexed tensor; "
                    "ConneX's mover needs w[slot] addressing (seen with a "
                    "quantized expert layout)"
                )
            tensors.append(weight)
        layers.append(tensors)
    return NPUExpertStore(rank, layers, transport)


def expert_bytes(store: ExpertStore) -> int:
    """Bytes one expert occupies across every layer of ``store``."""
    return sum(store.row_bytes(layer, param)
               for layer, params in enumerate(store.layers)
               for param in range(len(params)))


__all__ = ["NPUExpertStore", "SlotLayout", "expert_bytes", "reshard_fetch",
           "store_from_moe_layers"]
