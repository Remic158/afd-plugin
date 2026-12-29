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
"""
from __future__ import annotations

import torch

from connex.ep.mover import ExpertStore


def _npu() -> object:
    import torch_npu  # noqa: F401  (import registers torch.npu)

    return torch.npu


class NPUExpertStore(ExpertStore):
    """``ExpertStore`` whose moves are complete when ``apply_moves`` returns."""

    def __init__(self, rank: int, layers: list, transport=None):
        # ipc=False: CUDA IPC handles cannot describe NPU memory. Peer
        # device-to-device movement is the transport's job here.
        super().__init__(rank, layers, transport, ipc=False)

    def apply_moves(self, moves, peers, slots_per_rank, loader=None, timeout_ms=None):
        out = super().apply_moves(moves, peers, slots_per_rank, loader=loader,
                                  timeout_ms=timeout_ms)
        if self.layers:
            device = self.layers[0][0].device
            if device.type == "npu":  # upstream syncs only for CUDA
                # Upstream syncs only for CUDA, so the local copies and
                # checkpoint loads above may still be in flight here.
                _npu().current_stream(device).synchronize()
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


__all__ = ["NPUExpertStore", "expert_bytes", "store_from_moe_layers"]
