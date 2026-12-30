# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD connector that moves activations with CANN's MoE dispatch/combine ops.

Why this exists
---------------
The plugin's own ``a2e``/``e2a`` AscendC operators build cleanly for Ascend A2
(910B1-B4) but fault at runtime there, and CANN's vendor ``AttentionToFFN``
operators ship as kernel source with no compiled binary for any SoC. What CANN
*does* ship, with a prebuilt A2 kernel, is the MoE dispatch/combine pair
(``moe_distribute_dispatch_v2_a2``, ``moe_distribute_combine_v2_a2``). This
connector carries the Attention/FFN activation exchange over those instead,
which makes AFD run on A2 hardware.

How the mapping works
---------------------
``CAMP2pAFDConnector``'s ``a2e`` is not expert-routed: it moves a fixed share of
rows from each Attention rank to one FFN rank, and the MoE gate runs on the FFN
side. MoE dispatch routes per token by expert id, so the two line up once the
expert id is used as a destination-rank label:

* the AFD group holds ``ffn_size + attention_size`` ranks, FFN first (see
  ``build_camp2p_topology``: an Attention rank's ``world_rank`` is
  ``ffn_size + role_rank``),
* ``moe_expert_num`` is set to that world size, so the operator's uniform
  expert-to-rank map gives rank *i* expert *i* alone,
* every token an Attention rank sends carries the single expert id of its
  destination FFN rank, ``role_rank % ffn_size`` -- the same strided source
  convention ``_num_tokens_for_ffn_rank`` already assumes,
* FFN ranks therefore own experts ``0..ffn_size-1`` and Attention ranks own
  experts nobody ever selects, so they send and receive no rows.

Both roles call each collective -- Attention through ``send_attn_output`` and
``recv_ffn_output``, FFN through ``recv_attn_output`` and ``send_ffn_output`` --
and each rank passes its own dispatch results back into its own combine. A rank
that has nothing to contribute joins with a single placeholder row addressed to
an expert on the opposite pool, which that pool discards. ``x_active_mask``
would express this directly but cannot be used -- see ``recv_attn_output``.

Scope
-----
Quantization mode 0, gate on the FFN side, no dual-batch overlap. Everything
else -- topology, HCCL group creation, the control plane and DP metadata -- is
inherited unchanged from :class:`CAMP2pAFDConnector`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final, cast

import torch
from vllm.logger import init_logger

from afd_plugin.config import AFDConfig
from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload,
    AFDTransferContext,
    AFDTransferMetadata,
    AFDTransferState,
)
from afd_plugin.connectors.npu.camp2p.connector import (
    CAMP2pAFDConnector,
    CAMP2PExtraInfo,
    _get_group_ep,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Per-phase timing, off unless VLLM_AFD_MC2_TIMING is set. It is off by default
# because reading the clock around a collective means synchronizing the device
# first, which serializes what the runtime would otherwise overlap: the numbers
# are a diagnostic, not a measurement to quote as the deployment's cost.
#
# What it buys: on an Attention rank, dispatch is the A->F transfer and combine
# blocks until the FFN side answers, so combine covers the FFN's own work. On
# an FFN rank the two are reversed. Running both roles gives the split of a
# step between the roles, which a flat total cannot show.
# The names begin with VLLM_ deliberately. Ray copies only a fixed set of env
# var prefixes into the FFN actors -- FLASH_ATTENTION_, HF_, HUGGING_FACE_,
# LMCACHE_, NCCL_, UCX_, VLLM_ -- so a plain AFD_MC2_TIMING would reach the
# attention server and silently never reach the FFN side, which is the half the
# split is about.
_TIMING_ENABLED: Final = bool(os.environ.get("VLLM_AFD_MC2_TIMING"))
_TIMING_EVERY: Final = int(os.environ.get("VLLM_AFD_MC2_TIMING_EVERY", "480"))
_timings: dict[str, list[float]] = {}
_timing_calls = 0


def _record_phase(phase: str, seconds: float) -> None:
    """Accumulate one phase sample and report every _TIMING_EVERY calls."""
    global _timing_calls
    _timings.setdefault(phase, []).append(seconds)
    _timing_calls += 1
    if _timing_calls % _TIMING_EVERY:
        return
    parts = []
    for name in sorted(_timings):
        samples = sorted(_timings[name])
        if not samples:
            continue
        total = sum(samples)
        mid = samples[len(samples) // 2]
        parts.append(
            f"{name} n={len(samples)} p50={mid * 1e3:.2f}ms total={total:.3f}s"
        )
    # WARNING, not INFO: vLLM attaches a handler only to its own logger
    # hierarchy, so an INFO from an afd_plugin module is dropped silently.
    logger.warning("AFD MC2 phase timing: %s", " | ".join(parts))
    _timings.clear()


# One placeholder row is enough for a rank that contributes nothing: the
# operator rejects an empty leading dimension, and a masked row never leaves
# the card.
IDLE_ROWS: Final = 1
# The exchange is a plain transfer, so every row carries exactly one
# destination label and unit weight.
LABELS_PER_ROW: Final = 1
TRANSFER_WEIGHT: Final = 1.0
# AFD owns the whole expert space here, so the operator's shared-expert
# mechanism is unused; it would reserve capacity on every rank instead.
SHARED_EXPERT_NUM: Final = 0
SHARED_EXPERT_RANK_NUM: Final = 0
# Report per-expert token counts rather than a cumulative prefix sum.
EXPERT_TOKEN_NUMS_TYPE: Final = 1


@dataclass(slots=True)
class MC2TransferState(AFDTransferState):
    """Handles that one combine needs from its matching dispatch.

    Attributes:
        batch_size: Rows this rank handed to dispatch, placeholder included.
        h: Hidden size of the exchanged rows.
        active_rows: Rows this rank actually received from its peers, or -1
            while unresolved. Reading it costs a device synchronization, so it
            is resolved on demand by ``resolve_active_rows`` rather than at
            dispatch time -- see that method for why graph capture needs this.
        expert_token_nums: Dispatch's per-expert receive counts, which
            ``active_rows`` is the sum of.
        expert_ids: Destination labels passed to dispatch; combine must be
            given the same tensor.
        expert_scales: Per-row combine weights, unit weight for a pure
            transfer.
        assist_info: ``assist_info_for_combine`` returned by dispatch.
        ep_recv_counts: Dispatch's receive counts, passed to combine as
            ``ep_send_counts``.
        expand_scales: Dispatch's scale channel, fed back into combine.
        expand_x: Dispatch's row buffer. The FFN side reads its received rows
            from it and writes the FFN result back over them.
    """

    batch_size: int = 0
    h: int = 0
    active_rows: int = -1
    expert_token_nums: torch.Tensor | None = None
    expert_ids: torch.Tensor | None = None
    expert_scales: torch.Tensor | None = None
    assist_info: torch.Tensor | None = None
    ep_recv_counts: torch.Tensor | None = None
    expand_scales: torch.Tensor | None = None
    expand_x: torch.Tensor | None = None

    def resolve_active_rows(self) -> int:
        """Materialize the received row count, caching it on the state.

        Summing ``expert_token_nums`` and reading it back is a device
        synchronization and a data-dependent value, so it must happen outside
        a captured graph. Only the FFN side needs the number -- to slice its
        received rows out of the dispatch buffer -- and the FFN side runs the
        connector loop rather than a captured forward, so here is the right
        place for it. An Attention rank never calls this and so never pays it.
        """
        if self.active_rows < 0:
            if self.expert_token_nums is None:
                raise RuntimeError(
                    "MC2 transfer state has no receive counts to resolve; "
                    "resolve_active_rows ran before its dispatch"
                )
            self.active_rows = int(self.expert_token_nums.sum().item())
        return self.active_rows


class MC2AFDConnector(CAMP2pAFDConnector):
    """Carry the AFD activation exchange over CANN's MoE dispatch/combine."""

    @classmethod
    def parse_extra_config(
        cls,
        raw: Mapping[str, Any] | None,
    ) -> CAMP2PExtraInfo:
        # The MC2 path reads the same knobs. ``core_num`` and the gate switch
        # are unused here; ``quant_mode`` is still validated to be 0.
        return CAMP2PExtraInfo.from_mapping(raw)

    def __init__(
        self,
        rank: int,
        local_rank: int,
        vllm_config: VllmConfig,
        afd_config: AFDConfig,
        role_rank: int,
    ) -> None:
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        self.afd_world_size = self.attn_size + self.ffn_size
        self.mc2_global_bs = 0
        # Static row shapes on the FFN side, for ACL graph capture.
        #
        # ``recv_attn_output`` normally hands the model exactly the rows this
        # rank was routed, which is a *data-dependent shape*: a captured graph
        # cannot have one by construction, and resolving it calls ``.item()``
        # on a dispatch output, which fails capture with EE1016 (synchronizing
        # a stream during capture is not supported). With this on, the FFN
        # receives the whole dispatch buffer every step and computes the
        # inactive rows too, so the shape is fixed at ``mc2_global_bs``.
        #
        # The cost is real and is the point of measuring rather than assuming:
        # at 4:1 with a 256-token budget the buffer is 1280 rows against ~512
        # routed, so the FFN pays ~2.5x its expert compute to become
        # capturable. Off by default; the eager path is unchanged.
        self.static_rows = os.environ.get("VLLM_AFD_MC2_STATIC_ROWS") == "1"
        self._stage_states: dict[int, MC2TransferState] = {}
        self._npu_ops: ModuleType | None = None

    # ==============================
    # Lifecycle
    # ==============================

    def init_afd_connector(self) -> None:
        """Create the AFD groups, then make their HCCL communicators real.

        ``torch_npu`` builds a group's HCCL communicator lazily and the MC2
        operators resolve it by name, so a group that has carried no traffic
        yet fails with ``HcclGetCommHandle failed, ret:1``. One all-reduce per
        group is enough to bring the communicator into existence.
        """
        if self._initialized:
            return
        logger.warning(
            "MC2 connector init: role=%s world_rank=%d role_rank=%d "
            "attn_size=%d ffn_size=%d -- creating AFD groups",
            self.afd_config.role,
            self.world_rank,
            self.role_rank,
            self.attn_size,
            self.ffn_size,
        )
        super().init_afd_connector()
        logger.warning(
            "MC2 connector init: AFD groups ready (%d), warming up their HCCL "
            "communicators",
            len(self.afd_pg_list),
        )

        import torch_npu

        self._npu_ops = torch_npu
        device = torch.device(f"npu:{self.local_rank}")
        for afd_pg in self.afd_pg_list:
            torch.distributed.all_reduce(
                torch.ones(1, device=device),
                group=afd_pg,
            )
        torch.npu.synchronize()

        # ``global_bs`` is the operator's capacity hint: the largest row count
        # a single rank may contribute, times the group size. The scheduler
        # budget is the only bound known before the first forward.
        #
        # Size it for the LARGEST topology this deployment may reach, not the
        # one it has now. Sizing it for the current pool makes an attention
        # grow under graph capture fail on the *surviving FFN rank*: at 2A1F
        # with a 256-token budget global_bs is 768, a grow to 4A1F asks for
        # 1280, and HCCL cannot enlarge an MC2 communication resource that is
        # already allocated on a card the FFN rank has nearly filled --
        # observed as ``Failed to invoke the HcclAllocComResourceByTiling
        # function of the hccl module, ret = 4`` inside
        # ``aclnnMoeDistributeDispatchV2``, two minutes into the grow and after
        # the rendezvous had already succeeded. Under static rows the FFN side
        # holds the whole dispatch buffer, so its size tracks the pool.
        #
        # ``--elastic-ep-max-dp-size`` is exactly the declaration needed: the
        # resize path already refuses to scale attention past it, so a buffer
        # sized for it is never too small. The FFN side has no equivalent
        # declaration upstream, so ``VLLM_AFD_MAX_FFN_SIZE`` supplies one;
        # without it an FFN grow still has to enlarge the buffer.
        #
        # The cost is paid up front and is real: a deployment running below its
        # declared maximum carries the maximum's buffer, and under static rows
        # it pays that padding in FFN compute every step.
        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        capacity_world = self.planned_capacity_world()
        self.mc2_global_bs = max(1, int(max_tokens)) * capacity_world
        logger.warning(
            "MC2 connector ready: afd_world_size=%d capacity_world=%d "
            "global_bs=%d static_rows=%s",
            self.afd_world_size,
            capacity_world,
            self.mc2_global_bs,
            self.static_rows,
        )
        if capacity_world > self.afd_world_size:
            logger.warning(
                "MC2 connector: buffer sized for a %d-rank pool while serving "
                "%d, so a grow to the declared maximum needs no reallocation; "
                "the padding is paid now instead",
                capacity_world,
                self.afd_world_size,
            )

    def planned_capacity_world(self) -> int:
        """Rank count the MC2 buffers must be sized for, not the current one.

        The declared maximum, because a buffer sized for today's pool cannot be
        enlarged on the surviving FFN rank when the pool grows. Attention's
        maximum is ``--elastic-ep-max-dp-size``, which the resize path already
        enforces as a ceiling; FFN has no upstream equivalent, so
        ``VLLM_AFD_MAX_FFN_SIZE`` declares one. Never smaller than the pool in
        front of it, so a missing or nonsensical declaration cannot shrink the
        buffer below what this topology already needs.
        """
        declared_attn = getattr(
            self.vllm_config.parallel_config, "elastic_ep_max_dp_size", None
        )
        try:
            planned_attn = max(self.attn_size, int(declared_attn or 0))
        except (TypeError, ValueError):
            planned_attn = self.attn_size
        try:
            planned_ffn = max(
                self.ffn_size, int(os.environ.get("VLLM_AFD_MAX_FFN_SIZE") or 0)
            )
        except (TypeError, ValueError):
            planned_ffn = self.ffn_size
        return planned_attn + planned_ffn

    def close(self) -> None:
        self._stage_states.clear()
        self._npu_ops = None
        super().close()

    # ==============================
    # Collective helpers
    # ==============================

    def _group_name(self, ubatch_idx: int) -> str:
        return _get_group_ep(
            ubatch_idx,
            self.hccl_comm_name,
            self.hccl_comm_name2,
            self.hccl_comm_name3,
        )

    def _dispatch(
        self,
        rows_in: torch.Tensor,
        *,
        dest_expert: int,
        ubatch_idx: int,
    ) -> MC2TransferState:
        """Run one dispatch and keep what the matching combine will need."""
        if not _TIMING_ENABLED:
            return self._dispatch_inner(
                rows_in, dest_expert=dest_expert, ubatch_idx=ubatch_idx
            )
        torch.npu.synchronize()
        start = time.perf_counter()
        state = self._dispatch_inner(
            rows_in, dest_expert=dest_expert, ubatch_idx=ubatch_idx
        )
        torch.npu.synchronize()
        _record_phase(f"{self.afd_config.role}.dispatch", time.perf_counter() - start)
        return state

    def _dispatch_inner(
        self,
        rows_in: torch.Tensor,
        *,
        dest_expert: int,
        ubatch_idx: int,
    ) -> MC2TransferState:
        if self._npu_ops is None:
            raise RuntimeError("MC2 connector is not initialized")
        rows = int(rows_in.shape[0])
        device = rows_in.device
        expert_ids = torch.full(
            (rows, LABELS_PER_ROW),
            dest_expert,
            dtype=torch.int32,
            device=device,
        )
        expert_scales = torch.full(
            (rows, LABELS_PER_ROW),
            TRANSFER_WEIGHT,
            dtype=torch.float32,
            device=device,
        )
        outputs = self._npu_ops.npu_moe_distribute_dispatch_v2(
            x=rows_in,
            expert_ids=expert_ids,
            group_ep=self._group_name(ubatch_idx),
            ep_world_size=self.afd_world_size,
            ep_rank_id=self.world_rank,
            moe_expert_num=self.afd_world_size,
            expert_scales=expert_scales,
            shared_expert_num=SHARED_EXPERT_NUM,
            shared_expert_rank_num=SHARED_EXPERT_RANK_NUM,
            global_bs=self.mc2_global_bs,
            expert_token_nums_type=EXPERT_TOKEN_NUMS_TYPE,
        )
        expand_x, _dynamic_scales, assist, expert_token_nums, ep_recv = outputs[:5]
        # Neither the log nor the row count may be materialized here. Both call
        # Tensor.item() on a dispatch output, and this function is inside the
        # Attention rank's captured forward: TorchDynamo refuses a
        # logging.Logger call outright ("logging.Logger method not supported
        # for non-export cases") and turns .item() into a data-dependent value
        # that capture cannot bound. The count is only ever read on the FFN
        # side, outside any captured graph, so it is left to
        # resolve_active_rows().
        if not torch.compiler.is_compiling() and ubatch_idx not in self._stage_states:
            logger.info(
                "MC2 first dispatch on stage %d: sent %d rows to expert %d",
                ubatch_idx,
                rows,
                dest_expert,
            )
        state = MC2TransferState(
            batch_size=rows,
            h=int(rows_in.shape[-1]),
            expert_token_nums=expert_token_nums,
            expert_ids=expert_ids,
            expert_scales=expert_scales,
            assist_info=assist,
            ep_recv_counts=ep_recv,
            expand_scales=outputs[6],
            expand_x=expand_x,
        )
        self._stage_states[ubatch_idx] = state
        return state

    def _combine(
        self,
        payload: torch.Tensor,
        state: MC2TransferState,
        *,
        ubatch_idx: int,
    ) -> torch.Tensor:
        """Run the combine that mirrors this rank's dispatch."""
        if not _TIMING_ENABLED:
            return self._combine_inner(payload, state, ubatch_idx=ubatch_idx)
        torch.npu.synchronize()
        start = time.perf_counter()
        result = self._combine_inner(payload, state, ubatch_idx=ubatch_idx)
        torch.npu.synchronize()
        _record_phase(f"{self.afd_config.role}.combine", time.perf_counter() - start)
        return result

    def _combine_inner(
        self,
        payload: torch.Tensor,
        state: MC2TransferState,
        *,
        ubatch_idx: int,
    ) -> torch.Tensor:
        if self._npu_ops is None:
            raise RuntimeError("MC2 connector is not initialized")
        if state.assist_info is None or state.ep_recv_counts is None:
            raise RuntimeError(
                "MC2 connector cannot combine before the matching dispatch ran",
            )
        if not torch.compiler.is_compiling():
            logger.debug(
                "MC2 combine on stage %d: %d rows", ubatch_idx, payload.shape[0]
            )
        result = self._npu_ops.npu_moe_distribute_combine_v2(
            expand_x=payload,
            expert_ids=state.expert_ids,
            assist_info_for_combine=state.assist_info,
            ep_send_counts=state.ep_recv_counts,
            expert_scales=state.expert_scales,
            group_ep=self._group_name(ubatch_idx),
            ep_world_size=self.afd_world_size,
            ep_rank_id=self.world_rank,
            moe_expert_num=self.afd_world_size,
            expand_scales=state.expand_scales,
            shared_expert_num=SHARED_EXPERT_NUM,
            shared_expert_rank_num=SHARED_EXPERT_RANK_NUM,
            global_bs=self.mc2_global_bs,
        )
        if isinstance(result, (tuple, list)):
            return result[0]
        return result

    def _stage_state(self, ubatch_idx: int) -> MC2TransferState:
        state = self._stage_states.get(ubatch_idx)
        if state is None or state.expand_x is None:
            raise RuntimeError(
                f"MC2 connector has no dispatch result for stage {ubatch_idx}",
            )
        return state

    # ==============================
    # Attention-side data path
    # ==============================

    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        if not self._initialized:
            raise RuntimeError("MC2 connector is not initialized")
        ubatch_idx = int(kwargs.get("ubatch_idx", context.metadata.stage_idx))
        context.states = self._dispatch(
            hidden_states,
            # The destination FFN rank's world rank is its role rank, which is
            # also the id of the only expert it owns.
            dest_expert=self.role_rank % self.ffn_size,
            ubatch_idx=ubatch_idx,
        )

    def recv_ffn_output(
        self,
        ref_tensor: torch.Tensor,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not self._initialized:
            raise RuntimeError("MC2 connector is not initialized")
        state = self._stage_state(ubatch_idx)
        # An Attention rank holds no selected experts, so its own dispatch
        # produced no rows. It enters combine with that empty payload and comes
        # out holding its own tokens again, now carrying the FFN result.
        result = self._combine(
            cast(torch.Tensor, state.expand_x),
            state,
            ubatch_idx=ubatch_idx,
        )
        rows = min(int(ref_tensor.shape[0]), int(result.shape[0]))
        ref_tensor[:rows].copy_(result[:rows])
        return ref_tensor

    # ==============================
    # FFN-side data path
    # ==============================

    def recv_attn_output(
        self,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> AFDA2FTransferPayload:
        if not self._initialized:
            raise RuntimeError("MC2 connector is not initialized")
        layer_idx = int(kwargs.get("layer_idx", 0))
        hidden_size = self.vllm_config.model_config.get_hidden_size()
        # An FFN rank contributes nothing of its own, so it joins the dispatch
        # with one placeholder row addressed to an expert that an Attention rank
        # owns. Attention ranks never read what dispatch delivers to them, so
        # the row is discarded there.
        #
        # ``x_active_mask`` would be the natural way to keep the row off the
        # wire, and it works for exactly one exchange: measured on 4x 910B2,
        # every rank completes its first dispatch and combine and then hangs
        # inside the second dispatch, with or without a stream sync. The same
        # loop runs for as long as it is asked to once the mask is gone, so a
        # masked rank apparently leaves the communicator unusable.
        state = self._dispatch(
            torch.zeros(
                (IDLE_ROWS, hidden_size),
                dtype=self.vllm_config.model_config.dtype,
                device=torch.device(f"npu:{self.local_rank}"),
            ),
            dest_expert=self.ffn_size + (self.role_rank % self.attn_size),
            ubatch_idx=ubatch_idx,
        )
        received = cast(torch.Tensor, state.expand_x)
        if self.static_rows:
            # No ``resolve_active_rows()`` here: that call is the ``.item()``
            # capture cannot survive, and skipping it is the whole purpose of
            # this mode. Hand over the full buffer at its compile-time shape.
            # ``send_ffn_output`` already writes the result back over the same
            # buffer and ``_combine`` already reads it whole, so the inactive
            # rows return to nobody -- the operator only sends a row back to
            # the rank that dispatched it, and no rank dispatched these.
            rows = int(received.shape[0])
            return AFDA2FTransferPayload(
                hidden_states=received,
                context=AFDTransferContext(
                    metadata=AFDTransferMetadata.create_ffn_metadata(
                        layer_idx=layer_idx,
                        stage_idx=ubatch_idx,
                        seq_lens=[rows],
                    ),
                    states=state,
                ),
            )
        active_rows = state.resolve_active_rows()
        metadata = AFDTransferMetadata.create_ffn_metadata(
            layer_idx=layer_idx,
            stage_idx=ubatch_idx,
            # ``seq_lens`` must stay positive even on a step where this FFN
            # rank was routed nothing; the payload is sliced by active rows.
            seq_lens=[max(1, active_rows)],
        )
        return AFDA2FTransferPayload(
            hidden_states=received[:active_rows],
            context=AFDTransferContext(metadata=metadata, states=state),
        )

    def send_ffn_output(
        self,
        ffn_output: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        if not self._initialized:
            raise RuntimeError("MC2 connector is not initialized")
        state = cast(MC2TransferState, context.states)
        if state.expand_x is None:
            raise RuntimeError("MC2 FFN side is missing its dispatch result")
        ubatch_idx = int(kwargs.get("ubatch_idx", context.metadata.stage_idx))
        # Combine reads the full dispatch-shaped buffer, so the FFN result is
        # written back over the rows that were received.
        payload = state.expand_x
        rows = min(int(ffn_output.shape[0]), int(payload.shape[0]))
        payload[:rows].copy_(ffn_output[:rows])
        self._combine(payload, state, ubatch_idx=ubatch_idx)
