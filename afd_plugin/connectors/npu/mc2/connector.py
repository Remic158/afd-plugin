# SPDX-License-Identifier: Apache-2.0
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
CAMP2P's ``a2e`` is not expert-routed: it moves a fixed share of rows from each
Attention rank to one FFN rank, and the MoE gate runs on the FFN side. MoE
dispatch routes per token by expert id, so the two line up once the expert id is
used as a destination-rank label:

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
that has nothing to contribute joins with a one-row placeholder masked off
through ``x_active_mask``, which the operator honours: a masked rank transfers
nothing and still completes the collective.

Scope
-----
Quantization mode 0, gate on the FFN side, no dual-batch overlap. Everything
else -- topology, HCCL group creation, the control plane and DP metadata --
is inherited unchanged from :class:`CAMP2pAFDConnector`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch

from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload,
    AFDTransferContext,
    AFDTransferMetadata,
    AFDTransferState,
)
from afd_plugin.connectors.npu.camp2p.connector import (
    CAMP2PExtraInfo,
    CAMP2pAFDConnector,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

# One placeholder row is enough for a rank that sends nothing; the operator
# rejects an empty leading dimension, and the row never leaves the card.
_IDLE_ROWS = 1


@dataclass(slots=True)
class MC2TransferState(AFDTransferState):
    """Per-transfer handles that combine needs from the matching dispatch.

    Attributes:
        batch_size: Rows this rank handed to dispatch, placeholder included.
        h: Hidden size.
        active_rows: Rows this rank actually received from its peers.
        expert_ids: Destination labels passed to dispatch; combine must see the
            same tensor.
        expert_scales: Per-row combine weights, all ones for a pure transfer.
        assist_info: ``assist_info_for_combine`` returned by dispatch.
        ep_recv_counts: Dispatch's receive counts, passed to combine as
            ``ep_send_counts``.
        expand_scales: Dispatch's scale channel, fed back to combine.
    """

    batch_size: int = 0
    h: int = 0
    active_rows: int = 0
    expert_ids: torch.Tensor | None = None
    expert_scales: torch.Tensor | None = None
    assist_info: torch.Tensor | None = None
    ep_recv_counts: torch.Tensor | None = None
    expand_scales: torch.Tensor | None = None
    expand_x: torch.Tensor | None = None


@dataclass(slots=True)
class _StageState:
    """Dispatch results held between a stage's dispatch and its combine."""

    by_stage: dict[int, MC2TransferState] = field(default_factory=dict)


class MC2AFDConnector(CAMP2pAFDConnector):
    """Carry the AFD activation exchange over CANN's MoE dispatch/combine."""

    @classmethod
    def parse_extra_config(
        cls,
        raw: Mapping[str, Any] | None,
    ) -> CAMP2PExtraInfo:
        # The MC2 path reads the same knobs; core_num and the gate switch are
        # simply unused here, and quant_mode is still validated to be 0.
        return CAMP2PExtraInfo.from_mapping(raw)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._mc2_stages = _StageState()
        self._mc2_expert_num = self.attn_size + self.ffn_size
        self._mc2_global_bs = 0

    # ==============================
    # Lifecycle
    # ==============================

    def init_afd_connector(self) -> None:
        """Create the AFD groups, then make the HCCL communicator real.

        ``torch_npu`` builds a group's HCCL communicator lazily, and the MC2
        operators resolve it by name, so a group that has carried no traffic
        yet fails with ``HcclGetCommHandle failed, ret:1``. One all-reduce per
        group is enough to bring it into existence.
        """
        if self._initialized:
            return
        super().init_afd_connector()

        import torch_npu  # noqa: F401

        for afd_pg in self.afd_pg_list:
            warm = torch.ones(1, device=f"npu:{self.local_rank}")
            torch.distributed.all_reduce(warm, group=afd_pg)
        torch.npu.synchronize()

        # global_bs is the operator's capacity hint: the largest row count any
        # single rank may contribute, times the group size. Scheduler budget is
        # the only bound known before the first forward.
        max_tokens = int(
            self.vllm_config.scheduler_config.max_num_batched_tokens or 0,
        )
        self._mc2_global_bs = max(1, max_tokens) * self._mc2_expert_num

    # ==============================
    # Shared collective helpers
    # ==============================

    def _dispatch(
        self,
        hidden_states: torch.Tensor,
        *,
        active: bool,
        dest_expert: int,
        ubatch_idx: int,
    ) -> MC2TransferState:
        """Run one dispatch and keep what the matching combine will need."""
        import torch_npu

        rows = int(hidden_states.shape[0])
        device = hidden_states.device
        expert_ids = torch.full(
            (rows, 1),
            dest_expert,
            dtype=torch.int32,
            device=device,
        )
        expert_scales = torch.ones((rows, 1), dtype=torch.float32, device=device)
        mask = torch.full((rows,), active, dtype=torch.bool, device=device)

        outputs = torch_npu.npu_moe_distribute_dispatch_v2(
            x=hidden_states,
            expert_ids=expert_ids,
            group_ep=self._group_ep_for(ubatch_idx),
            ep_world_size=self._mc2_expert_num,
            ep_rank_id=self.world_rank,
            moe_expert_num=self._mc2_expert_num,
            expert_scales=expert_scales,
            x_active_mask=mask,
            shared_expert_num=0,
            shared_expert_rank_num=0,
            global_bs=self._mc2_global_bs,
            expert_token_nums_type=1,
        )
        expand_x, _dynamic_scales, assist, expert_token_nums, ep_recv = outputs[:5]
        expand_scales = outputs[6]

        state = MC2TransferState(
            batch_size=rows,
            h=int(hidden_states.shape[-1]),
            active_rows=int(expert_token_nums.sum().item()),
            expert_ids=expert_ids,
            expert_scales=expert_scales,
            assist_info=assist,
            ep_recv_counts=ep_recv,
            expand_scales=expand_scales,
            expand_x=expand_x,
        )
        self._mc2_stages.by_stage[ubatch_idx] = state
        return state

    def _combine(
        self,
        payload: torch.Tensor,
        state: MC2TransferState,
        *,
        ubatch_idx: int,
    ) -> torch.Tensor:
        """Run the combine that mirrors this rank's dispatch."""
        import torch_npu

        if state.assist_info is None or state.ep_recv_counts is None:
            raise RuntimeError(
                "MC2 connector cannot combine before the matching dispatch ran",
            )
        result = torch_npu.npu_moe_distribute_combine_v2(
            expand_x=payload,
            expert_ids=state.expert_ids,
            assist_info_for_combine=state.assist_info,
            ep_send_counts=state.ep_recv_counts,
            expert_scales=state.expert_scales,
            group_ep=self._group_ep_for(ubatch_idx),
            ep_world_size=self._mc2_expert_num,
            ep_rank_id=self.world_rank,
            moe_expert_num=self._mc2_expert_num,
            expand_scales=state.expand_scales,
            shared_expert_num=0,
            shared_expert_rank_num=0,
            global_bs=self._mc2_global_bs,
        )
        return result[0] if isinstance(result, (tuple, list)) else result

    def _group_ep_for(self, ubatch_idx: int) -> str:
        names = self.hccl_comm_name_list
        if ubatch_idx < 0:
            raise RuntimeError(f"ubatch index must be non-negative: {ubatch_idx}")
        return names[ubatch_idx] if ubatch_idx < len(names) else names[0]

    @property
    def _dest_ffn_expert(self) -> int:
        """Expert id standing for this Attention rank's destination FFN rank."""
        return self.role_rank % self.ffn_size

    def _idle_rows(self, hidden_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            (_IDLE_ROWS, hidden_size),
            dtype=self.vllm_config.model_config.dtype,
            device=device,
        )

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
        state = self._dispatch(
            hidden_states,
            active=True,
            dest_expert=self._dest_ffn_expert,
            ubatch_idx=ubatch_idx,
        )
        context.states = state

    def recv_ffn_output(
        self,
        ref_tensor: torch.Tensor,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not self._initialized:
            raise RuntimeError("MC2 connector is not initialized")
        state = self._mc2_stages.by_stage.get(ubatch_idx)
        if state is None or state.expand_x is None:
            raise RuntimeError(
                "MC2 connector received no Attention-side dispatch for stage "
                f"{ubatch_idx}",
            )
        # An Attention rank holds no selected experts, so its own dispatch
        # produced no rows; it enters combine with that empty payload and comes
        # out holding its own tokens again, carrying the FFN result.
        result = self._combine(state.expand_x, state, ubatch_idx=ubatch_idx)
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
        device = torch.device(f"npu:{self.local_rank}")
        hidden_size = int(self.vllm_config.model_config.get_hidden_size())
        # The FFN rank contributes nothing of its own, so it joins with one
        # masked placeholder row.
        state = self._dispatch(
            self._idle_rows(hidden_size, device),
            active=False,
            dest_expert=0,
            ubatch_idx=ubatch_idx,
        )
        metadata = AFDTransferMetadata.create_ffn_metadata(
            layer_idx=layer_idx,
            stage_idx=ubatch_idx,
            # seq_lens must stay positive even on a step where this FFN rank was
            # routed nothing; the payload below is sliced by active_rows anyway.
            seq_lens=[max(1, state.active_rows)],
        )
        context = AFDTransferContext(metadata=metadata, states=state)
        received = cast(torch.Tensor, state.expand_x)
        return AFDA2FTransferPayload(
            hidden_states=received[: state.active_rows],
            context=context,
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
        ubatch_idx = int(kwargs.get("ubatch_idx", context.metadata.stage_idx))
        if state.expand_x is None:
            raise RuntimeError("MC2 FFN side is missing its dispatch result")
        # Combine reads the full dispatch-shaped buffer, so the FFN result is
        # written back over the rows that were actually received.
        payload = state.expand_x
        rows = min(int(ffn_output.shape[0]), int(payload.shape[0]))
        payload[:rows].copy_(ffn_output[:rows])
        self._combine(payload, state, ubatch_idx=ubatch_idx)
