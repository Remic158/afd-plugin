# SPDX-License-Identifier: Apache-2.0
"""Hardware check for the MC2-backed AFD exchange on Ascend A2 (910B).

Exercises exactly the mapping :class:`MC2AFDConnector` relies on, without
standing up vLLM:

* world ranks ``[0, ffn_size)`` are FFN and ``[ffn_size, ffn_size + attn_size)``
  are Attention, matching ``build_camp2p_topology``,
* ``moe_expert_num`` equals the AFD world size, so rank *i* owns expert *i*,
* an Attention rank labels every token with expert ``role_rank % ffn_size``,
* a rank with nothing to contribute joins with one row addressed to the
  opposite pool, which discards it.

The exchange is repeated, because a pair that works once need not work twice:
``x_active_mask`` -- the obvious way to keep an idle rank's row off the wire --
completes one dispatch and combine on 4x 910B2 and then deadlocks inside the
second dispatch.

Run with::

    HCCL_BUFFSIZE=512 torchrun --standalone --nproc_per_node=4 \
        tests/npu/test_mc2_exchange.py
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch_npu

ATTN_SIZE = int(os.environ.get("AFD_TEST_A", "2"))
FFN_SIZE = int(os.environ.get("AFD_TEST_F", "2"))
BATCH = int(os.environ.get("AFD_TEST_BS", "8"))
HIDDEN = int(os.environ.get("AFD_TEST_H", "128"))
EXCHANGES = int(os.environ.get("AFD_TEST_EXCHANGES", "4"))


def main() -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    group = dist.distributed_c10d._get_default_group()
    group_ep = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)

    world = FFN_SIZE + ATTN_SIZE
    assert world == dist.get_world_size(), (
        f"launch with {world} processes for {ATTN_SIZE}A{FFN_SIZE}F"
    )
    global_bs = BATCH * world
    is_ffn = rank < FFN_SIZE
    role_rank = rank if is_ffn else rank - FFN_SIZE
    # An idle FFN row is parked on an Attention rank, which never reads what
    # dispatch delivers to it.
    dest_expert = FFN_SIZE + (role_rank % ATTN_SIZE) if is_ffn else role_rank % FFN_SIZE
    rows = 1 if is_ffn else BATCH
    # How many idle rows this Attention rank is the parking slot for.
    parked = sum(1 for f in range(FFN_SIZE) if f % ATTN_SIZE == role_rank)

    x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device="npu")
    if not is_ffn:
        stamp = torch.arange(rows, dtype=torch.bfloat16, device="npu")
        x[:, 0] = stamp + 100 * (role_rank + 1)
    expert_ids = torch.full((rows, 1), dest_expert, dtype=torch.int32, device="npu")
    expert_scales = torch.ones((rows, 1), dtype=torch.float32, device="npu")

    # torch_npu builds the HCCL communicator lazily and the MC2 operators look
    # it up by name, so the group must have carried traffic first.
    warm = torch.ones(1, device="npu")
    dist.all_reduce(warm)
    torch.npu.synchronize()

    for exchange in range(EXCHANGES):
        outputs = torch_npu.npu_moe_distribute_dispatch_v2(
            x=x,
            expert_ids=expert_ids,
            group_ep=group_ep,
            ep_world_size=world,
            ep_rank_id=rank,
            moe_expert_num=world,
            expert_scales=expert_scales,
            shared_expert_num=0,
            shared_expert_rank_num=0,
            global_bs=global_bs,
            expert_token_nums_type=1,
        )
        expand_x, _dynamic, assist, token_nums, ep_recv = outputs[:5]
        expand_scales = outputs[6]
        torch.npu.synchronize()

        received = int(token_nums.sum().item())
        role = f"FFN{role_rank}" if is_ffn else f"ATTN{role_rank}->expert{dest_expert}"
        print(
            f"[rank{rank}] {role}: exchange {exchange} received {received} rows",
            flush=True,
        )
        if is_ffn:
            expected_source = 100 * (role_rank + 1)
            assert received == BATCH, f"FFN rank {role_rank} got {received} rows"
            first = float(expand_x[0, 0].float().item())
            assert abs(first - expected_source) < 0.6, (
                f"FFN rank {role_rank} received rows from the wrong Attention rank: "
                f"stamp {first}, expected {expected_source}"
            )
        else:
            assert received == parked, (
                f"Attention rank {role_rank} should receive only the {parked} "
                f"parked idle rows, got {received}"
            )

        payload = expand_x.clone()
        if is_ffn and received:
            payload[:received] = expand_x[:received] * 2  # stand-in for the FFN block

        combined = torch_npu.npu_moe_distribute_combine_v2(
            expand_x=payload,
            expert_ids=expert_ids,
            assist_info_for_combine=assist,
            ep_send_counts=ep_recv,
            expert_scales=expert_scales,
            group_ep=group_ep,
            ep_world_size=world,
            ep_rank_id=rank,
            moe_expert_num=world,
            expand_scales=expand_scales,
            shared_expert_num=0,
            shared_expert_rank_num=0,
            global_bs=global_bs,
        )
        torch.npu.synchronize()
        y = combined[0] if isinstance(combined, (tuple, list)) else combined

        if not is_ffn:
            want = (x.float() * 2)[:, 0]
            got = y.float()[:rows, 0]
            assert torch.allclose(got, want, atol=0.6), (
                f"Attention rank {role_rank} got {got.tolist()} want {want.tolist()}"
            )
            print(
                f"[rank{rank}] {role}: exchange {exchange} round trip OK",
                flush=True,
            )
        else:
            print(
                f"[rank{rank}] {role}: exchange {exchange} combine returned "
                f"{tuple(y.shape)}",
                flush=True,
            )

    print(f"[rank{rank}] {role}: all {EXCHANGES} exchanges OK", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
