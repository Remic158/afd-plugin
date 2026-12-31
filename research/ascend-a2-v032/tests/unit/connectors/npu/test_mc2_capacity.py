"""The MC2 buffer must be sized for the topology the pool may REACH.

Sizing it for the current pool is what killed an attention grow under graph
capture: at 2A1F with a 256-token budget `global_bs` is 768, the grow to 4A1F
asked for 1280, and HCCL refused to enlarge an MC2 communication resource
already allocated on the surviving FFN rank's nearly-full card
(`HcclAllocComResourceByTiling ... ret = 4`). The rendezvous had already
succeeded, so nothing earlier in the resize reported a problem.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.connectors.npu.mc2.connector import MC2AFDConnector


def _connector(attn, ffn, declared_attn):
    """A bare connector carrying only what the sizing reads."""
    conn = object.__new__(MC2AFDConnector)
    conn.attn_size = attn
    conn.ffn_size = ffn
    conn.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(elastic_ep_max_dp_size=declared_attn)
    )
    return conn


def test_sized_for_the_declared_attention_maximum_not_the_current_pool():
    # 2A1F today, but --elastic-ep-max-dp-size 4 means 4A1F is reachable.
    assert _connector(2, 1, 4).planned_capacity_world() == 5


def test_a_pool_at_its_maximum_is_sized_exactly():
    assert _connector(4, 1, 4).planned_capacity_world() == 5


def test_no_declaration_falls_back_to_the_current_pool():
    assert _connector(2, 1, None).planned_capacity_world() == 3


def test_a_declaration_below_the_current_pool_cannot_shrink_the_buffer():
    """A buffer smaller than the running topology would fail immediately."""
    assert _connector(6, 1, 2).planned_capacity_world() == 7


@pytest.mark.parametrize("junk", ["", "not-a-number", None])
def test_unusable_ffn_declaration_is_ignored_rather_than_raising(monkeypatch, junk):
    if junk is None:
        monkeypatch.delenv("VLLM_AFD_MAX_FFN_SIZE", raising=False)
    else:
        monkeypatch.setenv("VLLM_AFD_MAX_FFN_SIZE", junk)
    assert _connector(2, 1, 2).planned_capacity_world() == 3


def test_ffn_maximum_can_be_declared_since_upstream_has_no_field(monkeypatch):
    """An FFN grow needs the same pre-sizing and has no upstream ceiling."""
    monkeypatch.setenv("VLLM_AFD_MAX_FFN_SIZE", "2")
    assert _connector(2, 1, 2).planned_capacity_world() == 4


def test_the_exact_failing_case_would_now_need_no_reallocation(monkeypatch):
    """2A1F -> 4A1F, the grow that died, sized once at 1280 rows."""
    monkeypatch.delenv("VLLM_AFD_MAX_FFN_SIZE", raising=False)
    budget = 256
    at_2a1f = _connector(2, 1, 4).planned_capacity_world() * budget
    at_4a1f = _connector(4, 1, 4).planned_capacity_world() * budget
    assert at_2a1f == at_4a1f == 1280
