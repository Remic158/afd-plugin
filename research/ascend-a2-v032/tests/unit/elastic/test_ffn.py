# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

import asyncio
import copy
import logging
import sys
import types
from types import SimpleNamespace

import pytest

from afd_plugin.config import parse_afd_config
from afd_plugin.elastic.config import ElasticTopology
from afd_plugin.elastic.ffn import FFNActorManager


def test_shutdown_does_not_import_ray_during_interpreter_finalization(
    config, monkeypatch
):
    # The client registers a weakref finalizer on FFNActorManager, so shutdown
    # can run while the interpreter is tearing itself down (observed as
    # AsyncLLM.__del__ -> shutdown -> ImportError: sys.meta_path is None).
    # Nothing can be reaped at that point, and failing there hides the real
    # exit reason, so the guard must hold before the ray import.
    monkeypatch.setattr(sys, "is_finalizing", lambda: True, raising=False)
    monkeypatch.setitem(sys.modules, "ray", None)
    manager = FFNActorManager(config)
    actor = object()
    manager.actors = [actor]

    manager.shutdown()

    assert manager.actors == [actor], "finalizing must not touch the actor handles"


def test_ffn_configs_are_independent_and_initialize_collectively(config, monkeypatch):
    # initialize_roles picks the FFN worker class from the running platform, so
    # the seam needs a platform double, not a vLLM install: tests/unit must also
    # run on a host that has neither vLLM nor torch.
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    platforms = types.ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(  # type: ignore[attr-defined]
        device_type="cpu"
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    original = copy.deepcopy(config)
    manager = FFNActorManager(config)
    seen = []

    async def initialize(cfg):
        seen.append(cfg)
        # Collective setup must enter all ranks before any awaits completion.
        await asyncio.sleep(0)
        assert len(seen) == 2

    manager.actors = [
        SimpleNamespace(initialize_role=SimpleNamespace(remote=initialize))
        for _ in range(2)
    ]
    topology = ElasticTopology(4, 2)
    afd = topology.afd_config(parse_afd_config(config), port=32100, role="ffn")
    asyncio.run(manager.initialize_roles(topology, afd, 32101))
    assert config == original
    for rank, cfg in enumerate(seen):
        parallel = cfg.parallel_config
        assert parallel.data_parallel_size == 2
        assert parallel.data_parallel_rank == rank
        assert parallel.data_parallel_rank_local == 0
        assert not parallel.enable_elastic_ep
        assert parallel.placement_group is None
        assert parallel.assigned_physical_gpu_ids is None
        assert parallel._data_parallel_master_port_list == [32101]
        assert cfg.additional_config["afd"]["role"] == "ffn"
    seen[0].parallel_config._data_parallel_master_port_list.pop()
    assert seen[1].parallel_config._data_parallel_master_port_list == [32101]


def _stub_ray_and_platform(monkeypatch, *, never_ready: bool):
    """A minimal Ray double: placement groups that are created and removed."""
    created: list = []
    removed: list = []

    class _NeverReady:
        async def ready(self):
            await asyncio.sleep(30)

    class _Ready:
        async def ready(self):
            await asyncio.sleep(0)

    kind = _NeverReady if never_ready else _Ready

    def placement_group(bundles, strategy=None):
        pg = kind()
        created.append(pg)
        return pg

    util = types.ModuleType("ray.util")
    util.placement_group = placement_group  # type: ignore[attr-defined]
    util.remove_placement_group = removed.append  # type: ignore[attr-defined]
    ray = types.ModuleType("ray")
    ray.util = util  # type: ignore[attr-defined]
    ray.kill = lambda actor: None  # type: ignore[attr-defined]

    class _ActorHandle:
        def options(self, **kw):
            return self

        def remote(self):
            return _ActorHandle()

        # A standby is warmed by a fire-and-forget remote call; the double only
        # has to accept it.
        prewarm = SimpleNamespace(remote=lambda: None)

    ray.remote = lambda cls: _ActorHandle()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(sys.modules, "ray.util", util)

    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    platforms = types.ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(  # type: ignore[attr-defined]
        device_type="npu",
        ray_device_key="NPU",
        device_control_env_var="ASCEND_RT_VISIBLE_DEVICES",
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    strategies = types.ModuleType("ray.util.scheduling_strategies")

    class PlacementGroupSchedulingStrategy:
        def __init__(self, **kw):
            pass

    strategies.PlacementGroupSchedulingStrategy = (  # type: ignore[attr-defined]
        PlacementGroupSchedulingStrategy
    )
    monkeypatch.setitem(sys.modules, "ray.util.scheduling_strategies", strategies)
    monkeypatch.setitem(sys.modules, "vllm.ray", types.ModuleType("vllm.ray"))
    ray_env = types.ModuleType("vllm.ray.ray_env")
    ray_env.get_env_vars_to_copy = lambda destination=None: ()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.ray.ray_env", ray_env)
    return created, removed


def test_reserve_gives_up_on_a_deadline_and_removes_what_it_created(
    config, monkeypatch
):
    # An unplaceable bundle must come back as a refusal. The device-capacity
    # preflight only sees what Ray reports as present, so a device held by
    # another job surfaces here -- and if this wait sat behind prepare() the
    # schedulers would already be paused and the gate raised, ending the
    # deployment instead of refusing the request. Removing the cleanup makes
    # `removed` empty; removing the deadline makes this hang for 30s.
    created, removed = _stub_ray_and_platform(monkeypatch, never_ready=True)
    manager = FFNActorManager(config)

    with pytest.raises(TimeoutError, match="no placement group became schedulable"):
        asyncio.run(manager.reserve(2, 0.05))

    # Groups are reserved one at a time, so the first timeout aborts the rest;
    # what matters is that everything created by this call is removed.
    assert created, "reserve() must actually create the bundles it waits on"
    assert removed == created, "a failed reservation must not leak bundles"
    assert manager._reserved == []
    assert manager.actors == []

    # A leftover from an earlier request that never reached spawn() is dropped
    # by the next reserve(), so retries do not stack groups.
    stale = object()
    manager._reserved = [stale]
    with pytest.raises(TimeoutError, match="no placement group"):
        asyncio.run(manager.reserve(2, 0.05))
    assert stale in removed
    assert manager._reserved == []


def test_spawn_never_waits_on_an_unreserved_placement(config, monkeypatch):
    # spawn() consumes reservations; it must not fall back to creating its own
    # and waiting indefinitely, or the deadline above could be bypassed by any
    # future caller.
    created, removed = _stub_ray_and_platform(monkeypatch, never_ready=True)
    manager = FFNActorManager(config)

    with pytest.raises(RuntimeError, match="no placement group; call reserve"):
        asyncio.run(manager.spawn(1))
    assert created == []
    assert manager.actors == []


def test_reserve_only_the_net_increase_not_a_second_full_set(config, monkeypatch):
    """A resize whose final size fits must not demand old + new devices.

    On NPU the actors are replaced, but their bundles are reused by the fresh
    processes. Reserving ``size`` bundles on top of the ones the old ranks
    still hold stacks both device sets at once -- 4Ax1F -> 4Ax2F on six NPUs
    demanded seven -- so a fitting resize was refused with no contention at
    all. Mutating ``needed`` back to the full size fails this.
    """
    created, removed = _stub_ray_and_platform(monkeypatch, never_ready=False)
    manager = FFNActorManager(config)
    manager.actors = [SimpleNamespace(), SimpleNamespace()]  # two live ranks

    asyncio.run(manager.reserve(3))

    assert len(created) == 1, "only the net increase may be reserved"
    assert len(removed) == 0


def test_spawn_reuses_replaced_actors_bundles(config, monkeypatch):
    """Killed actors' bundles go to the fresh processes, not back to Ray."""
    created, removed = _stub_ray_and_platform(monkeypatch, never_ready=False)
    manager = FFNActorManager(config)
    old_pg = object()
    manager.actors = [SimpleNamespace()]
    manager.placement_groups = [old_pg]

    asyncio.run(manager.reserve(2))  # net increase: 1 new bundle
    asyncio.run(manager.spawn(2))

    assert old_pg in manager.placement_groups, "the old bundle must be reused"
    assert manager.placement_groups == [old_pg, created[0]]
    assert len(manager.actors) == 2
    # Nothing was released: the surplus was zero.
    assert removed == []


def _release_role_harness(monkeypatch, *, reset_env=None):
    """Drive FFNActor.release_role with every heavy dependency doubled.

    tests/unit must run on a host with neither vLLM, torch nor vllm_ascend, so
    the seams are stubbed and the test asserts on the *order* of the calls that
    reach them, which is the whole content of the fix.
    """
    from afd_plugin.elastic.ffn import FFNActor

    calls: list[str] = []

    torch_mod = types.ModuleType("torch")
    torch_mod.npu = SimpleNamespace(empty_cache=lambda: calls.append("empty_cache"))
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    vllm_ps = types.ModuleType("vllm.distributed.parallel_state")
    vllm_ps.cleanup_dist_env_and_memory = lambda: calls.append("cleanup_dist_env")
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", types.ModuleType("vllm.distributed")
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", vllm_ps)

    ascend_ps = types.ModuleType("vllm_ascend.distributed.parallel_state")
    ascend_ps.destroy_ascend_model_parallel = lambda: calls.append("destroy_ascend_mp")
    ascend_ps.model_parallel_initialized = lambda: True
    monkeypatch.setitem(sys.modules, "vllm_ascend", types.ModuleType("vllm_ascend"))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.distributed",
        types.ModuleType("vllm_ascend.distributed"),
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.distributed.parallel_state", ascend_ps
    )

    if reset_env is None:
        monkeypatch.delenv("VLLM_AFD_RESET_ASCEND_MP", raising=False)
    else:
        monkeypatch.setenv("VLLM_AFD_RESET_ASCEND_MP", reset_env)
    monkeypatch.delenv("VLLM_AFD_ABORT_HCCL_ON_RELEASE", raising=False)

    actor = FFNActor.__new__(FFNActor)
    actor.executor = SimpleNamespace(shutdown=lambda: calls.append("executor_shutdown"))
    monkeypatch.setattr(FFNActor, "_device_free_gib", lambda self: 0.0, raising=False)

    actor.release_role()
    return calls


def test_release_role_clears_ascend_globals_before_the_world_goes(monkeypatch):
    # The grow direction deadlocked because init_ascend_model_parallel returns
    # early on "_MC2 is not None", a process-global that nothing on the elastic
    # path reset: a survivor rebuilt none of the Ascend groups while the fresh
    # rank rebuilt all of them and waited forever on a collective new_group.
    #
    # Order is the substance here, not just presence. The Ascend auxiliary
    # groups must be destroyed while the c10d world they were built on is still
    # alive, which is why this runs before cleanup_dist_env_and_memory -- the
    # same ordering ffn_faas/platforms/npu/environment.py already uses.
    calls = _release_role_harness(monkeypatch)

    assert "destroy_ascend_mp" in calls, "a released role must clear the Ascend globals"
    assert calls.index("destroy_ascend_mp") < calls.index("cleanup_dist_env"), (
        "the Ascend auxiliary groups must go while their c10d world is still alive"
    )


def test_release_role_reset_can_be_switched_off_for_an_ab(monkeypatch):
    # VLLM_AFD_RESET_ASCEND_MP=0 restores the pre-fix behaviour so the arm can
    # be run both ways against one build.
    calls = _release_role_harness(monkeypatch, reset_env="0")

    assert "destroy_ascend_mp" not in calls
    assert "cleanup_dist_env" in calls, "the rest of the teardown must be unaffected"


def test_release_role_survives_a_raising_destroy(monkeypatch):
    # A coordinator whose process groups are already gone can raise on destroy.
    # The globals still have to end up None, or the next
    # init_ascend_model_parallel returns early all the same and the deadlock is
    # back -- so the fallback resets them directly rather than giving up.
    from afd_plugin.elastic.ffn import FFNActor

    calls: list[str] = []
    torch_mod = types.ModuleType("torch")
    torch_mod.npu = SimpleNamespace(empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    vllm_ps = types.ModuleType("vllm.distributed.parallel_state")
    vllm_ps.cleanup_dist_env_and_memory = lambda: calls.append("cleanup_dist_env")
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", types.ModuleType("vllm.distributed")
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", vllm_ps)

    def _boom():
        raise RuntimeError("process group already destroyed")

    ascend_ps = types.ModuleType("vllm_ascend.distributed.parallel_state")
    ascend_ps.destroy_ascend_model_parallel = _boom
    ascend_ps.model_parallel_initialized = lambda: True
    ascend_ps._MC2 = object()
    ascend_ps._P_TP = object()
    monkeypatch.setitem(sys.modules, "vllm_ascend", types.ModuleType("vllm_ascend"))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.distributed",
        types.ModuleType("vllm_ascend.distributed"),
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.distributed.parallel_state", ascend_ps
    )
    monkeypatch.delenv("VLLM_AFD_RESET_ASCEND_MP", raising=False)
    monkeypatch.delenv("VLLM_AFD_ABORT_HCCL_ON_RELEASE", raising=False)

    actor = FFNActor.__new__(FFNActor)
    actor.executor = SimpleNamespace(shutdown=lambda: None)
    monkeypatch.setattr(FFNActor, "_device_free_gib", lambda self: 0.0, raising=False)

    actor.release_role()

    assert ascend_ps._MC2 is None, (
        "the global that gates the early return must end up None"
    )
    assert ascend_ps._P_TP is None
    assert "cleanup_dist_env" in calls, "a raising destroy must not abort the teardown"


def _prespawn_manager(config, monkeypatch, *, actors: int):
    """A manager holding ``actors`` live actors, with Ray and the platform doubled."""
    created, removed = _stub_ray_and_platform(monkeypatch, never_ready=False)
    manager = FFNActorManager(config)
    manager.actors = [SimpleNamespace() for _ in range(actors)]
    manager.placement_groups = [object() for _ in range(actors)]
    return manager, created, removed


def test_prespawn_is_off_unless_its_switch_is_on(config, monkeypatch):
    """Default behaviour must be byte-identical, so the 93.8 s grow reproduces."""
    monkeypatch.delenv("VLLM_AFD_WARM_FFN_STANDBY", raising=False)
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    manager, _, _ = _prespawn_manager(config, monkeypatch, actors=1)

    assert manager.prespawn(2) is False
    assert len(manager.actors) == 1


def test_prespawn_starts_a_grows_actors_before_anything_is_torn_down(
    config, monkeypatch
):
    monkeypatch.setenv("VLLM_AFD_WARM_FFN_STANDBY", "1")
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    manager, created, _ = _prespawn_manager(config, monkeypatch, actors=1)
    asyncio.run(manager.reserve(2))  # net increase: one bundle

    assert manager.prespawn(2) is True
    assert len(manager.actors) == 2, "the newcomer must exist before release_roles"
    assert manager.placement_groups[-1] is created[0]
    assert manager._reserved == [], "the reservation was consumed, not stacked"


def test_prespawn_warms_only_what_it_created_and_does_not_wait(config, monkeypatch):
    """Prespawning alone moves ~7.9 s of process start; the ~23.9 s of torch and
    vLLM import only moves if the standby is told to import. Every heavy import
    in FFNActor is method-local, so a bare actor has loaded nothing."""
    monkeypatch.setenv("VLLM_AFD_WARM_FFN_STANDBY", "1")
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    warmed: list = []

    class _Warmable:
        def __init__(self, name):
            self.name = name
            self.prewarm = SimpleNamespace(remote=lambda: warmed.append(self.name))

    created, _ = _stub_ray_and_platform(monkeypatch, never_ready=False)
    import ray as _ray  # the double installed above

    counter = iter(range(1, 99))
    survivor = _Warmable("survivor")

    class _Handle:
        def options(self, **kw):
            return self

        def remote(self):
            return _Warmable(f"fresh{next(counter)}")

    monkeypatch.setattr(_ray, "remote", lambda cls: _Handle(), raising=False)
    manager = FFNActorManager(config)
    manager.actors = [survivor]
    manager.placement_groups = [object()]
    asyncio.run(manager.reserve(2))

    assert manager.prespawn(2) is True
    assert warmed == ["fresh1"], "warm the newcomer, never the serving survivor"


def test_prespawn_never_kills_so_a_shrink_is_untouched(config, monkeypatch):
    """A leaving rank must keep its process until release_role has run on it."""
    monkeypatch.setenv("VLLM_AFD_WARM_FFN_STANDBY", "1")
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    manager, _, removed = _prespawn_manager(config, monkeypatch, actors=2)

    assert manager.prespawn(1) is False
    assert len(manager.actors) == 2
    assert removed == []


def test_prespawn_stands_aside_for_the_replace_all_rule(config, monkeypatch):
    """With survivors not kept, spawn() would kill whatever this created."""
    monkeypatch.setenv("VLLM_AFD_WARM_FFN_STANDBY", "1")
    monkeypatch.delenv("VLLM_AFD_KEEP_FFN_ACTORS", raising=False)
    manager, _, _ = _prespawn_manager(config, monkeypatch, actors=1)

    assert manager.prespawn(2) is False
    assert len(manager.actors) == 1


def test_prespawn_stands_aside_for_the_fresh_root_switch(config, monkeypatch):
    """That switch keys on how many actors spawn() finds, which this would defeat."""
    monkeypatch.setenv("VLLM_AFD_WARM_FFN_STANDBY", "1")
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    monkeypatch.setenv("VLLM_AFD_FRESH_FFN_ROOT", "1")
    manager, _, _ = _prespawn_manager(config, monkeypatch, actors=1)

    assert manager.prespawn(2) is False
    assert len(manager.actors) == 1


def _spare_manager(config, monkeypatch, *, actors: int):
    """A manager holding `actors` live FFN actors, with kills recorded."""
    killed: list = []
    created, removed = _stub_ray_and_platform(monkeypatch, never_ready=False)
    import ray as _ray  # the double installed above

    monkeypatch.setattr(_ray, "kill", killed.append, raising=False)
    manager = FFNActorManager(config)
    manager.actors = [SimpleNamespace(name=f"a{i}") for i in range(actors)]
    manager.placement_groups = [SimpleNamespace(name=f"pg{i}") for i in range(actors)]
    return manager, killed, created, removed


def test_spare_is_off_unless_its_switch_is_on(config, monkeypatch):
    """Default behaviour stays byte-identical so every measured window reproduces."""
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    monkeypatch.delenv("VLLM_AFD_FFN_SPARE", raising=False)
    manager, killed, _, removed = _spare_manager(config, monkeypatch, actors=2)
    leaving = manager.actors[-1]
    leaving_pg = manager.placement_groups[-1]

    asyncio.run(manager.spawn(1))

    assert manager._spares == []
    assert killed == [leaving], "without the switch a shrink still kills"
    assert leaving_pg in removed, "and still returns the card to the cluster"


def test_spare_needs_kept_actors_because_replace_all_would_kill_it(
    config, monkeypatch
):
    """Under the replace-all rule spawn() kills everything it did not create, so a
    spare kept there would be destroyed on the next resize."""
    monkeypatch.delenv("VLLM_AFD_KEEP_FFN_ACTORS", raising=False)
    monkeypatch.setenv("VLLM_AFD_FFN_SPARE", "1")
    manager, _, _, _ = _spare_manager(config, monkeypatch, actors=2)

    assert manager._spare_slots() == 0


def test_a_shrink_keeps_the_leaving_rank_as_a_warm_spare(config, monkeypatch):
    """The leaving rank is already a warm process on the very card the shrink
    vacates, and release_roles has already released it, so it is the cheapest
    possible newcomer for the grow back."""
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    monkeypatch.setenv("VLLM_AFD_FFN_SPARE", "1")
    manager, killed, _, removed = _spare_manager(config, monkeypatch, actors=2)
    leaving = manager.actors[-1]
    leaving_pg = manager.placement_groups[-1]

    asyncio.run(manager.spawn(1))

    assert manager.actors == manager.actors[:1]
    assert manager._spares == [(leaving, leaving_pg)]
    assert killed == [], "a spare must not be killed"
    assert leaving_pg not in removed, "it holds its card, which is the cost"


def test_a_grow_back_reuses_the_spare_and_creates_no_actor(config, monkeypatch):
    """The whole point: no Ray scheduling (3.8 s) and no import (25.2 s)."""
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    monkeypatch.setenv("VLLM_AFD_FFN_SPARE", "1")
    manager, killed, _, _ = _spare_manager(config, monkeypatch, actors=2)
    leaving = manager.actors[-1]
    leaving_pg = manager.placement_groups[-1]
    asyncio.run(manager.spawn(1))

    asyncio.run(manager.spawn(2))

    assert manager.actors[-1] is leaving, "the grow back got the warm process"
    assert manager.placement_groups[-1] is leaving_pg, "on its own card"
    assert manager._spares == []
    assert killed == []


def test_reserve_does_not_ask_for_a_card_a_spare_already_holds(config, monkeypatch):
    """Reserving for a spare's card too would demand a device the final size does
    not need, which is how a resize that fits gets refused."""
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    monkeypatch.setenv("VLLM_AFD_FFN_SPARE", "1")
    manager, _, created, _ = _spare_manager(config, monkeypatch, actors=2)
    asyncio.run(manager.spawn(1))
    before = len(created)

    asyncio.run(manager.reserve(2))

    assert len(created) == before, "the spare's bundle covers the increase"
    assert manager._reserved == []


def test_shutdown_reaps_spares_so_a_card_does_not_leak(config, monkeypatch):
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    monkeypatch.setenv("VLLM_AFD_FFN_SPARE", "1")
    manager, killed, _, removed = _spare_manager(config, monkeypatch, actors=2)
    leaving = manager.actors[-1]
    leaving_pg = manager.placement_groups[-1]
    asyncio.run(manager.spawn(1))

    manager.shutdown()

    assert leaving in killed
    assert leaving_pg in removed
    assert manager._spares == []


def test_the_spare_path_says_so_in_the_log(config, monkeypatch, caplog):
    """A fast grow must not be mistakable for this working. An arm whose log has
    no reuse line reused nothing, whatever its window says."""
    monkeypatch.setenv("VLLM_AFD_KEEP_FFN_ACTORS", "1")
    monkeypatch.setenv("VLLM_AFD_FFN_SPARE", "1")
    manager, _, _, _ = _spare_manager(config, monkeypatch, actors=2)

    with caplog.at_level(logging.WARNING, logger="vllm.afd_elastic_ffn"):
        asyncio.run(manager.spawn(1))
        assert any(
            "keeping the leaving FFN rank warm" in r.message for r in caplog.records
        )
        caplog.clear()
        asyncio.run(manager.spawn(2))
        assert any(
            "grow reused 1 warm spare" in r.message for r in caplog.records
        )
