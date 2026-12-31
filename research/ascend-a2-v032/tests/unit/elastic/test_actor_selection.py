# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Regression for native EEP's zero-new-remote [-0:] slice."""

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from afd_plugin.elastic.config import is_elastic_attention


def test_only_new_local_actor_is_waited_and_started(monkeypatch, config):
    events = []

    class Actor:
        def __init__(self, name):
            self.wait_for_init = SimpleNamespace(
                remote=lambda: events.append((name, "wait"))
            )
            self.run = SimpleNamespace(remote=lambda: events.append((name, "run")))

    new_actor = Actor("new_local")
    factory = SimpleNamespace(
        options=lambda **kwargs: SimpleNamespace(remote=lambda **kwargs: new_actor)
    )
    stubs: dict[str, dict[str, Any]] = {
        "ray": {"remote": lambda cls: factory, "get": lambda refs: None},
        "ray.runtime_env": {"RuntimeEnv": lambda **kwargs: kwargs},
        "ray.util.scheduling_strategies": {
            "PlacementGroupSchedulingStrategy": lambda **kwargs: kwargs
        },
        "vllm.v1.engine.core": {
            "DPMoEEngineCoreActor": Actor,
            "EngineCoreActor": Actor,
        },
        "afd_plugin.elastic.ray_actor": {"AFDEngineCoreActor": Actor},
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).parents[3] / "afd_plugin/compat/patches/elastic_actors.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "scale_up_elastic_ep"
    ]
    # scale_up_elastic_ep reads current_platform to decide which bundle the new
    # actor is placed on, so the exec namespace has to carry one. Default to a
    # non-NPU platform here; test_new_actor_holds_its_device_bundle_on_npu
    # covers the Ascend branch.
    namespace = {
        "VllmConfig": SimpleNamespace,
        "is_elastic_attention": is_elastic_attention,
        "upstream": SimpleNamespace(_apply_dp_identity_suffix=lambda cfg, rank: None),
        "current_platform": SimpleNamespace(device_type="cuda", ray_device_key="GPU"),
    }
    exec(compile(tree, str(path), "exec"), namespace)
    config.model_config.is_moe = True
    config.parallel_config.world_size = 1
    config.parallel_config.data_parallel_size_local = 1
    config.parallel_config.data_parallel_master_ip = "10.0.0.1"
    pg = SimpleNamespace(bundle_specs=[{"GPU": 1, "node:10.0.0.1": 0.001}, {"CPU": 1}])
    manager = SimpleNamespace(
        local_engine_actors=[Actor("old_local")],
        remote_engine_actors=[Actor("old_remote")],
        add_dp_placement_groups=lambda cfg, size: ([pg], [1]),
        env_vars_dict={},
        executor_class=None,
        log_stats=False,
        addresses=None,
        created_placement_groups=[],
        placement_group_is_local=[],
        run_refs=[],
        actor_run_ref_dict={},
    )
    namespace["scale_up_elastic_ep"](manager, config, 3, 0)
    assert events == [("new_local", "wait"), ("new_local", "run")]
    assert len(manager.actor_run_ref_dict) == 1


def test_new_actor_holds_its_device_bundle_on_npu(monkeypatch, config):
    """On Ascend a scaled-up actor takes bundle 0 with the NPU resource.

    Ray otherwise places it on the group's spare CPU bundle and enters with
    ASCEND_RT_VISIBLE_DEVICES="", which CANN has already read by the time the
    actor's __init__ runs. Every engine core then dies with aclInit "Invalid
    device ID", so the placement is the fix and is worth pinning.
    """
    seen: dict[str, Any] = {}

    class Actor:
        def __init__(self, name="actor"):
            self.wait_for_init = SimpleNamespace(remote=lambda: None)
            self.run = SimpleNamespace(remote=lambda: None)

    def options(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(remote=lambda **kw: Actor())

    stubs: dict[str, dict[str, Any]] = {
        "ray": {
            "remote": lambda cls: SimpleNamespace(options=options),
            "get": lambda refs: None,
        },
        "ray.runtime_env": {"RuntimeEnv": lambda **kwargs: kwargs},
        "ray.util.scheduling_strategies": {
            "PlacementGroupSchedulingStrategy": lambda **kwargs: kwargs
        },
        "vllm.v1.engine.core": {
            "DPMoEEngineCoreActor": Actor,
            "EngineCoreActor": Actor,
        },
        "afd_plugin.elastic.ray_actor": {"AFDEngineCoreActor": Actor},
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    path = Path(__file__).parents[3] / "afd_plugin/compat/patches/elastic_actors.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "scale_up_elastic_ep"
    ]
    namespace = {
        "VllmConfig": SimpleNamespace,
        "is_elastic_attention": is_elastic_attention,
        "upstream": SimpleNamespace(_apply_dp_identity_suffix=lambda cfg, rank: None),
        "current_platform": SimpleNamespace(device_type="npu", ray_device_key="NPU"),
    }
    exec(compile(tree, str(path), "exec"), namespace)

    config.model_config.is_moe = True
    config.parallel_config.world_size = 1
    config.parallel_config.data_parallel_size_local = 1
    config.parallel_config.data_parallel_master_ip = "10.0.0.1"
    pg = SimpleNamespace(bundle_specs=[{"NPU": 1, "node:10.0.0.1": 0.001}, {"CPU": 1}])
    manager = SimpleNamespace(
        local_engine_actors=[Actor("old_local")],
        remote_engine_actors=[],
        add_dp_placement_groups=lambda cfg, size: ([pg], [1]),
        env_vars_dict={},
        executor_class=None,
        log_stats=False,
        addresses=None,
        created_placement_groups=[],
        placement_group_is_local=[],
        run_refs=[],
        actor_run_ref_dict={},
    )
    namespace["scale_up_elastic_ep"](manager, config, 2, 0)

    assert seen["scheduling_strategy"]["placement_group_bundle_index"] == 0
    assert seen["resources"] == {"NPU": 1}
    # Bundle 0 carries the device and no CPU share, so asking for one fails to
    # schedule: "cannot fit into any bundles".
    assert seen["num_cpus"] == 0
