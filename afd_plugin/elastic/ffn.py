# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A separate Ray FFN pool; no EngineCore, scheduler, or A routing identities."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import gc
import logging
import os
import sys
from typing import TYPE_CHECKING

from afd_plugin.config import AFDConfig
from afd_plugin.elastic.config import ElasticTopology, set_afd_config

if TYPE_CHECKING:
    from ray.actor import ActorHandle
    from ray.util.placement_group import PlacementGroup
    from vllm.config import VllmConfig
    from vllm.v1.executor import Executor


def _device_attribution() -> tuple[str, str]:
    """(Ray resource key, device visibility env var) for this platform.

    CUDA reports accelerators under the "GPU" resource; Ray 2.48 detects
    Ascend NPUs natively as "NPU" with ASCEND_RT_VISIBLE_DEVICES. Both come
    from the vLLM platform, which vllm-ascend already defines.
    """
    from vllm.platforms import current_platform

    return current_platform.ray_device_key, current_platform.device_control_env_var


class FFNActor:
    """Short control RPCs; model computation runs in the worker's existing thread.

    Runtime imports deliberately follow Ray device assignment in the actor,
    so importing this module on the API process does not initialize the device.
    """

    def __init__(self) -> None:
        import ray

        device_key, env_var = _device_attribution()
        self.device_ids = ray.get_runtime_context().get_accelerator_ids()[device_key]
        os.environ[env_var] = ",".join(self.device_ids)
        os.environ["VLLM_ELASTIC_EP_SCALE_UP_LAUNCH"] = "0"
        self.executor: Executor | None = None

    def rendezvous(self) -> tuple[str, list[int]]:
        from vllm.utils.network_utils import get_ip, get_open_ports_list

        # Both AFD world rank 0 and F role rank 0 reside here. Allocate on the
        # host that actually binds the stores, not on the API host.
        return get_ip(), get_open_ports_list(2)

    def prewarm(self) -> None:
        """Import and load everything ``initialize_role`` will need, early.

        Creating the actor is cheap on purpose: this module imports only stdlib
        at scope, and every heavy import in the class is method-local, so a
        freshly created actor is a bare interpreter. That is why prespawning
        alone moves only the ~7.9 s of Ray process start and leaves the ~23.9 s
        of torch and vLLM import exactly where it was -- inside the resize
        window, at the moment ``initialize_role`` first runs.

        So a standby calls this instead. It performs the same imports
        ``initialize_role`` does and then touches the accelerator, which is what
        loads the CANN libraries and attaches the driver (they read
        ``ASCEND_RT_VISIBLE_DEVICES`` at library load, and ``__init__`` has
        already set it for this actor's own card). ``initialize_role`` then
        finds all of it in ``sys.modules`` and the device already attached.

        Ray runs an actor's methods in order, so an ``initialize_role`` call
        queued behind this one cannot overtake it. Failures are swallowed: a
        standby that could not warm up is still a correct standby, only a slow
        one, and this must never be the thing that fails a resize.
        """
        logger = logging.getLogger("vllm.afd_elastic_ffn")
        try:
            import torch
            from vllm.platforms.interface import (  # noqa: F401
                set_assigned_physical_gpu_ids,
            )
            from vllm.utils.network_utils import get_ip  # noqa: F401
            from vllm.v1.executor import Executor  # noqa: F401

            # Not an allocation: enough to load the runtime and attach.
            available = torch.npu.is_available()
            logger.warning("AFD prewarm: imports done, accelerator=%s", available)
        except Exception as exc:  # noqa: BLE001
            logger.warning("AFD prewarm: skipped (%s: %s)", type(exc).__name__, exc)

    def initialize_role(self, config: VllmConfig) -> None:
        from vllm.platforms.interface import set_assigned_physical_gpu_ids
        from vllm.v1.executor import Executor

        assert self.executor is None
        physical_ids = [int(device) for device in self.device_ids]
        config.parallel_config.assigned_physical_gpu_ids = physical_ids
        set_assigned_physical_gpu_ids(physical_ids)
        self.executor = Executor.get_class(config)(config)

    def collective_rpc(self, method: str, args: tuple = ()):
        assert self.executor is not None
        return self.executor.collective_rpc(method, args=args)

    def _device_free_gib(self) -> float:
        import torch

        return float(torch.npu.mem_get_info()[0]) / (1024**3)

    def _abort_hccl_comms(self) -> None:
        """Abort this process's HCCL communicators before the groups go away.

        Why this exists. A grow that keeps a survivor fails at communicator
        creation -- a parameter error when the survivor roots the rendezvous, a
        silent stall when the newcomer does -- and three explanations are ruled
        out: residue from an earlier resize, the survivor's history of building
        and tearing down groups, and which end roots the meeting. What is left
        is CANN-side state the kept process still holds, and torch_npu's HCCL
        backend exposes two teardown calls that destroy_process_group does not
        obviously make: abort_hccl_comm(None) and abort().

        They have to run while the groups still exist, so this goes before
        cleanup_dist_env_and_memory() rather than after. Every FFN rank
        releases together, so aborting cannot strand a peer that is still
        using the communicator.
        """
        import torch
        from torch.distributed import distributed_c10d as c10d

        logger = logging.getLogger("vllm.afd_elastic_ffn")
        device = torch.device("npu")
        for pg in list(c10d._world.pg_map):
            try:
                backend = pg._get_backend(device)
            except Exception as exc:  # a CPU/gloo group has no NPU backend
                logger.info("AFD release: no NPU backend for a group (%s)", exc)
                continue
            for name, args in (("abort_hccl_comm", (None,)), ("abort", ())):
                call = getattr(backend, name, None)
                if call is None:
                    continue
                try:
                    call(*args)
                    logger.info("AFD release: %s on %s", name, type(backend).__name__)
                except Exception as exc:
                    logger.info("AFD release: %s raised %s", name, exc)

    def _destroy_ascend_model_parallel(self) -> None:
        """Clear vllm_ascend's process-global auxiliary groups.

        This is the one piece of state a kept FFN actor carries across a
        resize that nothing else tears down, and it is why the grow direction
        deadlocks rather than erroring.

        ``init_ascend_model_parallel`` opens with ``if
        model_parallel_initialized(): return``, and
        ``model_parallel_initialized()`` is ``_MC2 is not None``
        (``vllm_ascend/distributed/parallel_state.py``). Those globals belong
        to the *process*, not to the executor, and nothing on the elastic path
        resets them: ``destroy_ascend_model_parallel`` has exactly one caller
        in the whole stack, the FaaS platform teardown, and vllm_ascend does
        not patch vLLM's ``destroy_model_parallel``, so
        ``cleanup_dist_env_and_memory`` never reaches it.

        So a survivor re-enters with ``_MC2`` still set, returns early and
        builds none of the Ascend groups, while the fresh rank builds all of
        them -- and those are ``new_group`` calls, collective over the whole
        world. The newcomer then blocks on a group the survivor will never
        join, with the store connections healthy and nothing to log, which is
        what the live capture of a stalled grow shows: three established TCP
        pairs between the two ranks, no ``SYN_SENT``, ``read_bytes`` zero, and
        the survivor already past ``[EP Rank 0/2]``.

        It also explains why the shrink direction works -- the survivor ends up
        the only FFN rank, so there is no peer to deadlock with -- and why no
        bare reproducer was ever found: none of those arms touches these
        globals.

        Ordering follows the FaaS precedent at
        ``ffn_faas/platforms/npu/environment.py:184``: Ascend aux groups first,
        while the c10d world they were built on is still alive, and only then
        ``cleanup_dist_env_and_memory``. Set ``VLLM_AFD_RESET_ASCEND_MP=0`` to
        restore the old behaviour for an A/B.
        """
        logger = logging.getLogger("vllm.afd_elastic_ffn")
        try:
            from vllm_ascend.distributed.parallel_state import (
                destroy_ascend_model_parallel,
                model_parallel_initialized,
            )
        except ImportError:
            return
        was_set = model_parallel_initialized()
        try:
            destroy_ascend_model_parallel()
        except Exception:
            # A coordinator whose process groups are already gone can raise on
            # destroy. The globals still have to be cleared, or the next
            # init_ascend_model_parallel returns early all the same, so fall
            # back to resetting them directly.
            logger.warning(
                "AFD release: destroy_ascend_model_parallel raised; "
                "clearing the globals directly",
                exc_info=True,
            )
            import vllm_ascend.distributed.parallel_state as aps

            for name in (
                "_KVPP",
                "_MC2",
                "_MLP_TP",
                "_LMTP",
                "_EMBED_TP",
                "_OTP",
                "_QKV_IPROJ_TP",
                "_GPROJ_TP",
                "_SHARED_EXPERT_TP",
                "_P_TP",
                "_DYNAMIC_EPLB",
            ):
                if hasattr(aps, name):
                    setattr(aps, name, None)
        logger.warning(
            "AFD release: Ascend model-parallel globals reset (were %s set)",
            "" if was_set else "NOT",
        )

    def release_role(self) -> None:
        import torch
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

        logger = logging.getLogger("vllm.afd_elastic_ffn")
        if self.executor is not None:
            before = self._device_free_gib()
            self.executor.shutdown()
            self.executor = None
            if os.environ.get("VLLM_AFD_ABORT_HCCL_ON_RELEASE") == "1":
                # Collect first. A retired communicator still referenced by a
                # captured graph or an MC2 window can fault on abort rather
                # than clean up, and the executor's shutdown only drops the
                # last Python reference -- it does not run the finalizers.
                # ``release_link`` collects before ``close()`` for the same
                # reason.
                gc.collect()
                self._abort_hccl_comms()
            if os.environ.get("VLLM_AFD_RESET_ASCEND_MP") != "0":
                self._destroy_ascend_model_parallel()
            cleanup_dist_env_and_memory()
            torch.npu.empty_cache()
            logger.info(
                "AFD release: device free %.2f -> %.2f GiB",
                before,
                self._device_free_gib(),
            )


class FFNActorManager:
    def __init__(self, startup_config: VllmConfig):
        # API-side startup config still has the unaliased model identity.
        self.startup_config = copy.deepcopy(startup_config)
        self.actors: list[ActorHandle] = []
        self.placement_groups: list[PlacementGroup] = []
        # Reserved but not yet populated groups, held between reserve() and
        # spawn() so a resize can secure devices before anything is torn down.
        self._reserved: list[PlacementGroup] = []
        # Warm spares a shrink vacated: (actor, bundle) pairs kept alive so a
        # later grow back reuses a process that has already imported and
        # attached. See _spare_slots() for why this costs a reserved card.
        self._spares: list[tuple[ActorHandle, PlacementGroup]] = []

    def _replaces_all(self, size: int) -> bool:
        from vllm.platforms import current_platform

        # Existing roles have already been released collectively before removal.
        # On Ascend, a reused FFN actor process cannot re-establish its HCCL
        # communicators across a world-size change: the rootInfo rendezvous of
        # a kept rank never meets the fresh rank's (hcclCommInitRootInfoConfig
        # stalls until the 180 s timeout), so every NPU resize replaces the
        # whole actor set with fresh processes (weight reload ~15 s per rank).
        #
        # VLLM_AFD_KEEP_FFN_ACTORS=1 suspends that rule so the claim can be
        # measured rather than assumed. A standalone test on 910B2 (one process
        # per card, file:// rendezvous, world 2 -> 3) shows a surviving process
        # destroying its process group and joining a new, differently sized one
        # in 0.22 s, with a correct collective 9.4 s later -- no stall. What
        # that does not cover is an actor holding vLLM's whole group stack and
        # 57 GiB of weights, which is what this switch exists to find out.
        #
        # Keeping the switch on does NOT by itself keep weights resident: the
        # FFN resize path releases every role before spawn(), so a kept process
        # has already dropped its model and reloads it in initialize_roles().
        # Sparing the survivors that teardown is a separate change; this one
        # answers only whether a kept process can re-enter at all.
        if os.environ.get("VLLM_AFD_KEEP_FFN_ACTORS") == "1":
            return False
        return bool(current_platform.device_type == "npu" and len(self.actors) != size)

    def _spare_slots(self) -> int:
        """How many warm spares to keep, from ``VLLM_AFD_FFN_SPARE``. 0 = off.

        What this buys, measured: a grow spends 3.8 s on Ray scheduling the new
        actor and 25.2 s on its torch/vLLM import before it announces itself
        (queue 23, plog start 03:27:57.614 against an announce at 03:28:22,853).
        A spare has already paid both.

        What it costs, and it is NOT free: **a reserved card.** ``__init__``
        reads Ray's accelerator ids and sets ``ASCEND_RT_VISIBLE_DEVICES`` from
        its bundle at creation, and CANN reads that variable at *library load*,
        so warming an actor binds it to one specific card. There is no
        card-agnostic warm process that is handed a device later -- Ray cannot
        reschedule an actor onto another placement group, and an actor on a
        CPU-only bundle can never resolve a device at all. A spare therefore
        holds its bundle for as long as it lives. Not binding a device is not
        the same as not reserving it.

        Why keeping a SHRINK's leaving rank is the variant worth having: the
        card it holds is one the deployment just gave up, so in the shrunk
        state it is idle anyway, and a grow back to the previous size is the
        likeliest next operation from there. The cost lands where it is free.
        A grow past the previous high-water mark still pays the full term.

        Off by default, so every window measured so far stays reproducible, and
        requires VLLM_AFD_KEEP_FFN_ACTORS=1 for the same reason prespawn does:
        under the replace-all rule spawn() would kill what this kept.
        """
        if os.environ.get("VLLM_AFD_KEEP_FFN_ACTORS") != "1":
            return 0
        raw = os.environ.get("VLLM_AFD_FFN_SPARE", "0")
        try:
            return max(0, int(raw))
        except ValueError:
            return 0

    async def reserve(self, size: int, timeout: float | None = None) -> None:
        """Create the placement groups a resize to ``size`` still needs.

        ``timeout`` bounds each group's readiness. The device-capacity preflight
        can only see what Ray reports as *present*, not as *free*, so a device
        held by another job surfaces exactly here -- and if this call sits behind
        ``prepare()`` the schedulers are already paused and the 503 gate already
        raised, so an unsatisfiable request would end the deployment instead of
        being refused. Callers that have not torn anything down pass a deadline.
        With ``timeout`` the reservations made by this call are removed on
        failure; nothing leaks and the old topology is untouched.
        """
        import ray

        # Leftovers from a request that never reached spawn() are by definition
        # unconsumed, so drop them before reserving again -- otherwise a retry
        # after a refused or timed-out request would stack groups.
        for pg in self._reserved:
            with contextlib.suppress(Exception):
                ray.util.remove_placement_group(pg)
        self._reserved.clear()

        device_key, _ = _device_attribution()
        # Only the net increase: an NPU resize replaces the actor processes but
        # reuses their bundles, so requesting a full second set would stack the
        # old and new devices on top of the final size and refuse a resize that
        # fits (observed: 4Ax1F -> 4Ax2F on six NPUs demanded 7).
        # A warm spare already holds a bundle, so it covers part of the
        # increase; reserving for it too would demand a card the final size
        # does not need and could refuse a resize that fits.
        needed = max(0, size - len(self.actors) - len(self._spares))
        fresh: list[PlacementGroup] = []
        try:
            for _ in range(needed):
                pg = ray.util.placement_group(
                    [{device_key: 1, "CPU": 1}], strategy="STRICT_PACK"
                )
                fresh.append(pg)
                if timeout is None:
                    await pg.ready()
                else:
                    await asyncio.wait_for(pg.ready(), timeout)
        except BaseException as exc:
            for pg in fresh:
                with contextlib.suppress(Exception):
                    ray.util.remove_placement_group(pg)
            if isinstance(exc, TimeoutError):
                # A bounded wait that expired is a refusal, not a failure of a
                # running switch: the raw asyncio timeout carries no message and
                # the route would answer an empty 408. State what was attempted,
                # the deadline and that nothing was torn down.
                raise TimeoutError(
                    f"Cannot place the FFN ranks for a resize to {size}: no "
                    f"placement group became schedulable within {timeout}s. "
                    "Nothing was torn down and the deployment keeps serving."
                ) from exc
            raise
        self._reserved.extend(fresh)

    def _create_actors(
        self, size: int, reusable: list[PlacementGroup] | None = None
    ) -> None:
        """Append fresh actors until the set holds ``size``. Never kills.

        Bundles come first from ``reusable`` (slots a replaced actor has just
        vacated) and then from ``reserve()``'s reservations, so a resize never
        asks the cluster for old + new devices at once.
        """
        # A spare is already a warm process on the very card its bundle holds,
        # so it is strictly better than a fresh actor: no Ray scheduling, no
        # import, and no device attach. Consume spares before reserved bundles.
        reused = 0
        while self._spares and len(self.actors) < size:
            actor, pg = self._spares.pop(0)
            self.actors.append(actor)
            self.placement_groups.append(pg)
            reused += 1
        if reused:
            # Logged so a fast grow cannot be mistaken for this working: an arm
            # that shows no line here reused nothing, whatever its window says.
            logging.getLogger("vllm.afd_elastic_ffn").warning(
                "AFD spare: grow reused %d warm spare(s), skipping Ray spawn, "
                "import and device attach for each",
                reused,
            )

        import ray
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
        from vllm.ray.ray_env import get_env_vars_to_copy

        device_key, _ = _device_attribution()
        reusable = reusable if reusable is not None else []

        env_names = get_env_vars_to_copy(destination="AFD FFNActor")
        env = {name: os.environ[name] for name in env_names if name in os.environ}
        env["VLLM_ELASTIC_EP_SCALE_UP_LAUNCH"] = "0"
        # Ray maps num_gpus to the "GPU" resource only; non-CUDA accelerators
        # (Ray detects Ascend NPUs as "NPU") are requested through resources.
        # Same pattern as vllm.v1.executor.ray_executor.
        device_options: dict[str, object] = (
            {"num_gpus": 1}
            if device_key == "GPU"
            else {"num_gpus": 0, "resources": {device_key: 1}}
        )
        while len(self.actors) < size:
            if reusable:
                pg = reusable.pop(0)
            elif self._reserved:
                pg = self._reserved.pop(0)
            else:
                raise RuntimeError(
                    "FFN actor spawn has no placement group; call reserve() "
                    "for the net increase first"
                )
            self.placement_groups.append(pg)
            actor = (
                ray.remote(FFNActor)
                .options(
                    num_cpus=1,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pg, placement_group_bundle_index=0
                    ),
                    runtime_env={"env_vars": env},
                    **device_options,
                )
                .remote()
            )
            self.actors.append(actor)

    def prespawn(self, size: int) -> bool:
        """Start a grow's new actors *before* anything is torn down.

        A measured grow (4A1F -> 4A2F, survivors kept, 93.8 s) spends 7.9 s on
        Ray scheduling the new actor and a further 23.9 s on its torch and vLLM
        imports before it announces itself -- 31.8 s of the window, and the
        largest term left once the expert mover replaces the weight read. None
        of it needs the old topology to be gone: ``FFNActor.__init__`` only
        reads Ray's accelerator ids and sets ``executor`` to None, and
        ``initialize_role`` is what calls ``init_device``, so an actor created
        here is a warm Python process holding a bundle ``reserve()`` already
        secured. Starting it while the deployment still serves takes the import
        off the critical path.

        Returns whether anything was created, and is a no-op unless all of:

        * ``VLLM_AFD_WARM_FFN_STANDBY=1`` -- off by default, so the measured
          window above stays reproducible.
        * survivors are kept. With the replace-all rule in force every actor is
          fresh anyway and ``spawn()`` would kill the ones created here.
        * the resize grows the pool. This call never kills, so a shrink has no
          newcomer to warm, and killing early would deny a leaving rank its
          ``release_role``.
        * ``VLLM_AFD_FRESH_FFN_ROOT`` is not set. That switch rotates the fresh
          actors to the front of the list and keys on how many ``spawn()``
          found already present, which prespawning would silently defeat.

        Safe to call before ``release_roles()``: ``release_role`` does nothing
        on an actor whose ``executor`` is None, which is what these have.
        """
        if os.environ.get("VLLM_AFD_WARM_FFN_STANDBY") != "1":
            return False
        if os.environ.get("VLLM_AFD_FRESH_FFN_ROOT") == "1":
            return False
        if self._replaces_all(size) or size <= len(self.actors):
            return False

        logger = logging.getLogger("vllm.afd_elastic_ffn")
        before = len(self.actors)
        adding = size - before
        self._create_actors(size)
        # Fire and forget. Awaiting here would serialise the import into the
        # control path and buy nothing; the whole point is that it runs while
        # the old topology drains. Ray keeps an actor's calls in order, so the
        # later initialize_role cannot overtake the warm-up.
        for actor in self.actors[before:]:
            actor.prewarm.remote()
        logger.warning(
            "AFD prespawn: %d FFN actor(s) started warm, before teardown", adding
        )
        return True

    async def spawn(self, size: int) -> None:
        """Bring the actor set to ``size``, consuming reserved groups.

        Actors replaced on NPU are killed, but their placement bundles are kept
        and reused for the fresh processes: the process must change (HCCL), the
        device slot does not. Releasing those bundles and reserving a full
        second set would demand old + new devices at once, which refuses a
        resize whose final size fits the host.
        """
        import ray

        reusable: list[PlacementGroup] = []
        while self._replaces_all(size) and self.actors:
            ray.kill(self.actors.pop())
            reusable.append(self.placement_groups.pop())
        while len(self.actors) > size:
            actor = self.actors.pop()
            pg = self.placement_groups.pop()
            # Keep the leaving rank as a warm spare rather than killing it. It
            # has already been through release_role (release_roles runs over
            # the pre-resize set, before this), so its executor is None and,
            # with cb3169a2, its Ascend model-parallel globals are reset -- the
            # state that made a kept process deadlock on re-entry.
            if len(self._spares) < self._spare_slots():
                self._spares.append((actor, pg))
                logging.getLogger("vllm.afd_elastic_ffn").warning(
                    "AFD spare: keeping the leaving FFN rank warm on the card "
                    "it vacated (%d held); that card stays reserved",
                    len(self._spares),
                )
                continue
            ray.kill(actor)
            reusable.append(pg)

        kept = len(self.actors)

        self._create_actors(size, reusable)

        # A grow that keeps survivors fails at the HCCL rendezvous: rank 1, the
        # fresh process, reports that no rank can connect to the root node
        # (hcclCommInitRootInfoConfig, parameter error, EI0015, unconnected
        # ranks "[1,]"). Rank order decides who the root is -- initialize_roles
        # assigns data_parallel_rank by position in this list, and spawn()
        # appends, so a survivor is always rank 0 and so always the root.
        #
        # Two experiments narrowed the cause to the kept process rather than to
        # HCCL: a bare process rejoins a differently-sized group in 9.4 s, and
        # it still does after creating and destroying four process groups first,
        # so communicator history is not it. What is left is state the kept
        # process holds on the device.
        #
        # VLLM_AFD_FRESH_FFN_ROOT=1 puts the fresh actors first, making one of
        # them rank 0 and the rendezvous root, so the connecting side is the
        # survivor rather than the newcomer. If the grow then succeeds, the
        # blocker is a kept rank being the root and the fix is this ordering.
        # Only meaningful together with VLLM_AFD_KEEP_FFN_ACTORS=1, since
        # otherwise every actor here is already fresh.
        if (
            os.environ.get("VLLM_AFD_FRESH_FFN_ROOT") == "1"
            and kept
            and len(self.actors) > kept
        ):
            self.actors = self.actors[kept:] + self.actors[:kept]
            # The bundles are appended in step with the actors, so they have to
            # move with them or a rank would be configured for another's device.
            self.placement_groups = (
                self.placement_groups[kept:] + self.placement_groups[:kept]
            )

        # Surplus bundles from a shrink, or from a replace-all that kept more
        # than the new set needs: release them so the devices return to the
        # cluster instead of leaking behind the manager.
        for pg in reusable:
            ray.util.remove_placement_group(pg)

    def release_reservations(self) -> None:
        """Drop bundles reserved for a resize that never reached spawn().

        A drain timeout or a pre-switch failure leaves them holding NPU and CPU
        resources that a later Attention scale-up cannot use, so the reversible
        exit path calls this before releasing the resize lock. The next
        reserve() would clear them too; releasing here closes the window.
        """
        import ray

        for pg in self._reserved:
            with contextlib.suppress(Exception):
                ray.util.remove_placement_group(pg)
        self._reserved.clear()

    async def resize_actors(self, size: int, timeout: float | None = None) -> None:
        await self.reserve(size, timeout)
        await self.spawn(size)

    async def rendezvous(self) -> tuple[str, list[int]]:
        return await self.actors[0].rendezvous.remote()

    async def initialize_roles(
        self, topology: ElasticTopology, afd: AFDConfig, role_port: int
    ) -> None:
        from vllm.platforms import current_platform

        from afd_plugin.validation import NPU_FFN_WORKER_FQCN

        worker_cls = (
            NPU_FFN_WORKER_FQCN
            if current_platform.device_type == "npu"
            else "afd_plugin.v1.worker.AFDFFNWorker"
        )
        configs = []
        for rank in range(topology.ffn_dp):
            config = copy.deepcopy(self.startup_config)
            set_afd_config(config, afd)
            parallel = config.parallel_config
            parallel.enable_elastic_ep = False
            parallel.enable_eplb = False
            parallel.data_parallel_size = topology.ffn_dp
            parallel.data_parallel_size_local = 1
            parallel.data_parallel_rank = parallel.data_parallel_index = rank
            parallel.data_parallel_rank_local = 0
            parallel.tensor_parallel_size = topology.ffn_tp
            parallel.world_size = topology.ffn_tp
            parallel.data_parallel_master_ip = afd.host
            parallel.data_parallel_master_port = role_port
            parallel._data_parallel_master_port_list = [role_port]
            parallel._coord_store_port = None
            parallel.placement_group = None
            parallel.assigned_physical_gpu_ids = None
            parallel.worker_cls = worker_cls
            parallel.distributed_executor_backend = "uni"
            configs.append(config)
        # Submit every rank before awaiting any collective initialization.
        await asyncio.gather(
            *(
                actor.initialize_role.remote(cfg)
                for actor, cfg in zip(self.actors, configs, strict=True)
            )
        )

    async def collective_rpc(self, method: str, args: tuple = ()) -> None:
        await asyncio.gather(
            *(actor.collective_rpc.remote(method, args) for actor in self.actors)
        )

    async def release_roles(self) -> None:
        await asyncio.gather(*(actor.release_role.remote() for actor in self.actors))

    def shutdown(self) -> None:
        """Force-stop owned actors on process teardown, including blocked recv.

        Normal resizes use STOP/join and release_roles. Shutdown may follow an
        A-side crash, so it must not rely on another A control message arriving.
        """
        # This also runs from the weakref finalizer while the interpreter is
        # shutting down (AsyncLLM.__del__ -> shutdown), where the import
        # machinery is already gone and `import ray` raises
        # "ImportError: sys.meta_path is None". Nothing can be reaped there:
        # the process is exiting and Ray removes non-detached actors with it.
        if sys.is_finalizing():
            return

        import ray

        for actor in self.actors:
            ray.kill(actor)
        self.actors.clear()
        # Spares are owned here too: they are live processes holding bundles,
        # so leaving them out would leak a card on every teardown.
        for actor, _ in self._spares:
            ray.kill(actor)
        for pg in [
            *self.placement_groups,
            *self._reserved,
            *(pg for _, pg in self._spares),
        ]:
            ray.util.remove_placement_group(pg)
        self.placement_groups.clear()
        self._reserved.clear()
        self._spares.clear()
