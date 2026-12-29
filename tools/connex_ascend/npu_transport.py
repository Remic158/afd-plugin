# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Ascend data planes for ConneX's one-sided transport surface.

ConneX (github.com/HeterInfra/connex) moves tensors with *one-sided reads*:
the owner registers memory once and a peer pulls byte ranges out of it with
no participation from the owner (``connex-rs``: UCX RDMA, GPUDirect on
NVIDIA). ConneX's expert mover, PD transfer and RL weight sync are all built
on that surface:

    register(tensor) -> base address
    read(url, remote_addr, dst, dst_off, length, timeout_ms)
    read_batch(url, [(remote_addr, dst_off, length)], dst, timeout_ms)
    read_many(url, [(dst, ops)], timeout_ms)

Ascend has no such transport available to us, so this module implements the
same surface two ways and makes the semantic difference explicit:

``NPUPeerTransport``
    One process that holds several NPUs. A read is an ``aclrtMemcpy`` device
    to device over HCCS (``dst.copy_(src)`` between two ``npu:k`` tensors).
    Genuinely one-sided -- no code runs on the owner -- but only inside one
    process, so it cannot stand in for a transport between ranks.

``HCCLReadTransport``
    Separate processes. HCCL offers no remote memory access, so a "read" is
    an RPC: the reader asks the owner over ZeroMQ for a byte range, and the
    owner's service thread answers with ``dist.send`` on a point-to-point
    HCCL group while the reader posts the matching ``dist.recv``. The bytes
    move over the same fabric, but the owner must be alive, responsive and
    cooperating -- which is exactly the property ConneX's one-sided design
    exists to avoid. See README.md ("What does not port").

Both report ``stats`` so a caller can turn a move into bandwidth.
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict

import torch

# ConneX raises this type from a transport; import it when ConneX is
# installed so callers can catch one exception type either way.
try:  # pragma: no cover - exercised on the box, not in unit tests
    from connex.rl.transport import TransferError
except ImportError:  # pragma: no cover
    class TransferError(RuntimeError):
        pass


CONTROL_TIMEOUT_MS = 30_000
_READ_TAG = 0

# "npu" in every real run. A CPU dry run of the same code paths sets
# CONNEX_NPU_DEVICE_TYPE=cpu, where there is no stream to drain.
DEVICE_TYPE = os.environ.get("CONNEX_NPU_DEVICE_TYPE", "npu")
# The collective backend that carries an emulated read. "hccl" in every real
# run; a CPU dry run uses "gloo".
PG_BACKEND = os.environ.get("CONNEX_NPU_PG_BACKEND", "hccl")


def _npu() -> object:
    """``torch.npu`` once torch_npu is imported (it registers the backend)."""
    import torch_npu  # noqa: F401  (import registers torch.npu)

    return torch.npu


def _sync(device: torch.device) -> None:
    """Drain ``device``'s current stream (a no-op off-device)."""
    if device.type == "npu":
        _npu().current_stream(device).synchronize()


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    """Flat uint8 view of a contiguous tensor (shares storage)."""
    if not t.is_contiguous():
        raise ValueError("a registered tensor must be contiguous")
    flat = t.view(-1)
    return flat if t.dtype == torch.uint8 else flat.view(torch.uint8)


class _Registry:
    """Registered byte ranges of one owner: base address -> uint8 view."""

    def __init__(self) -> None:
        self.regions: dict[int, torch.Tensor] = {}

    def register(self, tensor: torch.Tensor) -> int:
        view = _as_bytes(tensor)
        self.regions[view.data_ptr()] = view
        return view.data_ptr()

    def unregister(self, tensor: torch.Tensor) -> None:
        self.regions.pop(_as_bytes(tensor).data_ptr(), None)

    def slice(self, addr: int, length: int) -> torch.Tensor:
        """The registered bytes at ``[addr, addr + length)``."""
        for base, view in self.regions.items():
            if base <= addr and addr + length <= base + view.numel():
                off = addr - base
                return view[off : off + length]
        raise TransferError(f"address range {addr:#x}+{length} is not registered")


class NPUPeerTransport:
    """One-sided reads between NPUs of one process (HCCS device to device).

    ``url`` identifies this owner inside the process, like ConneX's
    ``LocalTransport``; peers are other instances in the same process.
    """

    _owners: dict[str, "NPUPeerTransport"] = {}
    _lock = threading.Lock()

    def __init__(self, name: str | None = None, device: int | str | None = None):
        self.device = torch.device(
            f"{DEVICE_TYPE}:{device}" if isinstance(device, int) else (device or DEVICE_TYPE)
        )
        self.url = f"npu://{name if name else format(id(self), 'x')}"
        self.reg = _Registry()
        self.stats: dict[str, float] = defaultdict(float)
        self.dead = False
        with NPUPeerTransport._lock:
            NPUPeerTransport._owners[self.url] = self

    # -- owner side ---------------------------------------------------------
    def register(self, tensor: torch.Tensor) -> int:
        return self.reg.register(tensor)

    def unregister(self, tensor: torch.Tensor) -> None:
        self.reg.unregister(tensor)

    def kill(self) -> None:
        """Simulate the owner's death: further reads fail (ConneX contract)."""
        self.dead = True

    def close(self) -> None:
        with NPUPeerTransport._lock:
            NPUPeerTransport._owners.pop(self.url, None)

    # -- reader side --------------------------------------------------------
    def _peer(self, url: str) -> "NPUPeerTransport":
        with NPUPeerTransport._lock:
            peer = NPUPeerTransport._owners.get(url)
        if peer is None or peer.dead:
            raise TransferError(f"peer {url} unreachable")
        return peer

    def read(self, remote_url, remote_addr, dst, dst_off, length, timeout_ms=None):
        self.read_batch(remote_url, [(remote_addr, dst_off, length)], dst, timeout_ms)

    def read_batch(self, remote_url, ops, dst, timeout_ms=None):
        peer = self._peer(remote_url)
        out = _as_bytes(dst)
        t0 = time.perf_counter()
        for remote_addr, dst_off, length in ops:
            src = peer.reg.slice(remote_addr, length)
            out[dst_off : dst_off + length].copy_(src, non_blocking=True)
        # A device-to-device copy is asynchronous on this device's stream and
        # ordered on the *source* device's stream as well; both must drain
        # before the caller may treat the read as complete.
        _sync(self.device)
        if peer.device != self.device:
            _sync(peer.device)
        self.stats["seconds"] += time.perf_counter() - t0
        self.stats["bytes"] += sum(o[2] for o in ops)
        self.stats["reads"] += len(ops)

    def read_many(self, remote_url, batches, timeout_ms=None):
        for dst, ops in batches:
            self.read_batch(remote_url, ops, dst, timeout_ms)


class HCCLReadTransport:
    """ConneX's read surface between processes, served by HCCL send/recv.

    Creating a process group is itself collective, so every pair group is
    built up front by :meth:`init_groups`, which every rank calls from its
    main thread before any serving starts. Building one on demand inside the
    owner's service thread deadlocks: the owner's main thread is not in that
    collective (observed in a CPU dry run -- the reader's control RPC simply
    times out).

    ``control_addrs``: rank -> the ZeroMQ address that rank binds for read
    requests. ``serve()`` starts the owner's service thread.
    """

    def __init__(self, rank: int, world_size: int, control_addrs: dict[int, str],
                 device: int | None = None, timeout_ms: int = CONTROL_TIMEOUT_MS):
        import zmq

        self.rank = rank
        self.world_size = world_size
        self.control_addrs = dict(control_addrs)
        self.device = torch.device(f"{DEVICE_TYPE}:{device if device is not None else rank}")
        self.url = control_addrs[rank]
        self.timeout_ms = timeout_ms
        self.reg = _Registry()
        self.stats: dict[str, float] = defaultdict(float)
        self._zmq = zmq
        self._ctx = zmq.Context.instance()
        self._rep: object | None = None
        self._req: dict[str, object] = {}
        self._groups: dict[tuple[int, int], object] = {}
        self._serving = threading.Event()
        self.finished = threading.Event()   # a reader said it is done
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- groups -------------------------------------------------------------
    def init_groups(self) -> None:
        """Build one group per rank pair. Collective: every rank calls it."""
        import torch.distributed as dist

        for a in range(self.world_size):
            for b in range(a + 1, self.world_size):
                self._groups[(a, b)] = dist.new_group(ranks=[a, b], backend=PG_BACKEND)

    def _pair(self, a: int, b: int):
        """The group carrying reads between ``a`` and ``b``."""
        group = self._groups.get((min(a, b), max(a, b)))
        if group is None:
            raise TransferError(
                f"no process group for ranks {a} and {b}: call init_groups() "
                "on every rank before reading"
            )
        return group

    # -- owner side ---------------------------------------------------------
    def register(self, tensor: torch.Tensor) -> int:
        return self.reg.register(tensor)

    def unregister(self, tensor: torch.Tensor) -> None:
        self.reg.unregister(tensor)

    def serve(self) -> None:
        """Answer read requests until ``close()``."""
        if self._thread is not None:
            return
        self._rep = self._ctx.socket(self._zmq.REP)
        self._rep.bind(self.url)
        self._thread = threading.Thread(target=self._serve_loop, daemon=True,
                                        name=f"connex-npu-serve-{self.rank}")
        self._thread.start()
        self._serving.set()

    def _serve_loop(self) -> None:
        import msgpack
        import torch.distributed as dist

        if self.device.type == "npu":
            # HCCL resolves the device from the calling thread's context.
            _npu().set_device(self.device)
        poller = self._zmq.Poller()
        poller.register(self._rep, self._zmq.POLLIN)
        while not self._stop.is_set():
            if not poller.poll(200):
                continue
            req = msgpack.unpackb(self._rep.recv(), raw=False)
            if req.get("fin"):
                self._rep.send(msgpack.packb({"ok": True}, use_bin_type=True))
                self.finished.set()
                continue
            try:
                reader = int(req["reader"])
                ops = req["ops"]
                group = self._pair(self.rank, reader)
                self._rep.send(msgpack.packb({"ok": True}, use_bin_type=True))
                for remote_addr, _dst_off, length in ops:
                    src = self.reg.slice(int(remote_addr), int(length))
                    dist.send(src, dst=reader, group=group, tag=_READ_TAG)
                _sync(self.device)
            except Exception as exc:  # noqa: BLE001  (answer, never die)
                self._rep.send(msgpack.packb({"ok": False, "error": repr(exc)},
                                             use_bin_type=True))

    # -- reader side --------------------------------------------------------
    def _control(self, url: str):
        sock = self._req.get(url)
        if sock is None:
            sock = self._ctx.socket(self._zmq.REQ)
            sock.setsockopt(self._zmq.LINGER, 0)
            sock.setsockopt(self._zmq.RCVTIMEO, self.timeout_ms)
            sock.setsockopt(self._zmq.SNDTIMEO, self.timeout_ms)
            sock.connect(url)
            self._req[url] = sock
        return sock

    def _owner_rank(self, url: str) -> int:
        for rank, addr in self.control_addrs.items():
            if addr == url:
                return rank
        raise TransferError(f"no rank advertises {url}")

    def read(self, remote_url, remote_addr, dst, dst_off, length, timeout_ms=None):
        self.read_batch(remote_url, [(remote_addr, dst_off, length)], dst, timeout_ms)

    def read_batch(self, remote_url, ops, dst, timeout_ms=None):
        import msgpack
        import torch.distributed as dist

        ops = list(ops)
        if not ops:
            return
        owner = self._owner_rank(remote_url)
        out = _as_bytes(dst)
        t0 = time.perf_counter()
        sock = self._control(remote_url)
        try:
            sock.send(msgpack.packb({"reader": self.rank, "ops": ops}, use_bin_type=True))
            ack = msgpack.unpackb(sock.recv(), raw=False)
        except Exception as exc:  # noqa: BLE001  (a dead owner never answers)
            self._req.pop(remote_url, None)
            raise TransferError(f"{remote_url}: control RPC failed: {exc!r}") from exc
        if not ack.get("ok"):
            raise TransferError(f"{remote_url}: {ack.get('error')}")
        group = self._pair(owner, self.rank)
        for _remote_addr, dst_off, length in ops:
            dist.recv(out[dst_off : dst_off + length], src=owner, group=group, tag=_READ_TAG)
        _sync(self.device)
        self.stats["seconds"] += time.perf_counter() - t0
        self.stats["bytes"] += sum(o[2] for o in ops)
        self.stats["reads"] += len(ops)

    def read_many(self, remote_url, batches, timeout_ms=None):
        for dst, ops in batches:
            self.read_batch(remote_url, ops, dst, timeout_ms)

    def tell_finished(self, remote_url: str) -> None:
        """Let an owner's service loop return; it holds no collective."""
        import msgpack

        sock = self._control(remote_url)
        sock.send(msgpack.packb({"reader": self.rank, "fin": True}, use_bin_type=True))
        msgpack.unpackb(sock.recv(), raw=False)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        for sock in self._req.values():
            sock.close(0)
        self._req.clear()
        if self._rep is not None:
            self._rep.close(0)
            self._rep = None


def make_transport(kind: str | None = None, **kwargs):
    """``npu-peer`` (one process, HCCS) or ``hccl`` (between processes)."""
    kind = kind or os.environ.get("CONNEX_NPU_TRANSPORT", "npu-peer")
    if kind == "npu-peer":
        return NPUPeerTransport(name=kwargs.get("name"), device=kwargs.get("device"))
    if kind == "hccl":
        return HCCLReadTransport(
            rank=kwargs["rank"], world_size=kwargs["world_size"],
            control_addrs=kwargs["control_addrs"], device=kwargs.get("device"),
        )
    raise ValueError(f"unknown Ascend ConneX transport {kind!r}")


__all__ = ["HCCLReadTransport", "NPUPeerTransport", "TransferError", "make_transport"]
