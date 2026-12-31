# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Own one local vLLM process group, leaving other jobs alone."""

import json
import os
import re
import signal
import socket
import subprocess
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.request import urlopen

URL = "http://127.0.0.1:8000"
MODEL = "/data/models/Qwen3-30B-A3B"
ROOT = Path("/data/afd032")


def command(c):
    afd = dict(
        role="attention",
        connector="MC2AFDConnector",
        host="127.0.0.1",
        port=6239,
        num_attention_ranks=c.a,
        num_ffn_ranks=c.f,
        compute_gate_on_attention=False,
        connector_extra_config={"hccl_buffer_size": 2048, "quant_mode": 0},
    )
    return [
        str(ROOT / "venv/bin/vllm"),
        "serve",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--served-model-name",
        "qwen3-moe",
        "--trust-remote-code",
        "--enforce-eager",
        "--enable-prefix-caching" if c.cache else "--no-enable-prefix-caching",
        "--data-parallel-size",
        str(c.a),
        "--tensor-parallel-size",
        "1",
        "--enable-expert-parallel",
        "--data-parallel-backend",
        "ray",
        "--distributed-executor-backend",
        "uni",
        "--enable-elastic-ep",
        "--elastic-ep-max-dp-size",
        str(c.boot[-1]),
        "--worker-cls",
        "afd_plugin.v1.worker.npu.AFDNPUAttentionWorker",
        "--kv-cache-memory-bytes",
        "17179869184",
        "--max-num-batched-tokens",
        "256",
        "--max-num-seqs",
        "128",
        "--max-model-len",
        "3072" if c.study in ("sized", "azure") else "2048",
        "--gpu-memory-utilization",
        "0.85",
        "--additional-config",
        json.dumps({"afd": afd}),
    ]


def parse_metrics(text):
    totals = {}
    for line in text.splitlines():
        match = re.match(
            r"vllm:(prefix_cache_hits|prefix_cache_queries|num_requests_running|"
            r"num_requests_waiting)(?:_total)?(?:\{.*\})?\s+([0-9.eE+-]+)",
            line,
        )
        if match:
            name, value = match.groups()
            totals[name] = totals.get(name, 0) + float(value)
    required = {
        "prefix_cache_hits",
        "prefix_cache_queries",
        "num_requests_running",
        "num_requests_waiting",
    }
    if not required <= totals.keys():
        raise RuntimeError(f"Missing metrics: {required - totals.keys()}")
    return totals


def snapshot():
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        with urlopen(URL + "/metrics", timeout=10) as r:
            stats = parse_metrics(r.read().decode())
        if stats["num_requests_running"] + stats["num_requests_waiting"] == 0:
            return stats
        time.sleep(2)
    raise RuntimeError("Queue did not drain")


def cache_config(log, expected):
    flags = set(re.findall(r"enable_prefix_caching=(True|False)", log))
    if flags != {str(expected)}:
        raise RuntimeError(f"Expected prefix caching {expected}, observed {flags}")


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_AFD_")}
    # Preserve the original eager ladder's two different buffer settings.
    env.update(
        ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        VLLM_PLUGINS="ascend,afd,afd_elastic",
        VLLM_USE_V2_MODEL_RUNNER="1",
        HCCL_BUFFSIZE="512",
        PYTHONUNBUFFERED="1",
    )
    return env


@contextmanager
def server(c, log):
    for port in (8000, 6239):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    if os.environ.get("RAY_ADDRESS"):
        raise RuntimeError("Use a dedicated box without an external Ray cluster")
    args = command(c)
    print("Booting", c.boot, log, flush=True)
    with log.open("xb") as out:
        out.write((json.dumps(args) + "\n").encode())
        out.flush()
        process = subprocess.Popen(
            args,
            cwd=ROOT / "afd-plugin",
            env=environment(),
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 1000
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Startup failed, see {log}")
                try:
                    with urlopen(URL + "/health", timeout=4) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(5)
            else:
                raise RuntimeError(f"Startup timed out, see {log}")
            cache_config(log.read_text(errors="replace"), c.cache)
            snapshot()
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=15)
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            time.sleep(20)
