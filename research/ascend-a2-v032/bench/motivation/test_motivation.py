# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Offline tests, including a real replay against a local streaming stub."""

import csv
import json
import subprocess
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import run
from matrix import Case, cases, workload
from results import report, score
from service import cache_config, command, parse_metrics

COUNTERS = {"prefix_cache_hits": 0, "prefix_cache_queries": 0}


def test_counter_guards():
    data = parse_metrics("""# HELP example
vllm:prefix_cache_queries_total{engine="0"} 2e3
vllm:prefix_cache_hits_total{engine="0"} 10
vllm:prefix_cache_hits_total{engine="1"} 9
vllm:prefix_cache_hits_created 125
vllm:num_requests_running 0
vllm:num_requests_waiting 0""")
    assert data["prefix_cache_hits"] == 19
    assert data["prefix_cache_queries"] == 2000
    with pytest.raises(RuntimeError):
        parse_metrics("vllm:num_requests_waiting 0")
    with pytest.raises(RuntimeError):
        cache_config("enable_prefix_caching=True", False)
    with pytest.raises(RuntimeError):
        cache_config("", False)
    cache_config("enable_prefix_caching=False,", False)


@pytest.mark.parametrize(
    "study", ["smoke", "cache", "m1", "m2", "m3", "m4", "azure", "sized"]
)
def test_schedules(study, tmp_path):
    for name in ("real", "poisson"):
        (tmp_path / f"hw_confirm_{name}_timing.txt").write_text("1\n2\n2\n5\n")
    for name in ("real_timing", "azure_busiest_2min"):
        (tmp_path / f"hw_confirm_{name}_sized.jsonl").write_text(
            "".join(
                json.dumps(
                    {"arrival": i, "prompt_tokens": 100 + i, "output_tokens": 32}
                )
                + "\n"
                for i in range(4)
            )
        )
    args = run.options([study, "--traffic", str(tmp_path), "--seeds", "7"])
    matrix = list(cases(args))
    assert len({c.name for c in matrix}) == len(matrix)
    groups = {}
    for c in matrix:
        rows, duration = workload(c, args)
        assert (
            rows
            and sorted(rows, key=lambda r: r[0]) == rows
            and 0 <= rows[0][0] <= rows[-1][0] < duration
        )
        assert ("--no-enable-prefix-caching" in command(c)) == (not c.cache)
        assert not c.cache or study == "cache"
        key = c.rate, c.prompt, c.output
        pair = (c.prompt_seed, [(p, o) for _, p, o in rows])
        assert groups.setdefault(key, pair) == pair
        if study == "m2":
            assert len(rows) / duration == pytest.approx(c.rate)
        if study == "m4":
            assert workload(matrix[0], args) == (rows, duration)
    if study == "cache":
        assert [c.cache for c in matrix] == [False, False, True, True]


def test_replay_and_summary(tmp_path):
    class Stub(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b"vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
            )

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            chunk = b'data: {"choices":[{"text":"x"}]}\n\n'
            self.wfile.write(chunk * body["max_tokens"])
            self.wfile.write(
                b'data: {"choices":[],"usage":'
                b'{"prompt_tokens":135,"completion_tokens":32}}\n\n'
            )
            self.wfile.write(b"data: [DONE]\n\n")

    c = Case("m1", 7, 4, 1, "poisson", 10)
    folder = tmp_path / c.name
    folder.mkdir()
    path = folder / "records.jsonl"
    trace = folder / "times"
    trace.write_text("0.01\n0.11\n")
    with ThreadingHTTPServer(("127.0.0.1", 0), Stub) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(run.BENCH / "replay.py"),
                    "--model",
                    "stub",
                    "--endpoint",
                    f"http://127.0.0.1:{http.server_port}",
                    "--trace",
                    str(trace),
                    "--out",
                    str(path),
                    "--system",
                    "afd",
                    "--require-drain",
                    "--prepare-prompts",
                    "--output-tokens",
                    "32",
                    "--prompt-seed",
                    "19",
                    "--slo-tpot",
                    "0.4",
                ],
                check=True,
                timeout=15,
            )
        finally:
            http.shutdown()
    rows = [(0.01, 128, 32), (0.11, 128, 32)]
    r = score(path, c, rows, 0.2, COUNTERS, COUNTERS)
    assert r["good"] == 2 and r["good_per_card_second"] == 2
    assert r["goodput_per_card"] == r["goodput_rps"] / 5
    run.write_json(folder / "result.json", r)
    report(tmp_path)
    with (tmp_path / "capacity.csv").open() as f:
        assert next(csv.DictReader(f))["highest_pass"] == "10"
    for other, counters in [
        (c, dict(prefix_cache_hits=1, prefix_cache_queries=2)),
        (replace(c, cache=True, kind="repeat"), COUNTERS),
        (replace(c, kind="elastic"), COUNTERS),
    ]:
        with pytest.raises(ValueError):
            score(path, other, rows, 0.2, COUNTERS, counters)
    with pytest.raises(ValueError):
        score(path, c, rows[:1], 0.2, COUNTERS, COUNTERS)


def test_resize_accounting(tmp_path):
    case = Case("m4", 7, 4, 1, "elastic")
    rows = [(1, 128, 32), (150, 128, 32), (400, 128, 32)]
    records = [
        dict(
            type="run",
            trace={"requests": 3},
            drain_before_run={"drained": True},
            slo={"ttft_s": 1.5, "tpot_s": 0.4},
        )
    ]
    for i, (t, _, _) in enumerate(rows):
        ok = i != 1
        records.append(
            dict(
                type="request",
                id=f"r{i:06d}",
                t_arrival=t,
                t_sent=t,
                t_first_token=t + 0.2 if ok else None,
                t_last_token=t + 3.3 if ok else None,
                token_times=[t + 0.2 + j / 10 for j in range(32)] if ok else [],
                prompt_tokens=135,
                output_tokens=32 if ok else 0,
                status="ok" if ok else "refused",
                http_status=200 if ok else 503,
            )
        )
    for t, size in [(120, 6), (300, 4)]:
        for name, delta in [("scale_begin", 0), ("scale_end", 40)]:
            records.append(
                dict(
                    type="event",
                    name=name,
                    role="attention",
                    to_size=size,
                    t=t + delta,
                    http_status=200,
                )
            )
    path = tmp_path / "cycle.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in records))
    s = score(path, case, rows, 480, COUNTERS, COUNTERS)
    assert s["card_seconds"] == 480 * 5 + 220 * 2
    assert s["good"] == 2 and s["refused"] == 1 and s["phase1_good"] == 0
    assert s["attainment"] == pytest.approx(2 / 3)
    assert s["goodput_per_card"] is None
