"""A trace may carry per-request sizes, not just arrival times.

Replaying a real trace's *timing* while sending a fixed synthetic request size
throws away the dimension the simulator says dominates real-world TTFT: every
hardware number in this project up to 2026-12-30 was taken at 128/32 tokens,
including the BurstGPT replay, which used the trace's timing and its own sizes.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType


def _load_replay():
    """Load replay.py with aiohttp stubbed: the trace parsing needs no network."""
    if "aiohttp" not in sys.modules:
        sys.modules["aiohttp"] = ModuleType("aiohttp")
    spec = importlib.util.spec_from_file_location(
        "afd_bench_replay",
        Path(__file__).resolve().parents[3] / "bench" / "replay.py",
    )
    module = importlib.util.module_from_spec(spec)
    # Register before exec: @dataclass resolves its class's module through
    # sys.modules, and fails on None if the module is not there yet.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


replay = _load_replay()


def _write(tmp_path, lines):
    path = tmp_path / "trace.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_bare_numbers_still_load_and_carry_no_sizes(tmp_path):
    """The old format must keep working -- every trace so far is this shape."""
    got = replay.load_arrivals(_write(tmp_path, ["0.0", "1.5", "2.25"]), 10.0)
    assert [a.t for a in got] == [0.0, 1.5, 2.25]
    assert all(a.prompt_tokens is None and a.output_tokens is None for a in got)


def test_jsonl_sizes_are_read(tmp_path):
    line = json.dumps({"arrival": 0.5, "prompt_tokens": 1020, "output_tokens": 64})
    (one,) = replay.load_arrivals(_write(tmp_path, [line]), 10.0)
    assert (one.t, one.prompt_tokens, one.output_tokens) == (0.5, 1020, 64)


def test_burstgpt_and_azure_field_names_are_accepted(tmp_path):
    """Those traces call them input_tokens / completion_tokens."""
    line = json.dumps({"arrival": 1.0, "input_tokens": 777, "completion_tokens": 33})
    (one,) = replay.load_arrivals(_write(tmp_path, [line]), 10.0)
    assert (one.prompt_tokens, one.output_tokens) == (777, 33)


def test_sorting_keeps_each_size_with_its_own_arrival(tmp_path):
    """Sorting by time must not detach a request from its length."""
    lines = [
        json.dumps({"arrival": 2.0, "prompt_tokens": 200}),
        json.dumps({"arrival": 1.0, "prompt_tokens": 100}),
    ]
    got = replay.load_arrivals(_write(tmp_path, lines), 10.0)
    assert [(a.t, a.prompt_tokens) for a in got] == [(1.0, 100), (2.0, 200)]


def test_arrivals_past_the_duration_are_dropped(tmp_path):
    got = replay.load_arrivals(_write(tmp_path, ["1.0", "5.0", "99.0"]), 10.0)
    assert [a.t for a in got] == [1.0, 5.0]


def test_a_mixed_trace_leaves_unsized_requests_to_the_flags(tmp_path):
    lines = ["0.1", json.dumps({"arrival": 0.2, "prompt_tokens": 512})]
    sized = [
        a
        for a in replay.load_arrivals(_write(tmp_path, lines), 10.0)
        if a.prompt_tokens is not None
    ]
    assert len(sized) == 1


def test_poisson_arrivals_carry_no_sizes():
    got = replay.poisson_arrivals(10.0, 1.0, seed=7)
    assert got and all(a.prompt_tokens is None for a in got)


def test_median_reports_none_for_an_unsized_trace():
    assert replay._median([]) is None
    assert replay._median([5, 1, 3]) == 3


def test_one_request_accepts_a_per_request_output_length():
    """Plumbing guard: without this parameter the trace's output length cannot
    reach the request body at all, however well the trace parses."""
    import inspect

    params = inspect.signature(replay.one_request).parameters
    assert "max_tokens" in params
    assert params["max_tokens"].default is None
