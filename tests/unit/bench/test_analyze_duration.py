"""The denominator behind every reported req/s.

A trace-driven run records the nominal duration the client was configured
with, not the span of the trace file it replayed. Dividing by the nominal
figure reported 15.053 req/s for four runs that each offered ~34 req/s over
~132 s -- identical to three decimals across two topologies and two arrival
shapes, which is the tell. These tests pin the denominator to the data.
"""

import importlib.util
import json
import math
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "afd_bench_analyze",
    Path(__file__).resolve().parents[3] / "bench" / "analyze.py",
)
analyze = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analyze)


def _write_run(tmp_path, nominal, span, count=10, ttft=0.1):
    """A run of `count` requests spread over `span` seconds."""
    path = tmp_path / "run.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "run",
                    "run_id": "t",
                    "trace": {"duration_s": nominal},
                    "slo": {"ttft_s": 1.5, "tpot_s": 0.4},
                }
            )
            + "\n"
        )
        for i in range(count):
            t = i * span / (count - 1)
            fh.write(
                json.dumps(
                    {
                        "type": "request",
                        "status": "ok",
                        "t_arrival": t,
                        "t_sent": t,
                        "t_first_token": t + ttft,
                        "t_last_token": t + ttft + 0.3,
                        "output_tokens": 4,
                        "token_times": [t + ttft, t + ttft + 0.1, t + ttft + 0.2],
                    }
                )
                + "\n"
            )
    return str(path)


def test_throughput_uses_the_observed_span_not_the_nominal_duration(tmp_path):
    # 10 requests over 90 s, but the client recorded a nominal 300 s.
    run = analyze.Run(_write_run(tmp_path, nominal=300.0, span=90.0))
    summary = run.summary()
    # 10 requests / 90.3 s of observed load, not 10 / 300.
    assert summary["throughput_rps"] > 0.10
    assert math.isclose(summary["duration_s_nominal"], 300.0)
    assert summary["duration_mismatch"] is True


def test_a_matching_nominal_duration_is_not_flagged(tmp_path):
    run = analyze.Run(_write_run(tmp_path, nominal=90.4, span=90.0))
    summary = run.summary()
    assert summary["duration_mismatch"] is False


def test_goodput_shares_the_same_denominator_as_throughput(tmp_path):
    """Every request here meets the SLO, so the two must be equal.

    They are reported side by side in every table this harness feeds, so a
    denominator that drifts between them would read as an SLO effect.
    """
    run = analyze.Run(_write_run(tmp_path, nominal=300.0, span=120.0))
    summary = run.summary()
    assert math.isclose(summary["goodput_rps"], summary["throughput_rps"])


def test_falls_back_to_nominal_when_records_carry_no_timestamps(tmp_path):
    path = tmp_path / "bare.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "run",
                "run_id": "t",
                "trace": {"duration_s": 60.0},
                "slo": {"ttft_s": 1.5, "tpot_s": 0.4},
            }
        )
        + "\n"
        + json.dumps({"type": "request", "status": "refused"})
        + "\n",
        encoding="utf-8",
    )
    assert math.isclose(analyze.Run(str(path)).observed_duration(), 60.0)
