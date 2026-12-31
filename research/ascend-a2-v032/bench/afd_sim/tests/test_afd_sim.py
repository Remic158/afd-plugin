# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Run from bench/:  python3 -m pytest afd_sim/tests

The coefficients here are invented round numbers. They exercise the pipeline and
say nothing about any hardware.
"""

import json

import analyze
import pytest
from afd_sim.calibrate import compare, fit, load_points, points_from_run
from afd_sim.costs import (
    CostModel,
    Pipeline,
    Status,
    StepLoad,
    UnsetParameterError,
    serial_features,
)
from afd_sim.ratio import best_ratio
from afd_sim.serve import Arrival, Deployment, simulate, write_run

INVENTED = {
    "step_fixed_s": 0.1,
    "ffn_row_s": 2e-4,
    "attn_context_s": 1e-6,
    "attn_row_s": 5e-4,
    "ffn_shard_s": 0.02,
    "expert_touch_s": 1e-4,
    "ffn_pool_s": 0.04,
    "ffn_pool_row_s": 1e-4,
    "attn_card_s": 1e-3,
    "ffn_card_s": 3e-3,
}


def invented_costs() -> CostModel:
    costs = CostModel()
    for name, value in INVENTED.items():
        costs.assume(name, value, "invented for tests")
    return costs


def burst_points(tmp_path, topologies, batches=(4, 16), prompts=(64, 1024)):
    """Constant-batch runs, written and read back through the real file format."""
    points = []
    for attention, ffn in topologies:
        for batch in batches:
            for prompt in prompts:
                deployment = Deployment(attention, ffn, 32, 65536, 10**6)
                burst = [Arrival(0.0, prompt, 40)] * (batch * attention)
                records = simulate(deployment, invented_costs(), burst, 0.05)
                path = tmp_path / f"{attention}-{ffn}-{batch}-{prompt}.jsonl"
                write_run(str(path), records)
                points += points_from_run(analyze.Run(str(path)))
    return points


def test_simulation_refuses_unmeasured_parameters():
    with pytest.raises(UnsetParameterError, match="ffn_row_s"):
        simulate(Deployment(2, 2, 16, 256, 4096), CostModel(), [], 0.0)


def test_one_operating_point_pins_down_only_a_lump(tmp_path):
    model = fit(burst_points(tmp_path, [(2, 2)], batches=(4,), prompts=(64,))[:1])
    assert model.parameters["step_fixed_s"].status is Status.LUMPED
    assert set(model.unset()) == set(INVENTED) - {"step_fixed_s"}


def test_single_topology_cannot_separate_pool_sizes(tmp_path):
    model = fit(burst_points(tmp_path, [(2, 2)]))
    assert {"ffn_pool_s", "ffn_shard_s", "ffn_card_s", "attn_card_s"} <= set(
        model.unset()
    )


def test_calibration_recovers_costs_and_predicts_unseen_ratio(tmp_path):
    points = burst_points(tmp_path, [(2, 2), (4, 2), (2, 1), (4, 4), (8, 8), (7, 1)])
    model = fit([p for p in points if p.ratio != "7:1"])
    for name, value in INVENTED.items():
        assert model.parameters[name].value == pytest.approx(value, rel=1e-3)
    held_out = compare(model, [p for p in points if p.ratio == "7:1"])
    assert held_out
    assert all(abs(row["error"]) < 1e-3 for row in held_out)


def test_ratio_past_the_calibrated_range_is_flagged(tmp_path):
    model = fit(burst_points(tmp_path, [(2, 2), (4, 2), (2, 1)]))
    load = StepLoad(9, 1, 4, 36, 512)
    assert any(item.startswith("ratio=9") for item in model.extrapolates(load))
    assert CostModel.from_json(model.to_json()) == model


def test_kv_capacity_limits_admission():
    deployment = Deployment(1, 1, 16, 256, 150)
    records = simulate(deployment, invented_costs(), [Arrival(0.0, 90, 10)] * 2, 0.0)
    first, second = records[1:]
    assert second["t_first_token"] > first["t_last_token"]


def test_long_prompt_is_prefilled_in_budget_sized_chunks():
    deployment = Deployment(1, 1, 16, 256, 4096)
    records = simulate(deployment, invented_costs(), [Arrival(0.0, 600, 1)], 0.0)
    costs = invented_costs()
    chunks = [(256, 0), (256, 256), (88, 512)]
    expected = sum(costs.step_seconds(StepLoad(1, 1, n, n, c)) for n, c in chunks)
    assert records[1]["t_first_token"] == pytest.approx(expected)


def test_overlap_mode_reproduces_the_published_ratio():
    """arXiv 2601.21351v4, Table 3 and Section 5.2: r* = 9.3, stated to 10%."""
    costs = CostModel(Pipeline.OVERLAP)
    published = {
        "attn_fixed_s": 50,
        "attn_context_s": 1.65e-3,
        "attn_row_s": 0,
        "ffn_fixed_s": 100,
        "ffn_row_s": 0.083,
        "ffn_shard_s": 0,
        "comm_fixed_s": 20,
        "comm_row_s": 0.022,
        "attn_card_s": 0,
        "ffn_card_s": 0,
    }  # in the paper's cycles, not seconds
    for name, value in published.items():
        costs.assume(name, value, "2601.21351v4 Table 3")
    mean_context = 100 + 500
    assert best_ratio(costs, 256, mean_context, 32) == pytest.approx(9.3, rel=0.1)


def test_features_cover_every_serial_parameter():
    assert set(serial_features(StepLoad(1, 1, 1, 1, 1))) == set(INVENTED)
    json.loads(invented_costs().to_json())


def test_probe_sweep_loads_as_points(tmp_path):
    done = {
        "concurrency": 8,
        "prompt_tokens": 97,
        "completed": 4,
        "per_token_s_mean": 0.25,
    }
    empty = {"concurrency": 16, "prompt_tokens": 97, "completed": 0}
    path = tmp_path / "sweep.json"
    path.write_text(
        json.dumps(
            {
                "topology": "attention=4,ffn=2",
                "output_tokens": 32,
                "cells": [done, empty],
            }
        )
    )
    (point,) = load_points(str(path))
    assert point.step_s == 0.25
    assert point.load.rows_total == 8 * (97 + 31) / 32
    assert point.load.context_max == 2 * (97 + 16)


def test_one_ffn_card_data_predicts_only_one_ffn_card(tmp_path):
    points = burst_points(tmp_path, [(2, 1), (4, 1), (7, 1)], batches=(1, 4, 16))
    model = CostModel.from_json(fit([p for p in points if p.ratio != "7:1"]).to_json())
    held_out = compare(model, [p for p in points if p.ratio == "7:1"])
    assert all(abs(row["error"]) < 1e-3 for row in held_out)
    with pytest.raises(UnsetParameterError, match="ffn_pool_s"):
        simulate(Deployment(9, 2, 16, 256, 4096), model, [], 0.0)
