# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""The step-cost model: what one lockstep AFD iteration costs, and what is known.

Every coefficient is a named parameter that starts out *unset*. Nothing here
carries a default number: a simulation that needs an unset coefficient raises.
A coefficient becomes usable either by calibration (``measured``) or by an
explicit ``assume`` call, and every result lists the assumed ones.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum

# Qwen3-30B-A3B's own config: num_experts and num_experts_per_tok.
EXPERTS = 128
EXPERTS_PER_ROW = 8


def experts_touched(rows: float) -> float:
    """Distinct experts a batch reaches, if routing were uniform.

    Eight for a single row, nearly all 128 by about 60 rows.
    """
    return EXPERTS * (1.0 - (1.0 - EXPERTS_PER_ROW / EXPERTS) ** rows)


class Status(StrEnum):
    UNSET = "unset"
    MEASURED = "measured"
    # Measured, but the data cannot separate it from the parameters it names.
    LUMPED = "lumped"
    ASSUMED = "assumed"


class Pipeline(StrEnum):
    """How the stages of one step combine.

    SERIAL is synchronous AFD without microbatch overlap: stage times add.
    OVERLAP is the two-batches-in-flight model of arXiv 2601.21351: the slowest
    stage sets the cycle. Only saturated throughput is modelled for it; the
    serving loop in ``serve.py`` is serial.
    """

    SERIAL = "serial"
    OVERLAP = "overlap"


@dataclass(frozen=True)
class StepLoad:
    """What one iteration carries. Maxima are over ranks, since ranks lockstep."""

    attention: int
    ffn: int
    rows_max: float  # rows (tokens computed) on the busiest Attention rank
    rows_total: float  # rows summed over Attention ranks
    context_max: float  # KV tokens read on the busiest Attention rank

    @property
    def rows_per_ffn(self) -> float:
        return self.rows_total / self.ffn


DESCRIPTIONS = {
    "step_fixed_s": "cost of a step that carries nothing; serial mode only",
    "attn_row_s": "per row on the busiest Attention rank",
    "attn_context_s": "per KV token read on the busiest Attention rank",
    "ffn_row_s": "per row on one FFN rank, wire time included in serial mode",
    "expert_touch_s": "per distinct expert one FFN card runs in a step",
    "ffn_shard_s": "expert weights touched per step, divided by the FFN size",
    "ffn_pool_s": "paid once the FFN pool has two or more cards",
    "ffn_pool_row_s": "per row the FFN cards gather from each other; same condition",
    "attn_card_s": "per Attention card in the deployment",
    "ffn_card_s": "per FFN card in the deployment",
    "attn_fixed_s": "Attention share of the fixed cost; overlap mode only",
    "ffn_fixed_s": "FFN share of the fixed cost; overlap mode only",
    "comm_fixed_s": "exchange share of the fixed cost; overlap mode only",
    "comm_row_s": "wire time per row on one FFN rank; overlap mode only",
}

# Order is the calibration priority: when the data cannot separate two of these,
# the earlier one absorbs the later one.
SERIAL_PARAMETERS = (
    "step_fixed_s",
    "ffn_row_s",
    "attn_context_s",
    "attn_row_s",
    "expert_touch_s",
    "ffn_pool_s",
    "attn_card_s",
    "ffn_pool_row_s",
    "ffn_card_s",
    "ffn_shard_s",
)
OVERLAP_PARAMETERS = (
    "attn_fixed_s",
    "attn_row_s",
    "attn_context_s",
    "ffn_fixed_s",
    "ffn_row_s",
    "ffn_shard_s",
    "comm_fixed_s",
    "comm_row_s",
    "ffn_card_s",
    "attn_card_s",
)
REQUIRED = {
    Pipeline.SERIAL: SERIAL_PARAMETERS,
    Pipeline.OVERLAP: OVERLAP_PARAMETERS,
}


def serial_features(load: StepLoad) -> dict[str, float]:
    """The serial step time is linear in the parameters; these are the factors."""
    return {
        "step_fixed_s": 1.0,
        "ffn_row_s": load.rows_per_ffn,
        "attn_context_s": load.context_max,
        "attn_row_s": load.rows_max,
        "expert_touch_s": experts_touched(load.rows_total) / load.ffn,
        "ffn_shard_s": 1.0 / load.ffn,
        "ffn_pool_s": float(load.ffn > 1),
        "ffn_pool_row_s": load.rows_total * (load.ffn > 1),
        "attn_card_s": float(load.attention),
        "ffn_card_s": float(load.ffn),
    }


MIRROR_TOLERANCE = 1e-6


@dataclass
class Parameter:
    name: str
    value: float | None = None
    stderr: float | None = None
    status: Status = Status.UNSET
    note: str = ""
    # For an unset parameter: how the calibration data's fitted features combine
    # into this one's. Where a load obeys the same relation, the fitted values
    # already contain this parameter's cost and it is not missed.
    mirrors: dict[str, float] | None = None


class UnsetParameterError(ValueError):
    pass


@dataclass
class CostModel:
    pipeline: Pipeline = Pipeline.SERIAL
    parameters: dict[str, Parameter] = field(
        default_factory=lambda: {name: Parameter(name) for name in DESCRIPTIONS}
    )
    # Range each load quantity spanned in the calibration data.
    calibrated_range: dict[str, tuple[float, float]] = field(default_factory=dict)

    def assume(self, name: str, value: float, note: str) -> None:
        self.parameters[name] = Parameter(name, value, None, Status.ASSUMED, note)

    def unset(self) -> list[str]:
        return [
            name
            for name in REQUIRED[self.pipeline]
            if self.parameters[name].value is None
        ]

    def assumed(self) -> list[str]:
        return [
            name
            for name in REQUIRED[self.pipeline]
            if self.parameters[name].status is Status.ASSUMED
        ]

    def values(self) -> dict[str, float]:
        missing = self.unset()
        if missing:
            raise UnsetParameterError(
                f"{self.pipeline} mode needs parameters nobody has measured: "
                f"{', '.join(missing)}. Calibrate them, or assume() them explicitly."
            )
        return {
            name: value
            for name in REQUIRED[self.pipeline]
            if (value := self.parameters[name].value) is not None
        }

    def undetermined(self, load: StepLoad) -> list[str]:
        """Unset parameters that change the serial step time at this load."""
        x = serial_features(load)
        out = []
        for name in SERIAL_PARAMETERS:
            p = self.parameters[name]
            if p.value is not None:
                continue
            if p.mirrors is None:
                out.append(name)
                continue
            expected = sum(m * x[k] for k, m in p.mirrors.items())
            if abs(expected - x[name]) > MIRROR_TOLERANCE * max(1.0, abs(x[name])):
                out.append(name)
        return out

    def step_seconds(self, load: StepLoad) -> float:
        """Time of one iteration: the token interval in serial mode, one pipeline
        cycle in overlap mode."""
        if self.pipeline is Pipeline.SERIAL:
            missing = self.undetermined(load)
            if missing:
                raise UnsetParameterError(
                    f"{load} needs parameters the data does not determine: "
                    f"{', '.join(missing)}. Calibrate or assume() them."
                )
            return sum(
                value * x
                for k, x in serial_features(load).items()
                if (value := self.parameters[k].value) is not None
            )
        p = self.values()
        attention = (
            p["attn_fixed_s"]
            + p["attn_row_s"] * load.rows_max
            + p["attn_context_s"] * load.context_max
        )
        ffn = (
            p["ffn_fixed_s"]
            + p["ffn_row_s"] * load.rows_per_ffn
            + p["ffn_shard_s"] / load.ffn
        )
        exchange = (
            p["comm_fixed_s"]
            + p["comm_row_s"] * load.rows_per_ffn
            + p["attn_card_s"] * load.attention
            + p["ffn_card_s"] * load.ffn
        )
        return max(attention, ffn, exchange)

    def extrapolates(self, load: StepLoad) -> list[str]:
        """Load quantities outside what calibration saw, as readable strings."""
        seen = load_quantities(load)
        return [
            f"{name}={seen[name]:g} outside [{low:g}, {high:g}]"
            for name, (low, high) in self.calibrated_range.items()
            if not low <= seen[name] <= high
        ]

    def to_json(self) -> str:
        return json.dumps(
            {
                "pipeline": self.pipeline,
                "parameters": [vars(p) for p in self.parameters.values()],
                "calibrated_range": self.calibrated_range,
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> CostModel:
        raw = json.loads(text)
        model = cls(Pipeline(raw["pipeline"]))
        for item in raw["parameters"]:
            item["status"] = Status(item["status"])
            model.parameters[item["name"]] = Parameter(**item)
        model.calibrated_range = {
            name: (low, high) for name, (low, high) in raw["calibrated_range"].items()
        }
        return model


def load_quantities(load: StepLoad) -> dict[str, float]:
    return {
        "attention": load.attention,
        "ffn": load.ffn,
        "ratio": load.attention / load.ffn,
        "rows_per_attention": load.rows_max,
        "rows_per_ffn": load.rows_per_ffn,
        "context_per_attention": load.context_max,
    }
