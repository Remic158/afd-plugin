#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Check a sweep before spending box time on it.

    python3 -m afd_sim.plan --topology 2:2 --topology 4:2 --topology 2:1 \
        --batch 1 --batch 16 --context 128 --context 1024 --noise 0.005

Says which parameters the sweep can separate, and the smallest slope each would
resolve at the given step-time noise. A slope under that comes back as "not
distinguishable from zero", so widen the range of whatever drives it.
"""

from __future__ import annotations

import argparse
import math
from itertools import product

import numpy as np

from afd_sim.calibrate import SIGNIFICANT_STDERRS, separable_parameters
from afd_sim.costs import StepLoad, serial_features


def sweep_loads(
    topologies: list[str], batches: list[int], contexts: list[int]
) -> list[StepLoad]:
    loads = []
    for topology, batch, context in product(topologies, batches, contexts):
        attention, ffn = (int(x) for x in topology.split(":"))
        loads.append(
            StepLoad(attention, ffn, batch, batch * attention, batch * context)
        )
    return loads


def resolvable(loads: list[StepLoad], noise_s: float) -> dict[str, float]:
    """Smallest detectable value of each separable parameter."""
    names, _ = separable_parameters(loads)
    if len(loads) <= len(names):
        return {name: math.inf for name in names}
    design = np.array([[serial_features(x)[n] for n in names] for x in loads])
    scale = np.abs(design).max(axis=0)
    inverse = np.linalg.inv((design / scale).T @ (design / scale))
    limits = SIGNIFICANT_STDERRS * noise_s * np.sqrt(np.diag(inverse)) / scale
    return dict(zip(names, limits.tolist(), strict=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", action="append", required=True)
    parser.add_argument(
        "--batch",
        action="append",
        type=int,
        required=True,
        help="concurrent requests per Attention rank",
    )
    parser.add_argument(
        "--context",
        action="append",
        type=int,
        required=True,
        help="tokens per request, prompt plus generated",
    )
    parser.add_argument(
        "--noise",
        type=float,
        required=True,
        help="step-time noise of one condition's median, seconds",
    )
    args = parser.parse_args()
    loads = sweep_loads(args.topology, args.batch, args.context)
    _, confounded = separable_parameters(loads)
    print(f"{len(loads)} conditions")
    for name, limit in resolvable(loads, args.noise).items():
        print(f"  {name:<15} resolves down to {limit:.2e} s per unit")
    for name, into in confounded.items():
        reason = f"CANNOT be separated from {', '.join(into)}" if into else "NOT SEEN"
        print(f"  {name:<15} {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
