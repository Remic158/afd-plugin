# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Deterministic matched workloads. Times are seconds from the start of replay."""

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

STUDIES = ("smoke", "cache", "m1", "m2", "m3", "m4", "azure", "sized")
DEFAULT_RATES = {
    4: (24, 26, 28, 30, 32, 34, 35, 36),
    6: (34, 35, 36, 38, 40, 42, 44, 46),
}
SHAPE_RATES = {
    (128, 32): (8, 12, 16, 20, 24, 28, 32),
    (128, 256): (1, 2, 3, 4, 5, 6, 8),
    (1024, 32): (1, 2, 3, 4, 5, 6, 8),
    (512, 128): (1, 2, 3, 4, 5, 6, 8),
}
SPLITS = ((3, 1), (2, 2), (5, 1), (4, 2))


@dataclass(frozen=True)
class Case:
    study: str
    seed: int
    a: int
    f: int
    kind: str
    rate: float = 0
    prompt: int = 128
    output: int = 32
    cache: bool = False

    @property
    def name(self):
        mode = "on" if self.cache else "off"
        return (
            f"{self.study}-{self.a}a{self.f}f-{self.kind}-r{self.rate:g}"
            f"-p{self.prompt}o{self.output}-s{self.seed}-{mode}"
        )

    @property
    def prompt_seed(self):
        if self.study == "cache":
            return self.seed
        # Matched across splits and timing distributions, fresh at other loads.
        key = (self.study, self.seed, self.rate, self.prompt, self.output)
        return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "big")

    @property
    def scales(self):
        return ("attention:6@120", "attention:4@300") if self.kind == "elastic" else ()

    @property
    def boot(self):
        return (
            self.seed,
            self.a,
            self.f,
            self.cache,
            6 if self.study == "m4" else self.a,
        )


def cases(args):
    study, rates = args.study, args.rates
    for seed in args.seeds:
        rng = random.Random(seed)
        if study == "smoke":
            yield Case(study, seed, 4, 1, "check", 2)
        elif study == "cache":
            for enabled in (False, True):
                for kind in ("first", "repeat"):
                    yield Case(study, seed, 4, 1, kind, cache=enabled)
        else:
            splits = list(SPLITS if study == "m3" else [(4, 1), (6, 1)])
            rng.shuffle(splits)
            for a, f in splits:

                def make(kind, rate=0, p=128, o=32, *, seed=seed, a=a, f=f):
                    return Case(study, seed, a, f, kind, rate, p, o)

                if study == "m1":
                    group = [make("poisson", r) for r in rates or DEFAULT_RATES[a]]
                elif study == "m2":
                    group = [
                        make(k, r)
                        for r in rates or (5, 10, 15, 20, 25, 30, 35, 40, 45)
                        for k in ("poisson", "moderate", "high", "burstgpt")
                    ]
                elif study == "m3":
                    group = [
                        make("poisson", r, p, o)
                        for p, o in SHAPE_RATES
                        for r in rates
                        or (
                            (SHAPE_RATES[p, o][2],) if args.pilot else SHAPE_RATES[p, o]
                        )
                    ]
                elif study == "m4":
                    group = (
                        [make("small"), make("elastic")] if a == 4 else [make("large")]
                    )
                elif study == "azure":
                    group = [make("azure")]
                else:
                    group = [make("real-sized"), make("poisson-sized")]
                rng.shuffle(group)
                yield from group


def read_times(path):
    values = [float(x) for x in path.read_text().splitlines() if x.strip()]
    if (
        len(values) < 2
        or values != sorted(values)
        or values[0] < 0
        or values[-1] <= values[0]
    ):
        raise ValueError(f"Bad timing trace: {path}")
    return values


def workload(c, args):
    """Return (arrival, requested prompt, requested output) triples and window."""
    rng = random.Random(c.seed)
    traffic = Path(args.traffic)
    duration = args.duration
    if c.study == "cache":
        times = read_times(traffic / "hw_confirm_poisson_timing.txt")
        duration = times[-1] + 0.001
    elif c.study == "m2":
        real = read_times(traffic / "hw_confirm_real_timing.txt")
        # Keep all timestamps including ties and the long quiet interval.
        n = len(real)
        duration = n / c.rate
        if c.kind == "burstgpt":
            times = [
                (x - real[0]) / (real[-1] - real[0]) * (duration - 0.001) for x in real
            ]
        else:
            # Conditional homogeneous Poisson or periodic on/off Poisson,
            # each conditioned on exactly n requests in the same window.
            duty = {"poisson": 1, "moderate": 0.5, "high": 0.2}[c.kind]
            cycles = max(1, round(duration / 10))
            times = []
            for u in sorted(rng.random() * cycles for _ in range(n)):
                times.append((int(u) + (u % 1) * duty) * duration / cycles)
    elif c.study == "m4":
        duration = 480
        times = []
        for start, end, rate in (
            (0, 120, args.low),
            (120, 300, args.high),
            (300, 480, args.low),
        ):
            times.extend(
                sorted(
                    rng.uniform(start, end) for _ in range(round((end - start) * rate))
                )
            )
    elif c.study in ("azure", "sized"):
        file = (
            "hw_confirm_azure_busiest_2min_sized.jsonl"
            if c.study == "azure"
            else "hw_confirm_real_timing_sized.jsonl"
        )
        rows = [json.loads(line) for line in (traffic / file).read_text().splitlines()]
        times = [r["arrival"] for r in rows]
        if c.kind == "poisson-sized":
            times = read_times(traffic / "hw_confirm_poisson_timing.txt")
        if len(rows) != len(times) or times != sorted(times):
            raise ValueError("Invalid or unmatched sized input")
        return [
            (t, r["prompt_tokens"], r["output_tokens"])
            for t, r in zip(times, rows, strict=True)
        ], times[-1] + 0.001
    else:
        duration = 10 if c.study == "smoke" else duration
        times = []
        t = rng.expovariate(c.rate)
        while t < duration:
            times.append(t)
            t += rng.expovariate(c.rate)
    return [(t, c.prompt, c.output) for t in times], duration


def encode(rows):
    return "".join(
        json.dumps(dict(arrival=t, prompt_tokens=p, output_tokens=o)) + "\n"
        for t, p, o in rows
    )
