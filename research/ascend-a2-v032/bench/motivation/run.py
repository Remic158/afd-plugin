# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Run the Ascend motivation experiments. Default action only prints a plan."""

import argparse
import hashlib
import json
import math
import signal
import subprocess
import sys
import time
from dataclasses import replace
from itertools import groupby
from pathlib import Path

from matrix import STUDIES, cases, encode, workload
from service import MODEL, ROOT, server, snapshot

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
from results import report, score  # noqa: E402


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=STUDIES)
    p.add_argument("--traffic", type=Path, default=ROOT / "traffic")
    p.add_argument("--out", type=Path, help="dedicated output directory for this study")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--rates", type=float, nargs="+", help="replace grid for m1/m2/m3")
    p.add_argument("--duration", type=int, default=180, help="m1 and m3 seconds")
    p.add_argument(
        "--pilot", action="store_true", help="one seed and a smaller diagnostic grid"
    )
    p.add_argument("--low", type=float, default=12)
    p.add_argument("--high", type=float, default=34)
    p.add_argument(
        "--refine",
        action="store_true",
        help="add a midpoint between passing and failing rates in each measured series",
    )
    action = p.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true")
    action.add_argument("--report", action="store_true")
    a = p.parse_args(argv)
    if a.pilot:
        if a.rates or a.seeds or a.refine:
            p.error("--pilot selects its own seed and rates")
        a.seeds = [7]
        a.rates = {"m1": [30, 35, 40], "m2": [15, 30]}.get(a.study)
    a.seeds = a.seeds or ([7] if a.study in ("smoke", "cache") else [7, 17, 27])
    a.out = (a.out or ROOT / "motivation-results" / a.study).resolve()
    if a.rates and a.study not in ("m1", "m2", "m3"):
        p.error("--rates applies to m1, m2, m3")
    if len(set(a.seeds)) != len(a.seeds) or any(x < 0 for x in a.seeds):
        p.error("use distinct nonnegative seeds")
    if (
        a.duration <= 0
        or not 0 < a.low < a.high <= 100
        or any(not 0 < r <= 100 for r in a.rates or [])
    ):
        p.error("invalid duration, low/high or rate")
    return a


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def manifest():
    files = [
        BENCH / "replay.py",
        BENCH / "analyze.py",
        *sorted((BENCH / "motivation").glob("*.py")),
    ]
    result = {p.name: digest(p.read_bytes()) for p in files}
    for repo in ("afd-plugin", "vllm", "vllm-ascend"):

        def git(*cmd, repo=repo):
            return subprocess.check_output(
                ["git", "--no-optional-locks", "-C", str(ROOT / repo), *cmd]
            )

        result[repo] = git("rev-parse", "HEAD").decode().strip()
        result[repo + "_diff"] = digest(
            git("diff", "HEAD", "--", "*.py", "*.cpp", "*.sh", "*.toml")
        )
    if not result["vllm"].startswith("5df63a7203") or not result[
        "vllm-ascend"
    ].startswith("bd42eea"):
        raise RuntimeError("Unexpected vLLM or vLLM-Ascend version")
    return result


def run_one(c, args, folder, process, warm=False):
    if warm:
        rows = [(i / 8, 128, 32) for i in range(160)]
        duration = 20
        prompt_seed = (1 << 80) + c.seed
    else:
        rows, duration = workload(c, args)
        prompt_seed = c.prompt_seed
    folder.mkdir(parents=True)
    trace = folder / "trace.jsonl"
    trace.write_text(encode(rows))
    path = folder / "records.jsonl"
    cmd = [
        sys.executable,
        str(BENCH / "replay.py"),
        "--system",
        "afd_elastic",
        "--model",
        "qwen3-moe",
        "--model-path",
        MODEL,
        "--require-drain",
        "--topology",
        f"attention={c.a},ffn={c.f}",
        "--duration",
        str(duration),
        "--seed",
        str(c.seed),
        "--prompt-seed",
        str(prompt_seed),
        "--prepare-prompts",
        "--prompt-tokens",
        str(c.prompt),
        "--output-tokens",
        str(c.output),
        "--ignore-eos",
        "--slo-ttft",
        "1.5",
        "--slo-tpot",
        "0.4",
        "--metrics-interval",
        "2",
        "--trace",
        str(trace),
        "--out",
        str(path),
        "--run-id",
        c.name,
    ]
    for spec in c.scales:
        cmd.extend(["--scale", spec])
    before = snapshot()
    write_json(
        folder / "input.json", dict(cmd=cmd, before=before, boot_pid=process.pid)
    )
    with (folder / "client.log").open("w") as log:
        subprocess.run(
            cmd,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=math.ceil(duration) + 1500,
        )
    if process.poll() is not None:
        raise RuntimeError("Server exited during replay")
    after = snapshot()
    write_json(folder / "after.json", after)
    return score(path, c, rows, duration, before, after)


def execute(args, matrix):
    import fcntl

    lock = (ROOT / ".motivation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    missing = [i for i in range(8) if not Path(f"/dev/davinci{i}").exists()]
    if missing:
        raise SystemExit(f"NPUs not attached: {missing}. No service started.")
    if not Path(MODEL, "config.json").exists():
        raise SystemExit("Model missing")
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(
        study=args.study,
        duration=args.duration,
        low=args.low,
        high=args.high,
        software=manifest(),
    )
    config_path = args.out / "manifest.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit("Inputs or runtime changed. Use a new --out directory.")
    write_json(config_path, config)
    stamp = str(time.time_ns())
    failed = []
    write_json(args.out / f"plan-{stamp}.json", [c.name for c in matrix])
    for index, (_, group) in enumerate(groupby(matrix, key=lambda c: c.boot)):
        group = list(group)
        pending = []
        for c in group:
            previous = args.out / c.name / "result.json"
            if previous.exists():
                old = json.loads(previous.read_text())
                if old["trace_sha256"] != digest(encode(workload(c, args)[0]).encode()):
                    raise SystemExit(f"Trace changed for {c.name}. Use a new --out.")
            else:
                pending.append(c)
        if not pending:
            continue
        # A resumed cache repeat must still follow its primer on this same boot.
        if args.study == "cache":
            pending = group
        first = pending[0]
        boot = args.out / "boots" / f"{stamp}-{index}"
        boot.mkdir(parents=True)
        with server(first, boot / "server.log") as process:
            warm = replace(first, study="warmup", kind="warm", prompt=128, output=32)
            run_one(warm, args, boot / "warmup", process, warm=True)
            for c in pending:
                print("Measuring", c.name, flush=True)
                folder = args.out / c.name / stamp
                try:
                    result = run_one(c, args, folder, process)
                except ValueError as e:
                    (folder / "invalid.txt").write_text(str(e))
                    print("INVALID", c.name, e, flush=True)
                    failed.append(c.name)
                    if (
                        c.scales
                        or c.study in ("cache", "smoke")
                        or "prefix" in str(e)
                        or len(failed) >= 3
                    ):
                        raise
                    continue
                result["trace_sha256"] = digest(encode(workload(c, args)[0]).encode())
                result["server_log"] = str(boot / "server.log")
                write_json(folder.parent / "result.json", result)
                print(
                    f"attainment={result['attainment']:.4f} "
                    f"goodput={result['goodput_rps']:.3f}",
                    flush=True,
                )
                report(args.out)
    report(args.out)
    if failed:
        raise SystemExit(f"Invalid cells (rerun to retry): {failed}")


def main():
    args = options()
    if args.report:
        report(args.out)
        return
    matrix = list(cases(args))
    if args.refine:
        if args.study not in ("m1", "m2", "m3") or args.rates:
            raise SystemExit("--refine uses existing m1/m2/m3 results without --rates")
        observed = [json.loads(p.read_text()) for p in args.out.glob("*/result.json")]
        refined = []
        for c in dict.fromkeys(replace(c, rate=0) for c in matrix):
            cells = [
                r
                for r in observed
                if (
                    r["study"],
                    r["seed"],
                    r["topology"],
                    r["kind"],
                    r["prompt"],
                    r["output"],
                )
                == (c.study, c.seed, f"{c.a}:{c.f}", c.kind, c.prompt, c.output)
            ]
            low = max((r["rate"] for r in cells if r["pass95"]), default=None)
            high = min((r["rate"] for r in cells if not r["pass95"]), default=None)
            if low and high and high - low > 0.5:
                refined.append(replace(c, rate=(low + high) / 2))
            else:
                print("Check bracket or already resolved:", c.name, low, high)
        matrix = refined
        if not matrix:
            raise SystemExit("No refinable brackets")
    if len(set(c.name for c in matrix)) != len(matrix):
        raise SystemExit("Duplicate case names")
    total = 0
    for c in matrix:
        rows, duration = workload(c, args)
        if not rows or any(
            not 0 <= t < duration or p <= 0 or o <= 0 for t, p, o in rows
        ):
            raise SystemExit(f"Invalid trace for {c.name}")
        total += duration
        if not args.run:
            print(c.name, len(rows), f"{duration:.2f}s")
    print(
        f"{len(matrix)} runs, {total / 3600:.2f} h load (excludes boot/drain)",
        flush=True,
    )
    if args.run:

        def interrupted(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupted)
        execute(args, matrix)


if __name__ == "__main__":
    main()
