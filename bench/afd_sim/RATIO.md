<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project -->

# Goodput and SLO attainment against the A:F ratio

Qwen3-30B-A3B bf16 on 8x Ascend 910B2, eager, `MC2AFDConnector`, serial (non-overlapped)
AFD. Costs fitted on the four burst topologies that boot — 2:1, 4:1, 2:2, 4:2 — with
`calibrate.py`; the serving loop is `serve.py`; the sweep is `ratio.py`. The fitted model
was checked against a held-out 4:2 (within 3 ms per step) and against an 8 req/s Poisson
run it was never fitted on (TTFT p50 within 3 ms, attainment within 3 points) — see
`PREDICTIONS.md`.

## The answer

**For this configuration the optimum is A:F ≈ 8:1, and it is broad.** Per-card goodput at
95% SLO attainment, 128-token prompts and 32-token outputs, TTFT bound 1.5 s, TPOT bound
0.4 s, `max-num-seqs` 128 per attention card:

| A:F | sustainable rate | goodput per card | vs peak |
|---|---|---|---|
| 6:1 | 37.2 req/s | 5.179 | −0.3% |
| **8:1** | **48.3 req/s** | **5.194** | **peak** |
| 10:1 | 58.6 req/s | 5.138 | −1.1% |
| 16:1 | 85.0 req/s | 4.775 | −8.1% |
| 24:1 | 112.6 req/s | 4.313 | −17.0% |

7:1 — the largest ratio the 8-card testbed can express — sits within 0.5% of the peak.
The curve is flat within about 1% from 6:1 to 10:1 and only loses 8% by 16:1.

Two FFN cards lose about a third of per-card goodput at every ratio (2.45 against 4.29 at
ratio 2, 3.41 against 4.99 at ratio 4), for the operator-selection reason recorded in the
project notes: at F > 1 on <= 8 cards with 128 experts, vllm-ascend cannot reach the MC2
MoE kernel and falls back to all-gather.

## Why it turns over

The step at 8:1 is 241.6 ms. Removing one term at a time:

| term | cost at 8:1 | peak A if removed |
|---|---|---|
| fixed (includes the F-card terms the data cannot separate) | 201.0 ms | — |
| rows arriving at the FFN card, 15.3 µs/row over 1,024 rows | 15.6 ms | 13 |
| distinct experts the batch touches, saturating at 128 | 13.1 ms | 8 |
| per attention card | 10.2 ms | 10 |
| rows per attention card | 1.3 ms | 8 |

Adding attention cards buys slots in proportion to A while the step grows only through the
last four rows; the turnover comes almost entirely from the rows the single FFN card has to
receive. The experts-touched term saturates at 128 experts and so shifts the level, not the
peak.

## What is extrapolation, and what would move the answer

`ratio.py` reports, for every topology, which load quantities fall outside the calibrated
range. Beyond 4:1 that is `attention`, `ratio`, `rows_per_ffn` and `rows_per_attention`.
Concretely, the fit saw A in {2, 4} and at most 512 rows at one FFN card; 8:1 at 128 per
card puts 1,024 there. **The claim rests on the step being linear in A and in FFN rows over
twice the measured range.**

- The per-attention-card term is still confounded with the between-boot offset (one boot per
  topology; within-boot drift <= 4 ms, between-boot 10–13 ms). Forcing it to zero raises
  per-card goodput by 4–5% at every ratio and leaves the peak at 8:1, with the flat region
  widening (16:1 then loses 5% rather than 8%). In the simpler saturated-throughput measure,
  which ignores queueing, the peak moves from 8 to 10. **So the headline survives the worst
  case of that confound**, which is why it is stated before the within-boot resize run
  settles it.
- `ffn_row_s` carries a 14% standard error and is what creates the peak, so it is the
  parameter worth measuring further. A 7:1 or 6:1 boot at `max-num-batched-tokens` 160 would
  double the measured FFN-row range and is the single most valuable remaining run.
- Nothing here covers F > 2, graph mode, overlap, or a model whose expert count lets the
  hardware pick MC2. Each of those changes the fixed term, and the fixed term is 83% of the
  step.

## Relation to the published r* = 9.3

arXiv 2601.21351 reports r* = 9.3 for DeepSeek-V3 on 910C with 256 requests per attention
worker under an **overlapped** pipeline, where the step is the maximum of the two stages
rather than their sum. Our 8:1 is a different model, a different card, and a serial pipeline.
The numbers landing close is a coincidence of this configuration and should not be presented
as a confirmation of theirs; the simulator reproduces their 9.3 only when run in `OVERLAP`
mode on their own published coefficients.

## Reproducing

```
python3 -m afd_sim.calibrate --run 'runs/sweep/*.jsonl' --out costs.json
python3 -m afd_sim.ratio --costs costs.json \
    --topology 6:1 --topology 8:1 --topology 16:1 \
    --max-num-seqs 128 --max-num-batched-tokens 256 --kv-tokens 174720 \
    --prompt-tokens 128 --output-tokens 32 --slo-ttft 1.5 --slo-tpot 0.4 \
    --ttft-overhead 0.27 --attainment 0.95 --max-rate 160 --duration 120
```

The TTFT bound is 1.5 s rather than 1.0 s deliberately: at 1.0 s it cuts the distribution at
its p90 and attainment stops being a stable way to compare topologies. See `PREDICTIONS.md`.
