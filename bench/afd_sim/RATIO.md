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

**For this configuration per-card goodput plateaus from about 6:1 and stays flat to 10:1.
The nominal maximum is 7:1 to 8:1, but nothing in that plateau is resolvable** — the mean
over arrival realizations moves by about as much as the ratios differ from each other.
Past the plateau the decline is real: 4% by 16:1 and 11–13% by 24:1.

95% SLO attainment, 128-token prompts and 32-token outputs, TTFT bound 1.5 s, TPOT bound
0.4 s, `max-num-seqs` 128 per attention card, **mean of 8 arrival realizations ± their
standard deviation**. The per-attention-card cost is pinned to measurement (below); both
ends of its measured range are shown, because the level depends on it and the shape does not:

| A:F | rate at 3.5 ms | goodput/card | rate at 5.5 ms | goodput/card |
|---|---|---|---|---|
| 4:1 | 26.4 req/s | 5.033 ± 0.070 | 26.1 req/s | 4.961 ± 0.053 |
| 5:1 | 32.9 | 5.228 ± 0.061 | 32.2 | 5.116 ± 0.059 |
| 6:1 | 39.2 | 5.333 ± 0.065 | 38.1 | 5.179 ± 0.072 |
| **7:1** | **45.2** | **5.388 ± 0.071** | **43.7** | **5.210 ± 0.058** |
| 8:1 | 50.9 | 5.383 ± 0.046 | 48.9 | 5.170 ± 0.061 |
| 9:1 | 56.6 | 5.381 ± 0.062 | 53.8 | 5.120 ± 0.062 |
| 10:1 | 62.2 | 5.375 ± 0.050 | 58.6 | 5.071 ± 0.035 |
| 12:1 | 72.8 | 5.315 ± 0.031 | 67.7 | 4.953 ± 0.028 |
| 16:1 | 92.5 | 5.185 ± 0.047 | 84.1 | 4.708 ± 0.031 |
| 20:1 | 110.0 | 4.979 ± 0.038 | 97.7 | 4.427 ± 0.027 |
| 24:1 | 125.9 | 4.792 ± 0.040 | 109.8 | 4.173 ± 0.031 |

**7:1 — the largest ratio the 8-card testbed can express — sits at the top of the plateau
at both ends of the parameter range.** The deliverable this work was commissioned for was a
prediction beyond the testbed; the prediction is that there is nothing there to find.

Sustainable rate itself rises with A throughout, roughly 5.8 req/s per added attention card.
It is only the per-card figure that turns over, so a deployment with cards to spare still
gains absolute throughput from a higher ratio — it just gains less per card.

Two FFN cards lose about a third of per-card goodput at every ratio (2.45 against 4.29 at
ratio 2, 3.41 against 4.99 at ratio 4), for the operator-selection reason recorded in the
project notes: at F > 1 on <= 8 cards with 128 experts, vllm-ascend cannot reach the MC2
MoE kernel and falls back to all-gather.

### Why a single arrival realization is not enough

An earlier version of this file reported one seed and named a peak from it. At these rates
the seed moves per-card goodput by about 1%, the same size as the gap between neighbouring
ratios near the optimum, and the nominal peak wandered between 6:1 and 11:1 across seeds and
parameter values. `ratio.py` now averages 8 realizations by default and prints their spread;
`--seeds 1` reproduces the old behaviour and should not be trusted near the optimum.

## Why it turns over, and a correction

Adding attention cards buys decode slots in proportion to A while the step grows only
slowly, so per-card goodput climbs; it turns over once the step's growth in A overtakes the
slots gained.

**An earlier version of this file said the turnover came from the rows arriving at the
single FFN card. That was wrong, and the reason is worth recording.** At a fixed batch per
card, the rows reaching the FFN card are `batch x A`, so a per-row FFN cost and a flat
per-attention-card cost have nearly the same signature in a sweep that varies A — the sweep
alone cannot tell them apart, and it split the A-dependence between them (1.28 ms per card
plus 15.3 µs per FFN row, which at 128 rows per card is another 1.96 ms per card).

Two runs separate them, and they agree on the shape. The within-boot resize — attention
2 -> 4 and back, F = 1, inside a single boot — cost 9.5 ms for two cards at 1 request per card
and 7.0 ms at 16, so **about 4.8 and 3.5 ms per card, essentially flat in batch.** A
per-FFN-row cost would have grown with batch, not shrunk. The boot sweep out to 6:1 then put
four topologies on the same curve: at 1 request per card the step runs 206.5, 215.5, 221.0
and 229.0 ms at A = 2, 4, 5, 6 — a straight line of **5.49 ms per card with residuals under
1.4 ms**, and 5.09 ms per card at 128 per card.

The same table disposes of the FFN-row question directly. At a fixed 128 requests per
attention card those four topologies deliver 256, 512, 640 and 768 rows to the one FFN card,
and the step rises linearly in A rather than superlinearly — which is what a per-FFN-row cost
would have produced. Pinning the per-card term and refitting puts `ffn_row_s` at zero with
1.5 µs/row at one standard error, so at most about 1.5 ms over the 1,024 rows at 8:1.

**The two designs disagree on the size, not the shape: 3.5–4.8 ms within one boot against
5.1–5.5 ms across boots.** The across-boot figure is the one that can absorb a per-boot
offset correlated with card count, and the within-boot figure is measured over A = 2 -> 4 only.
Both ends are carried through the sweep above rather than averaged, since neither design
dominates the other.

With that pin the step at 8:1 is 242.5 ms, made of a 195.8 ms fixed term, 28.0 ms of per-attention-card
cost, 5.6 ms of rows per attention card (44 µs/row), 0.4 ms of KV, and 12.8 ms of distinct
experts touched. That last term saturates at 128 experts, so it shifts the level rather than
the peak. **The peak is therefore set by one quantity: the per-attention-card cost.**

## What is extrapolation, and what would move the answer

`ratio.py` reports, for every topology, which load quantities fall outside the calibrated
range. Beyond 4:1 that is `attention`, `ratio` and `rows_per_attention`.

- **The assumption the answer rests on is that the per-attention-card cost stays linear in
  A.** It is now measured linear out to A = 6 (residuals under 1.4 ms over four topologies),
  which covers the whole plateau and the start of the decline. Beyond 12:1 it is
  extrapolation, so treat the 16:1 to 24:1 rows as the direction of the decline rather than
  its size.
- The pinned value's measured range, 3.5 to 5.5 ms, moves the level by about 4% and leaves
  the plateau where it is, which is why the shape is stated and the peak is not.
- `ffn_row_s` was the stated weak point in the earlier version and is now bounded small, so
  the 1,024-row extrapolation it worried about no longer carries the result.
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
python3 -m afd_sim.calibrate runs/sweep/*.jsonl --pin attn_card_s=0.0035 --out costs.json
python3 -m afd_sim.ratio --costs costs.json \
    --topology 6:1 --topology 8:1 --topology 16:1 \
    --max-num-seqs 128 --max-num-batched-tokens 256 --kv-tokens 174720 \
    --prompt-tokens 128 --output-tokens 32 --slo-ttft 1.5 --slo-tpot 0.4 \
    --ttft-overhead 0.27 --attainment 0.95 --max-rate 160 --duration 120
```

The TTFT bound is 1.5 s rather than 1.0 s deliberately: at 1.0 s it cuts the distribution at
its p90 and attainment stops being a stable way to compare topologies. See `PREDICTIONS.md`.
