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

**For this configuration the optimum is A:F between 8:1 and 11:1, and it is broad.**
Per-card goodput at 95% SLO attainment, 128-token prompts and 32-token outputs, TTFT bound
1.5 s, TPOT bound 0.4 s, `max-num-seqs` 128 per attention card. The per-attention-card cost
is pinned to the within-boot measurement (see below), whose range is 3.5–4.75 ms per card;
both ends are shown because the peak's location depends on it:

| A:F | sustainable rate | goodput/card at 3.5 ms | at 4.75 ms |
|---|---|---|---|
| 4:1 | 25.7 req/s | 5.053 | 5.032 |
| 6:1 | 38.4 req/s | 5.377 | 5.239 |
| **7:1** | **44.5 req/s** | **5.394** | **5.235** |
| 8:1 | 50.4 req/s | 5.413 | **5.292 (peak)** |
| **11:1** | 67.5 req/s | **5.439 (peak)** | — |
| 16:1 | 92.7 req/s | 5.232 | 4.901 |
| 24:1 | 126.7 req/s | 4.877 | — |

7:1 — the largest ratio the 8-card testbed can express — is within 1% of the peak at either
end of that range. The curve stays within 4% of its peak from 6:1 to 16:1. Sustainable rate
itself keeps rising with A throughout; it is the per-card figure that turns over.

Two FFN cards lose about a third of per-card goodput at every ratio (2.45 against 4.29 at
ratio 2, 3.41 against 4.99 at ratio 4), for the operator-selection reason recorded in the
project notes: at F > 1 on <= 8 cards with 128 experts, vllm-ascend cannot reach the MC2
MoE kernel and falls back to all-gather.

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

The within-boot resize run separates them. Growing attention 2 -> 4 and back inside one boot,
at F=1, cost 9.5 ms for two cards at 1 request per card and 7 ms at 16 — **about 4.8 and
3.5 ms per card, and essentially flat in batch.** A per-FFN-row cost would have grown with
batch, not shrunk. So the A-dependence is a flat per-card cost, the sweep had under-attributed
it, and once it is pinned there `ffn_row_s` refits to zero with a tight bound: 1.5 µs/row at
one standard error, so at most about 1.5 ms over the 1,024 rows an 8:1 topology delivers.

With that pin the step at 8:1 is 242.5 ms, made of a 195.8 ms fixed term, 28.0 ms of per-attention-card
cost, 5.6 ms of rows per attention card (44 µs/row), 0.4 ms of KV, and 12.8 ms of distinct
experts touched. That last term saturates at 128 experts, so it shifts the level rather than
the peak. **The peak is therefore set by one quantity: the per-attention-card cost.**

## What is extrapolation, and what would move the answer

`ratio.py` reports, for every topology, which load quantities fall outside the calibrated
range. Beyond 4:1 that is `attention`, `ratio` and `rows_per_attention`.

- **The single assumption the answer rests on is that the per-attention-card cost stays
  linear in A.** It is measured at A = 2 -> 4 inside one boot; 11:1 asks it to hold to A = 11.
  If it is superlinear the peak moves in, if sublinear it moves out. Nothing here can tell.
- The pinned value's own range, 3.5 to 4.75 ms, already moves the peak from 11:1 to 8:1,
  which is why the answer is quoted as a range rather than a number.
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
