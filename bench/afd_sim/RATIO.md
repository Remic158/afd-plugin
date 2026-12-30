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
standard deviation**. The per-attention-card cost is pinned to measurement (below); both ends
of its measured range are shown, because the level depends on it and the shape does not. The
5.5 ms columns are the primary result — see the out-of-range test below:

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

**6:1 — the widest ratio this box can run — is already on the plateau, within noise of its
top, at both ends of the parameter range.** The deliverable this work was commissioned for
was a prediction beyond the testbed; the prediction is that there is nothing there to find.

### The answer depends on the load regime, and the fit is on pre-fix data

Two corrections that arrived together and pull in opposite directions.

**Half of what was fitted as AFD's per-attention-card cost was our own bug.** The connector
carried a per-layer device synchronisation on each attention rank; since a late rank delays
the whole collective, its cost grew with A. Re-measuring the same conditions after the fix:
the step falls 11–17 ms at 2:1 and **26–27 ms at 6:1**, and the open-loop per-card slope falls
from 6.25 and 4.75 ms (at 1 and 16 requests per card) to **2.25 and 2.5 ms**. Every fitted
number in the sweep table above comes from pre-fix runs, so its absolute level is high and part
of its A-slope is the bug, not the hardware. Those rows want recalibrating on post-fix sweep
files, which do not exist yet.

**But the per-card cost also depends on how the load is offered**, and that decides which
figure belongs here. After the fix the *closed-loop* slope is 5.4 ms per card against the
open-loop 2.25–2.5, because an open-loop burst drains while it decodes and so runs at a lower
average batch than a held concurrency. A deployment sized to a target attainment runs near its
capacity with a standing queue, which is the closed-loop case, so **5.4 ms is the right value
for the sweep above and the 5.5 ms column is about right — but for a new reason.** It is not
confirmation: the old pre-fix open-loop 5.25–5.5 agreeing with the new post-fix closed-loop
5.4 is two offsetting errors.

So the honest statement has a regime in it. **For a saturated deployment the per-card cost is
about 5.4 ms and the optimum is 4:1 to 7:1. For bursty load it is about 2.5 ms, which on the
sensitivity table puts the plateau at 6:1 to 12:1 and the optimum at or beyond the hardware's
edge.** That is the opposite direction from the curvature below, and both are live.

### The same conclusion without the model

Closed-loop measurement at a fixed number in flight, 128 requests per attention card, budget
256, all three topologies carrying the connector fix. Saturated decode throughput per card is
just `128 x A / (step x (A + 1))` — no fit, no simulator:

| A:F | boots | step | in flight | tokens/s per card | vs best |
|---|---|---|---|---|---|
| 2:1 | **1** | 0.2091 s | 256 | 408.1 | −16.0% |
| 3:1 | 2 | 0.2220, 0.2125 s | 384 | 432.4, 451.8 | −7.0% (repeat) |
| 4:1 | 2 | 0.2140, 0.2159 s | 512 | 478.5, 474.3 | −2.0% (mean) |
| 5:1 | **1** | 0.2195 s | 640 | 486.0 | best |
| 6:1 | 2 | 0.2306, 0.2221 s | 768 | 475.8, 494.0 | −0.3% (mean) |

The boot count per cell is given because the per-card slope depends on how repeats are
combined, and a reader can only check that choice knowing which cells are single boots.
**2:1 and 5:1 are single boots**; a 5:1 repeat is queued and registered in `PREDICTIONS.md`.

Means by A: **408.1 / 432.4 / 476.4 / 486.0 / 484.9 tokens/s per card.** So there is a steep
rise from 2:1 to 4:1 of 17%, then **4:1, 5:1 and 6:1 flat within the boot spread**, and the
plateau's near edge is bracketed between 3:1 and 4:1 rather than extrapolated.

With the 3:1 repeat in, per-card throughput is a clean monotone rise that flattens:
**408.1 / 451.8 / 476.4 / 486.0 / 484.7** at A = 2 to 6, i.e. +10.7%, +5.5%, +2.0%, −0.3%
between neighbours. The five-point fit is **4.15 ms per attention card with every residual
under 1.6 ms.**

On the 1.5%-of-peak criterion used throughout this file, **the plateau is 4:1 to 6:1 and the
near edge lies between 3:1 and 4:1**: 3:1 is 7.0% below the peak and 4:1 is 2.0% below. (It is
not between 2:1 and 3:1 — that reading uses a looser tolerance than the rest of the table.)
Taking the mean of both 3:1 boots instead of the repeat puts 3:1 at 441.9, 9.1% below, which
moves nothing.

**Boot noise is not uniform and it is not symmetric.** The pairs differ by 1.9, 8.5 and 9.5 ms,
and in each the faster boot lands nearer the line, so each topology appears to have a floor that
a boot adds delay to. Quote the 6:1 mean of 484.7 rather than either boot. And note what the 3:1
pair proves: the two boots differ by **0.9 ms at 1 in flight and 9.5 ms at 384**, so a cheap
unloaded cell carries no information about the loaded offset and cannot be used to vet it. The two 6:1 boots differ by 3.7%, which is the ~5% same-topology spread already
on record, so no interior maximum is resolvable anywhere in that range. The plateau's near
edge is measured, not modelled, and it lies between 2:1 and 4:1; the widest ratio the hardware
can form sits on the plateau. **The model is only needed past 6:1**, which is where no
measurement can go — and since its level comes from pre-fix runs, the measurement should be
read as authoritative over the whole 2:1 to 6:1 range in preference to the sweep table above.

The loaded per-card cost over A = 2 to 6 is **3.35 to 5.05 ms depending on which 6:1 boot is
used** (3.35 on the repeat alone, which fits the four points with the smallest residuals at
±1.3 ms; 5.05 on the first boot; 4.20 on their mean). The unloaded column is much cleaner:
0.1885 / 0.1931 / 0.1961 / 0.1983 s at A = 2 / 4 / 5 / 6 is **2.48 ms per card, linear, with
residuals under 0.3 ms** — pure exchange width, since one request in total leaves five of the
six attention ranks idle at 6:1.

These three cells carry the connector fix and the sweep above does not, a shift of about 9 ms,
so the two tables must not be placed side by side. Each is internally consistent.

### How far the plateau extends is the soft part of this answer

The per-attention-card cost sets where the decline begins, and the only out-of-sample test of
it ran optimistic (below: 6:1 under-predicted by 5 to 8 ms). Pushing that cost past the
measured 5.49 ms pulls the far edge in:

| per-card cost | plateau, within 1.5% of its own peak | 10:1 against the peak |
|---|---|---|
| 3.5 ms (optimistic bound) | 6:1 – 12:1 | −0.2% |
| 5.5 ms (**primary**, measured across boots) | 6:1 – 8:1 | −2.7% |
| 6.5 ms | 6:1 – 7:1 | −3.9% |
| 8.3 ms (the marginal cost measured from A = 4 to 6) | 5:1 – 7:1 | −5.7% |

**6:1 stays on the plateau in every case; the far edge moves between 7:1 and 12:1 and the near
edge between 5:1 and 6:1.** So the robust claim is that **the optimum lies somewhere between
about 4:1 and 7:1 and 6:1 is on it** — and "flat to 10:1" is not.

The 8.3 ms row is there because the closed-loop run also suggests the per-card cost is
**convex rather than linear**: 2.45 ms per card from A = 2 to 4 and 8.3 ms from 4 to 6, where
the open-loop sweep fitted a straight 5.49 ms over A = 2, 4, 5, 6 with residuals under 1.4 ms.
One run each, the two were measured under different conditions, and the open-loop 128-per-card
column shows no such curvature, so the curvature is not established — it is carried here as the
pessimistic end of the range rather than as a finding. **If it is real the optimum falls to
about 5:1, which is inside the measurable range and would make the whole question answerable on
this box.** A repeat of 6:1 closed-loop, plus the 5:1 cell that is currently missing, would
settle it. Note the direction of the error: a model that under-predicts the step
at high A over-states how far the plateau runs, so the conclusion that there is nothing worth
chasing past the testbed only gets firmer if the model is wrong this way.

### The testbed stops at 7 cards, not at 7:1

No topology using all eight cards runs here. 7:1 and 4:4 both fail at the first MC2 exchange
with CANN error 507018, across two prefill budgets (256 and 160, so `global_bs` 2048 and 1280)
and two HCCL buffer sizes (2048 and 4096 MB), while every topology with A + F <= 7 boots —
including 4:1 at the same `global_bs` 1280 that 4:4 fails on. So the obstacle is the 8-rank
group itself, not the batch parameter and not the buffer: **the A2 MC2 dispatch operator will
not form an 8-rank group on this box.** An earlier note here blamed a `global_bs` limit
between 1792 and 2048; that was the wrong variable and is withdrawn.

Consequences for everything above: the measured range ends at 6:1, F >= 4 is untestable, and
**every row from 7:1 down the table is model, not measurement.** That belongs in the paper's
limitations as a constraint on what the hardware can express, alongside the 256-rows-per-rank
dispatch cap.

### The one out-of-range test available

5:1 and 6:1 entered neither the fit (2:1, 4:1, 2:2, 4:2) nor the within-boot pin, so with the
per-card cost pinned to the within-boot 3.5 ms they are a genuine test of extrapolation in A:

| topology | per card | measured | predicted | error |
|---|---|---|---|---|
| 5:1 | 1 / 16 / 64 / 128 | 0.221 / 0.226 / 0.228 / 0.234 s | 0.217 / 0.227 / 0.229 / 0.232 s | −4.2 / +0.7 / +0.9 / −2.1 ms |
| 6:1 | 1 / 16 / 64 / 128 | 0.229 / 0.237 / 0.239 / 0.240 s | 0.221 / 0.230 / 0.232 / 0.235 s | −8.1 / −6.8 / −6.5 / −4.6 ms |

**5:1 holds within 4 ms; 6:1 is under-predicted by 5 to 8 ms, consistently.** That is the
3.5 ms per-card cost being too small, and it settles the disagreement between the two designs
in favour of the across-boot value: 5.49 ms per card fits all four topologies with residuals
under 1.4 ms, and it predicts rather than merely absorbs. **Read the 5.5 ms columns as the
primary result and the 3.5 ms columns as an optimistic bound.** The plateau is in the same
place either way.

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

**The two designs disagreed on the size, not the shape: 3.5–4.8 ms within one boot against
5.1–5.5 ms across boots.** The worry about the across-boot figure was that it could absorb a
per-boot offset correlated with card count. The out-of-range test above answers it: the
within-boot value under-predicts 6:1 by 5 to 8 ms while the across-boot value fits every
topology to 1.4 ms, so it is carrying signal rather than offset. Both ends are still carried
through the sweep, with 5.5 ms as the primary.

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
  the plateau where it is, which is why the shape is stated and the peak is not. The upper end
  is the one that predicted 6:1.
- **Nothing past 6:1 is measurable on this box** (see above), so the plateau's top and its far
  edge are model output. What is measured is that the step rises linearly in A to A = 6 with no
  sign of turnover, which is consistent with a plateau beginning there and nothing else.
- `ffn_row_s` was the stated weak point in the earlier version and is now bounded small, so
  the 1,024-row extrapolation it worried about no longer carries the result.
- **The KV term is dropped, and it is bounded rather than zero.** At 2:2 with 16 requests per
  card, TPOT is 0.262 s at prompts of 128, 512, 1024 and 1792 tokens, flat to the millisecond.
  At 4:1 with 1 request in flight, post connector fix, the same sweep gives 0.1928 / 0.1935 /
  0.1941 / 0.1943 s: **1.5 ms over a 14x change in prompt length, and monotone** (+0.7, +0.6,
  +0.2), which four rising points make unlikely to be noise. So the bound is about **0.1 ms per
  100 prompt tokens** — roughly 1.8 ms at the 2,048-token contexts the paper discusses, 0.9% of
  a 195 ms step. Dropping the term is still right; the model simply under-predicts a long-prompt
  step by about 1.5 ms, which is a known small bias well inside the boot spread.
  One caution against refitting on those four points: **varying one sequence's prompt at 1 in
  flight and varying the batch at a fixed prompt need not measure the same coefficient**, since
  the first changes one sequence's KV read and the second the aggregate across the batch.
- **Long prompts under load are not measuring saturated decode at all, and the cells must not be
  mixed with the short-prompt ones.** At 4:1 with 512 in flight, TTFT p50 is 1.996 / 39.959 /
  95.330 s at 128 / 512 / 1024 prompt tokens, and TPOT there *falls* with prompt length (0.2194 /
  0.2136 / 0.2105) — the deployment is prefill-bound, requests trickle into decode, and the decode
  batch is thinner than 512 in flight suggests. **For the limitations section, beside the
  256-row dispatch cap: at 4:1 with 512 in flight, a 1,024-token prompt gives a 95 s TTFT p50.**
  That is the chunk cap turning into a queue, and it bounds what any TTFT SLO can mean at long
  prompts on this hardware.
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
