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

**Per-card goodput plateaus and does not peak.** Two curves answer two different questions and
both are given below, because they flatten at different ratios for a reason worth stating:

- **Saturated decode, measured on the box** (closed-loop, every slot full): flat from 4:1
  onward — 408.1 / 441.9 / 476.4 / 482.5 / 484.7 tokens/s per card at 2:1 to 6:1 by boot mean.
- **Goodput at a 95% attainment target under Poisson arrivals** (simulated): the rise is
  steeper and the flat region starts later, around 6:1, running to about 10:1.

**6:1 — the widest ratio this box can run — is on the plateau on both.** The deliverable this
work was commissioned for was a prediction beyond the testbed; the prediction is that there is
nothing there to find.

### The simulated curve, on post-fix costs

Refitted on post-fix runs only (`harness/runs/sweep2/*.jsonl` plus the closed-loop probes),
which gives `step_fixed_s` 0.1788 s, `attn_card_s` 3.675 ms ± 0.30, `expert_touch_s` 2.13e-4 s
and everything else indistinguishable from zero. **The traffic thread fitted the same data
independently and got the same values to the digit**, which is a reproduction rather than a
confirmation — same code, same inputs — but does rule out a transcription error.

95% SLO attainment, 128-token prompts, 32-token outputs, TTFT bound 1.5 s, TPOT bound 0.4 s,
`max-num-seqs` 128 per attention card, **mean of 8 arrival realizations ± their standard
deviation**. The req/s column is the per-card figure times the card count, not a separately
measured offered rate:

| A:F | goodput per card | goodput req/s | vs peak |
|---|---|---|---|
| 2:1 | 4.438 ± 0.054 | 13.3 | -22.2% |
| 3:1 | 5.014 ± 0.058 | 20.1 | -12.1% |
| 4:1 | 5.344 ± 0.069 | 26.7 | -6.3% |
| 5:1 | 5.553 ± 0.075 | 33.3 | -2.6% |
| 6:1 | 5.673 ± 0.065 | 39.7 | -0.5% |
| **7:1** | **5.704 ± 0.091** | **45.6** | **peak** |
| 8:1 | 5.678 ± 0.068 | 51.1 | -0.5% |
| 10:1 | 5.658 ± 0.039 | 62.2 | -0.8% |
| 12:1 | 5.593 ± 0.034 | 72.7 | -1.9% |

F > 1 is not in this fit: there is no post-fix F = 2 data, and F = 1 already wins at every
topology this hardware can run (see below), so the sweep is F = 1 only.

### Why the two curves flatten at different ratios

They are not in conflict, and the gap goes the direction it should. Run the same post-fix model
**saturated**, with no arrival process, and it reproduces the measurement closely:

| A | model step | model tokens/s per card | measured | error |
|---|---|---|---|---|
| 2 | 213.4 ms | 399.9 | 408.1 | −2.0% |
| 3 | 217.0 ms | 442.3 | 441.9 | +0.1% |
| 4 | 220.7 ms | 463.9 | 476.4 | −2.6% |
| 5 | 224.4 ms | 475.4 | 482.5 | −1.5% |
| 6 | 228.1 ms | 481.1 | 484.7 | −0.8% |

So the model agrees with the hardware on saturated decode to within 2.6%. **The goodput curve
rises more steeply because it also pays queueing, and queueing bites hardest where there are
fewest decode slots** — slots are `max_num_seqs x A`, so a 2:1 deployment has a third of 6:1's.
Saturated throughput asks what the cards can do once full; goodput at an attainment target asks
what a deployment sized to that target delivers, and the second penalises narrow pools twice.
**Quote the saturated curve for hardware efficiency and the goodput curve for sizing, and say
which.** Neither moves 6:1 off the plateau.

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

| A:F | boots | steps | tokens/s per card | **boot mean** | spread |
|---|---|---|---|---|---|
| 2:1 | **1** | 0.2091 s | 408.1 | 408.1 | — |
| 3:1 | 2 | 0.2220, 0.2125 s | 432.4, 451.8 | 441.9 | 4.4% |
| 4:1 | 2 | 0.2140, 0.2159 s | 478.5, 474.3 | 476.4 | 0.9% |
| 5:1 | 2 | 0.2195, 0.2226 s | 486.0, 479.2 | 482.5 | 1.4% |
| 6:1 | 2 | 0.2306, 0.2221 s | 475.8, 494.0 | 484.7 | 3.8% |

**By boot mean: 408.1 / 441.9 / 476.4 / 482.5 / 484.7 tokens/s per card** — monotone, rising
+8.3%, +7.8%, +1.3%, +0.4% between neighbours, so it flattens hard after 4:1. The boot mean is
the primary figure because a deployment draws whichever boot it draws. **2:1 is the only cell
still resting on a single boot**, and it is the least load-bearing, 16% below the plateau and
far from any claimed optimum.

On the 1.5%-of-peak criterion used throughout this file, **the plateau is 4:1 to 6:1 and the
near edge lies between 3:1 and 4:1**: 3:1 is 8.8% below the peak and 4:1 is 1.7% below.

### Why no peak is named, as a matter of record

The nominal maximum has moved every time a cell was added or repeated, and every move was
inside the boot spread:

| pass | nominal peak | moved by |
|---|---|---|
| fitted model, 8 arrival realizations | 8:1 | — |
| after the closed-loop cells | 5:1 | three ratios |
| after the 5:1 and 6:1 repeats | 6:1 | one ratio, a 0.48% gap against spreads of 1.4% and 3.8% |

**That history is the argument for a plateau, better than asserting flatness once.** A quantity
whose maximum relocates across three passes while the curve's shape is reproduced every time is
a flat region being sampled, not a peak being measured. The paper should name a range and not a
number.

### A retraction: the first 3:1 boot should not have been discarded

An earlier version of this file reported 3:1 as 451.8, the repeat alone, on the grounds that the
first boot's step sat above both 4:1 and 5:1 and so "must" have been slow. That was an inference
from the shape the cell was being used to establish, not independent evidence — and the first
boot's weight load was in fact the *faster* of the two. **3:1 is reported as the mean of both
boots, 441.9.** The pre-registered prediction of 212.3 ms still scores as a hit on what it
predicted, the repeat's own value of 212.5 ms, but the inference drawn from that hit does not
stand.

One residue survives and is worth stating rather than smoothing: **by boot mean the step at 3:1
is still 2.3 ms above the line through its neighbours** (A=3 at 217.25 ms against A=4 at
214.95 ms), so the step curve has a small bump at A=3 even though the throughput curve is
monotone, since dividing by A+1 absorbs it. At 2.3 ms it is inside the boot spread and not worth
chasing further.

The loaded per-card cost fitted on boot means is **3.83 ms, with residuals up to 3.34 ms** — the
3:1 bump is most of that. Treatments and what each answers are in `PREDICTIONS.md`.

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
