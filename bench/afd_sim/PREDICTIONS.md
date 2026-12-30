# Predictions made before the data

Written 2026-12-29 17:51 UTC, from the 2:1 and 2:2 sweeps only. The 4:1 and 7:1
runs did not exist yet. Both rows assume the Attention card count costs nothing
by itself, which only the 4:1 run can test.

Step time in seconds at one FFN card, with N requests on each Attention card:

| Model | Topology | N=1 | N=16 | N=128 |
|---|---|---|---|---|
| experts touched + rows | 4:1 | 0.204 | 0.215 | 0.232 |
| rows only | 4:1 | 0.205 | 0.209 | 0.240 |
| experts touched + rows | 7:1 | 0.206 | 0.217 | 0.247 |
| rows only | 7:1 | 0.206 | 0.213 | 0.266 |

The two shapes fit 2:1 at N=128 equally well and part by about 7% at 7:1.

## What 4:1 did to the first predictions

Measured at 4:1: 0.214, 0.221 and 0.229 s. "Experts touched" was close at N=128
(0.232) but 10 ms low at N=1, and it predicted a 28 ms rise from N=1 to N=128
where 15 ms was measured. Being close at N=128 was two errors cancelling, so
neither shape is confirmed.

## Revised prediction for 7:1

Written 2026-12-29 18:00 UTC, before any 7:1 file existed, from 2:1, 4:1 and 2:2,
including the partly filled steps at the end of each burst.

The step rises 8 to 10 ms from N=16 to N=128 at all three topologies, whatever
the FFN card receives. That points to rows per Attention card, not rows per FFN
card. Separately, one-FFN-card steps rise about 10 ms within the first ten or so
rows and then stop rising; the cause is unknown.

| Large-batch cost follows | 7:1, N=1 | N=16 | N=128 |
|---|---|---|---|
| rows per Attention card (fits better) | 0.226 | 0.229 | 0.238 |
| rows per FFN card | 0.225 | 0.229 | 0.250 |

The rise from N=16 to N=128 is the test, because a boot offset cancels in it:
about 9 ms if Attention pays, about 20 ms if FFN pays. The N=1 values lean on a
3 ms cost per Attention card that 4:1 against 2:1 cannot tell from boot drift.

## First held-out topology that worked: 4:2

Fitted on 2:1, 4:1 and 2:2 only, then asked for 4:2, which the fit had never
seen. Step time in seconds, N requests per Attention card:

| N | predicted | measured | error |
|---|---|---|---|
| 1 | 0.2702 | 0.2683 | +1.9 ms |
| 16 | 0.2714 | 0.2710 | +0.4 ms |
| 128 | 0.2801 | 0.2774 | +2.7 ms |

Under 1%, and inside the 10-13 ms a boot drifts. The form used was: a constant,
a cost per Attention card, a fixed cost when F > 1, rows per Attention card, rows
per FFN card, and a saturating term within the first few rows that applies only
at F = 1.

What this does and does not show. 4:2 is a card-count combination the fit had not
seen, so it tests that the Attention and FFN terms separate rather than trading
off against each other. It is not a test of extrapolation past the testbed: A = 4
appears in 4:1 and F = 2 in 2:2, and the ratio 2 sits between the ratios fitted.
Only 7:1 tests the region the paper needs. Adding 4:2 to the fit moves the 7:1
prediction by 1 ms, so the two card counts are not fighting each other.

The saturating F = 1 term is an empirical shape with no mechanism behind it. The
box thread has since shown the effect is absent at both 2:2 and 4:2, so it needs
a single FFN card and does not depend on the Attention count.

## The confound that limits the 7:1 absolute prediction

Each topology was measured in exactly one boot, so a constant offset belonging to
that boot cannot be told from a cost belonging to that card count. The
condition-1/condition-6 repeats bound drift *within* a boot at 4 ms, which is not
the same thing: they say nothing about the offset *between* boots, measured
earlier at 10-13 ms.

Two of the fitted terms sit either side of that line.

- The fixed cost of a second FFN card, about 72 ms, is safe. It is far larger
  than any plausible boot offset, and `c1-ffn` measured it inside a single boot
  by resizing 2:2 to 2:1 and back: 0.278, 0.208, 0.277 s.
- The cost per Attention card, about 2-3 ms, is not. It rests on 4:1 against 2:1
  across two boots, an 11 ms difference at one request per card. The `c1-attention`
  run resized 2 to 4 and back within one boot but at light load, and drifted 14 ms
  across the run, so it cannot settle it either.

At 7:1 that term is multiplied by seven, so it contributes about 20 ms. If it is
really zero, every 7:1 figure above falls by roughly 15 ms. **The rise from 16 to
128 requests per card is unaffected**, because the Attention count does not change
with N, which is why the rise and not the absolute is the stated test.

The clean experiment is a single boot that resizes Attention 2 to 4 and back while
holding 16 requests per card, reading the step time in each phase.

## The second FFN card's cost against batch size, and what it bounds

Gap between the 2:2 and 2:1 boots, per condition, from the sweep files:

| requests per Attention card | rows per FFN card at 2:1 | gap |
|---|---|---|
| 1 | 2 | 66 ms |
| 16 | 32 | 53 ms |
| 128 | 256 | 52 ms |

Almost all the narrowing happens by 16 per card and then stops. That matches the
saturating term the model already applies at F = 1 within the first few rows, not
a per-row benefit from spreading experts over two cards.

So over 32 to 256 rows the gap moves at most 1 ms, bounding any per-row saving
from F = 2 at under 4.5 microseconds a row. For that saving to repay a 52 ms
penalty would take more than 11,000 rows on one FFN card, against the 256 the
operator accepts per call. **One FFN card wins over everything this hardware can
form, and the margin is not closing.** Stated as a bound, not an estimate: the
expert compute does divide by F in the code, it is simply too small to see here.

## Pre-registered: what the one-row-per-card timing should show

Written 2026-12-29 18:45 UTC, before `latency_floor.sh` runs. At 16 per card the
whole 2:2-against-2:1 difference sat in the Attention rank's combine window,
1.53 ms a layer. At one row per card the step gap is 66 ms, so:

- Attention combine gap should be about 1.4 ms a layer, close to the 1.53 above.
- Dispatch on both roles and combine on the FFN rank should move by under 0.5 ms.

If instead the combine gap mostly vanishes at one row, the F > 1 cost is per-row
after all and the model's fixed term is wrong.

## Against the 8 req/s control run, which the fit never saw

Fitted on the four burst topologies only, then run against `c1hl-control`: 3,920
Poisson arrivals at 8 req/s on 2:2, using its own arrival times.

| | measured | simulated |
|---|---|---|
| TTFT p50 | 0.813 s | 0.816 s |
| TTFT p90 | 1.047 s | 1.068 s |
| p90 − p50 | 0.234 s | 0.252 s |
| attainment at TTFT 1.0 s | 0.854 | 0.826 |

Across TTFT bounds of 0.9, 1.0, 1.1 and 1.2 s the simulated attainment tracks the
measured within 3 points.

**One parameter was tuned to this run and must be declared**: the fixed
first-token overhead, the part of TTFT before the first prefill step. Taken from a
lone request in the sweep it would be 0.356 s, and 0.27 s matches here. The spread
`p90 − p50` is not affected by it — the overhead shifts both equally — so the
queueing behaviour is matched out of sample while the offset is not.

### Decided: goodput leads (Remi, 2026-12-30)

Goodput is the headline metric; attainment stays as a secondary number at a bound clear of
p90, and the 1.0 s bound is not used. Applying that to C1, with TPOT bound 0.4 s throughout and
every rate taken over the **declared trace duration**, which is what `analyze.py` uses:

| | duration | offered | served | refused | served req/s | goodput req/s @1.5 s | @1.0 s | TTFT p90 |
|---|---|---|---|---|---|---|---|---|
| **8 req/s** control | 480 s | 3,920 | 3,920 | 0 | 8.167 | 8.152 | 6.973 | 1.046 s |
| attention 2→4→2 | 480 s | 3,920 | 3,071 | 849 | 6.398 | 6.383 | 5.812 | 0.990 s |
| FFN 2→1→2 | 480 s | 3,920 | 2,577 | 1,343 | 5.369 | 5.352 | 4.877 | 0.989 s |
| **0.4 req/s** control | 420 s | 186 | 186 | 0 | 0.443 | 0.443 | 0.443 | 0.787 s |
| attention 2→4→2 | 420 s | 186 | 145 | 41 | 0.345 | 0.345 | 0.345 | 0.800 s |
| FFN 2→1→2 | **480 s** | **204** | 110 | 94 | 0.229 | 0.229 | 0.229 | 0.802 s |

**The 8 req/s set carries the headline and the 0.4 req/s set corroborates it, because the
low-load runs are not matched**: its FFN arm ran 480 s and was offered 204 requests against the
other two arms' 420 s and 186, so it saw 0.425 req/s against their 0.443 — a 4% difference in
offered load. The 8 req/s set is matched exactly, 480 s and 3,920 arrivals in all three arms.
The low-load FFN figure is still sound (48.3% of goodput lost against that run's own window
fraction of 235.7/480 = 49.1%), but it should not sit beside the others as an equal.

**Headline: one attention resize cycle costs 21.7% of goodput at 8 req/s and 22.1% at 0.4 req/s;
one FFN cycle costs 34.4% and 48.3%.** At 8 req/s all three measures agree: goodput losses of
21.7% and 34.4% against refusal fractions of 21.7% and 34.3% and window fractions of 21.2% and
33.6%.

**What goodput buys here, stated plainly so it does not look reached after the fact.** At a
bound clear of p90 every served request meets the SLO, so goodput reduces to throughput and the
metric carries no latency information of its own. That is the finding, not a weakness of the
metric: goodput *would* have separated refusals from latency degradation had there been any, and
there is none — TPOT p50 is 0.272 s in all three arms. Goodput and served rate agree to within
0.2% (8.152 against 8.167), which is C1's "outage, not a slowdown" conclusion restated as an
identity rather than argued beside the table.

**What the old bound was doing**: at 1.0 s the control's own goodput falls from 8.152 to 6.973,
so the bound alone discards 14% of a deployment that refused nothing. Every arm paid that, which
is why the comparison was sound but the levels were not quotable.

### Why attainment at a 1.0 s TTFT bound should not be reported

The deployment's own p90 is 1.047 s, so the bound cuts through the distribution
where it is steepest. Moving the overhead over its plausible range, 0.20 to 0.356 s,
moves attainment from 0.902 to 0.687 while TTFT p50 moves by 0.156 s. A 10% error
in a latency becomes a 20-point error in attainment.

Measured attainment is just as sensitive: 0.696 at a 0.9 s bound, 0.854 at 1.0 s,
0.938 at 1.1 s. So an A:F comparison reported as attainment at 1.0 s is reporting
where the bound happens to fall. Report goodput, or attainment at a bound clear of
p90, and give the TTFT distribution alongside.

## Pre-registered: the latency floor at one row per card — CONFIRMED

Registered before the run: at one row per attention card the attention rank's combine gap
between 2:2 and 2:1 would be about 1.4 ms per layer, with the other three windows moving
under 0.5 ms. The point was to separate a fixed per-collective cost from a per-row one.

| per layer, p50 | 2:2 | 2:1 | gap | predicted |
|---|---|---|---|---|
| attention.combine | 4.18 ms | 2.76 ms | **1.42 ms** | ~1.4 ms |
| ffn.combine | 0.96 ms | 0.86 ms | 0.10 ms | < 0.5 ms |
| attention.dispatch | 1.22 ms | 1.18 ms | 0.04 ms | < 0.5 ms |
| ffn.dispatch | 3.20 ms | 3.17 ms | 0.03 ms | < 0.5 ms |

The same gap is 1.53 ms at 16 rows per card, so it narrows 7% over a sixteenfold change in
rows. **The F > 1 cost is fixed per collective, not per row** — which is what `ffn_pool_s`
assumes and what `ffn_pool_row_s`, fitted at zero, denies. The per-row alternative is ruled
out rather than merely unsupported.

It also answers a question the paper would otherwise have to hedge: at one row per card there
are almost no bytes to move, yet every window is within 0.1 ms of its sixteen-row value. What
the exchange costs is per-collective launch and synchronization, so the 96 crossings per step
are the quantity that matters and a faster link would not change the steady state.

Caveat carried from the run: these timers synchronize the device twice per collective, so the
TPOT they report (0.386 s at 2:2, 0.315 s at 2:1) is inflated and must not be mixed with
untimed figures. The 71 ms difference between them is 48 layers times the 1.48 ms the timers
attribute, so they are at least internally consistent.

## Pre-registered: the 5:1 cell and the 6:1 repeat

Registered before either run. The box thread is re-running 6:1 closed-loop and adding the
missing 5:1 cell at 640 in flight, same conditions as the first pass. The first pass gave
steps of 0.2091 / 0.2140 / 0.2306 s at 2:1 / 4:1 / 6:1, i.e. marginals of 2.45 ms per card
from A = 2 to 4 and 8.3 ms from 4 to 6 — possible convexity resting on one run per point,
against a same-topology boot spread of about 5% on this box.

**The 5:1 step will be 220 to 224 ms**, which is 477 to 483 tokens/s per card: the linear
reading gives 223.3 ms and 477.7, the quadratic 220.8 ms and 483.0. Either way that is
**within 1% of 4:1's measured 478.5**, so 5:1 cannot discriminate between the two readings —
what it tests is whether the plateau really spans 4:1 to 6:1, which both readings assert and
neither has checked at its middle. A 5:1 figure below 470 or above 490 falsifies both.

**The 6:1 repeat is the discriminating run.** Near 0.2306 s and the curvature stands, and the
optimum is about 5:1 — inside what this hardware can form. Near 0.219 s and the first 6:1 was
a boot offset, the slope is flat, and 6:1 reads 501 tokens/s per card, which would make the
curve still rising at the hardware's edge and move the optimum out past it again. Anything
between leaves it open and needs a third boot.

Note which way each outcome cuts: the flat result is the one that would *weaken* the claim
that the optimum is reachable here, so this is not a test the stated conclusion can only win.

## Against the context sweep: chunked prefill, out of sample

The fit uses decode steps only and no TTFT, so the measured TTFT-versus-prompt-length curve is
an independent check of the prefill and admission side. Burst of 16 requests per attention card
at 2:2, budget 256, median TTFT:

| prompt | chunks | measured | simulated | error |
|---|---|---|---|---|
| 128 | 1 | 2.167 s | 1.655 s | −24% |
| 512 | 2 | 5.301 s | 5.257 s | −1% |
| 1,024 | 4 | 9.726 s | 9.967 s | +2% |
| 1,792 | 7 | 16.448 s | 17.032 s | +4% |

**Within 4% wherever the prompt needs more than one chunk.** The single-chunk case is 0.5 s
low, which is the same fixed first-token overhead that `PREDICTIONS.md` already records as
pinned no better than ±0.15 s — a burst starting from idle plausibly pays more of it than the
8 req/s run it was tuned on. The 256-token chunk cap dominating TTFT at long prompts is
reproduced without anything being fitted to it.

## Outcome: the 5:1 cell and the 6:1 repeat — one partial miss, one inconclusive

Both registered before the runs. Scoring them against what was written, not against what
would be convenient.

**5:1: registered 220–224 ms, measured 219.5 ms — just outside the band, 0.5 ms low.** In
per-card terms the registration said 477–483 tokens/s per card; measured 486.0, above that
band though inside the 470–490 bounds registered as falsifying. So the step came in slightly
better than either reading predicted. Call it a near miss on the low side rather than a hit.

**The 6:1 repeat was registered as discriminating: near 0.2306 s the curvature stands, near
0.219 s it was a boot offset, "anything between leaves it open and needs a third boot."
Measured 0.2221 s** — 8.5 ms from the first boot and 3.1 ms from the flat value, so it lands
in the zone I wrote down as inconclusive, leaning flat. The honest reading is that the
curvature is **unsupported**, not retired: the loaded marginals are 2.5, 5.5 and 11.1 ms per
card using the first boot, 2.5, 5.5 and 2.6 using the repeat, and 2.5, 5.5 and 6.8 on the
two-boot mean. A third 6:1 boot is what my own criteria asked for.

What it does settle is the conclusion the curvature threatened: **no interior maximum is
resolvable anywhere in 4:1 to 6:1**, so the "optimum pulls in to 5:1" reading is gone and the
plateau the hardware reaches stands — now measured across five cells rather than modelled.

## Pre-registered: the 3:1 cell

3:1 would place the plateau's near edge, which currently rests on a 15% gap between 2:1 and
4:1 with nothing in between. From the measured loaded line (slope 4.20 ms per card on the
two-boot mean, 3.35 on the repeat alone):

**3:1 will come in at 209 to 212 ms, i.e. 453 to 459 tokens/s per card** — about 5% below
4:1's 478.5 and about 11% above 2:1's 408.1. That places the near edge **between 3:1 and 4:1**,
not at 3:1. Above 470 would mean the plateau already includes 3:1 and the climb from 2:1 is
sharper than linear; below 445 would mean the near edge is above 3:1 and 2:1 is not as
isolated as it looks.

## Outcome: the 3:1 cell — a miss, and it broke monotonicity

Registered 209–212 ms and 453–459 tokens/s per card, with "below 445 would mean the near edge
is above 3:1". **Measured 222.0 ms and 432.4** — a clear miss on the low side, and past my own
falsification bound. The near edge of the plateau is between 3:1 and 4:1, not at 3:1.

**But the measured 3:1 step is higher than both 4:1 (214.95 ms, two boots) and 5:1 (219.5 ms)**,
with fewer cards and fewer rows than either. Nothing in the model, and nothing measured so far,
makes the step fall as attention cards are added. So one of two things is true:

1. **3:1 was a slow boot.** It is the only cell in the whole curve with no repeat. Fitting the
   other four A values gives 4.17 ms per card with residuals under 1.6 ms, and 3:1 sits
   **+9.7 ms above that line**. The 6:1 pair differs by 3.8% (8.5 ms), which is the same order,
   so a single slow boot is entirely consistent with the spread already on record.
2. **The step is genuinely non-monotonic in A**, which would make "linear in A" wrong in an
   interesting way and would need explaining before any of it goes in the paper.

A repeat of 3:1 separates them, and it is the one cell worth asking for. No mechanism is
offered here for option 2: the one structural difference at A = 3 — that A + F = 4 is the only
topology where 128 experts divide evenly across the ranks — predicts 3:1 should be *faster*,
not slower, so it argues against the effect being real rather than for it.

### Correcting the scoring of the two earlier registrations

These two misses are **not** in the same direction, which matters for the diagnosis. At 5:1 the
measured step was 219.5 against a registered 220–224, so it came in **faster** than predicted —
the model was pessimistic. At 3:1 it came in 10 ms **slower**. One miss each way, with 3:1 the
outlier, is what scatter looks like; it is not a systematic optimism that would point at a
missing term. If the 3:1 repeat lands near 212 ms, the remaining residuals are under 1.6 ms
across five topologies and there is nothing to diagnose.

## Pre-registered: the 3:1 repeat

Registered before the boot, at the box thread's request, so the criterion is on the record
rather than chosen afterwards. `b128_3a1f_rep.sh`, identical arguments to the first 3:1 cell.

**Declared interest first: the slow-boot outcome is the one that vindicates my earlier 3:1
registration**, which missed at 222.0 ms against a predicted 209–212. That is exactly why the
criterion is written down before the number exists, and why the band below is the line's value
rather than anything nudged toward 222.

**Point prediction: 212.3 ms, the value the other four A values fit** (4.17 ms per card,
residuals under 1.6 ms), which is 452 tokens/s per card. **Band 208 to 217 ms**, reflecting the
boot spread actually observed — 1.9 ms between the two 4:1 boots and 8.5 ms between the two
6:1 boots. **Prior: about 70/30 in favour of the slow boot**, because a step that falls as
attention cards are added contradicts everything else measured, and the only structural
candidate at A = 3 predicts the opposite sign.

How to read each outcome, decided now:

- **≤ 216 ms** — monotonicity is restored, the first 3:1 was a slow boot, and 3:1 stops being
  provisional. The near edge stays between 3:1 and 4:1 but sits closer to 3:1.
- **≥ 220 ms** — the anomaly reproduces and is real. "Linear in A" is then wrong somewhere
  between A = 2 and A = 4, and **nothing past 6:1 should be quoted until that is understood**,
  including the plateau's far edge. The even-division note below becomes evidence against the
  only mechanism anyone has proposed, so the finding gets harder to write up, not easier.
- **217 to 219 ms** — ambiguous, and declared ambiguous in advance: the two 3:1 boots would
  then average about 220, still above 4:1, and it needs a third boot. 3:1 stays provisional and
  the paper quotes the bracket 2:1 to 4:1 without a point inside it.

### The even-division note, kept because a reviewer will reach for it

A + F = 4 at 3:1 is the only topology in the sweep where 128 experts divide evenly across the
ranks. It is the sole structural peculiarity anyone has found at A = 3, and it **predicts 3:1
should be faster than the line, not 10 ms slower**. It is recorded here because it cuts against
the effect being real: if the repeat lands near 212 it explains nothing and needs no explaining,
and if the repeat lands near 222 it is evidence against the obvious mechanism.

## Outcome: the 3:1 repeat — hit, to 0.2 ms

Registered 212.3 ms and 452 tokens/s per card, band 208–217, prior 70/30 for the slow boot.
**Measured 212.5 ms and 451.8.** Monotonicity is restored, the first 3:1 boot was slow by
9.5 ms, 3:1 stops being provisional, and the even-division note explains nothing — exactly as
registered for this branch. The five-point fit is 4.15 ms per attention card with every residual
under 1.6 ms, against the 4.17 ms line the prediction came from.

Scoreboard: four registrations, two hits (the latency floor, this one), one near miss (5:1, by
0.5 ms) and one miss (3:1 first boot, which the repeat showed was the measurement at fault, not
the prediction).

### The lesson that generalises: a clean cheap cell says nothing about the expensive one

The two 3:1 boots differ by **0.9 ms at 1 in flight and 9.5 ms at 384**. So a boot can be clean
unloaded and badly slow loaded, and the cheap cell cannot be used as a sanity check on the
expensive one. Both of tonight's false shapes — the 6:1 "curvature" and the 3:1 non-monotonicity
— came from one boot per topology.

**Consequence: every loaded cell needs its own repeat.** After the 3:1 repeat the singletons are
2:1 and 5:1. 5:1 matters more, because it sits at the nominal top of the plateau on a single boot.

## Pre-registered: the 5:1 repeat

**Boot offsets look one-sided rather than symmetric.** The three pairs differ by 1.9, 8.5 and
9.5 ms, and in each the faster boot lands nearer the five-point line. Taking the fastest boot of
each A gives the cleanest line of all: **3.30 ms per card with every residual under 1.44 ms**.
So each topology appears to have a floor, and a boot adds 0 to 9.5 ms of delay on top of it.

Against that line the single 5:1 boot sits **+0.8 ms**, i.e. it already looks like a clean boot.
So: **the repeat will land between 218 and 222 ms (481 to 491 tokens/s per card), with about
70% confidence it is within 2 ms of the 219.5 already measured, and it is unlikely to come in
materially faster.**

- **≥ 225 ms** — 219.5 was the clean boot and this one is slow; take the faster, nothing changes.
- **≤ 216 ms** — the informative surprise: 219.5 was itself slow, true 5:1 is faster than
  recorded, its per-card throughput goes above 490, and the top of the plateau is **sharper**
  than the write-up currently says rather than flatter.
- **217 to 224 ms** — 5:1 is confirmed as measured and the plateau top stands.

### A result with the wrong sign needs a correctness check before an explanation

Recorded from the box thread, which nearly lost an arm to it tonight: graph mode on the FFN
side came out **5.4x faster** where the prediction was that padding would make it ~3x slower.
Token counts were internally consistent, so it was not the old counting artefact — but a
captured graph replaying a stale activation buffer instead of waiting for the exchange would
look exactly the same, and nothing in that arm checked what was actually generated.

The general rule, which belongs beside the one about cheap cells: **when a measurement comes
back with the opposite sign to the prediction, the first move is to verify the measurement is
measuring what it claims, not to find a mechanism for it.** A wrong-signed result is far more
often an instrument fault than a discovery, and writing the explanation first is how the fault
gets published.

For this work specifically: **nothing in the cost model may use that 5.4x until the output is
diffed against eager.** Graph mode would change the fixed term, which is 83% of the step, so it
would move every number in this file — which is exactly why it cannot be taken on trust.

### Which boot belongs in the paper

The treatments give 4.15 ms per card (preferring the repeat at 3:1), 3.67 (mean of each pair)
or 3.30 (fastest of each). They answer different questions and the paper should say which it is
asking: **the mean is what a deployment gets**, since a real deployment draws whichever boot it
draws, and **the fastest is what the hardware can do.** No conclusion here changes between them.
State which is being quoted each time, and state the boot count per cell, since the difference
between 4.15 and 3.30 is a choice only a reader who knows that 2:1 and 5:1 were single boots
can check.

## Outcome: the 5:1 repeat — 0.6 ms over the band

Registered 218–222 ms, ~70% confidence within 2 ms of 219.5, with ≥225 meaning "this boot is
the slow one" and ≤216 the informative surprise. **Measured 222.6 ms** — 0.6 ms past the top
edge, well inside the 225 ms threshold. Not a clean hit and not a miss; nothing in the
conclusions moves, and the one-sided-offset reasoning that produced the band held up, since the
repeat came in slower rather than faster as predicted.

5:1 now has two boots, which was the point: it had been carrying the most weight as the former
nominal top while resting on one. **Only 2:1 is still a singleton**, and it is the least
load-bearing cell — 16% below the plateau and far from any claimed optimum. Worth a repeat only
if the box is otherwise idle, because it anchors the size of the rise into the plateau: a 5%
boot offset there would move "+17% from 2:1 to 4:1" to roughly +12% or +22%.

Five registrations now: two hits (the latency floor, the 3:1 repeat), two near misses by under
1 ms (5:1 and its repeat), one miss (the first 3:1 cell, where the repeat showed the
measurement was at fault rather than the prediction).
