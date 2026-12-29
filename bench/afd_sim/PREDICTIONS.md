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
