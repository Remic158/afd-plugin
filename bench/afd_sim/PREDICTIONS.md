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
