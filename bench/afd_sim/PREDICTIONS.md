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
