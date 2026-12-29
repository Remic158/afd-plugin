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
