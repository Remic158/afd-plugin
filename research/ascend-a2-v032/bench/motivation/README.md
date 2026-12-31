# Ascend AFD motivation experiments

These commands target the original eight-card Qwen3-30B-A3B host and its
existing editable 0.32 installation. They leave the previous runs alone.
The standalone copy uses the same relative layout as the repository's
`bench/` directory.

## Start on the box

Use a dedicated session on the host with the NPUs attached, no active Ray
cluster or other serving jobs, and ports 8000 and 6239 free. Run from
`/data/afd032/motivation-v1/motivation` on the box.

```bash
cd /data/afd032/motivation-v1/motivation
bash pilot.sh                       # preview only
bash start.sh smoke --run           # one boot, warmup and validation
bash start.sh cache --run           # paired prefix-cache diagnostic
```

For a pilot that survives an SSH disconnect, use the following command.
The script resumes completed cases, including smoke and cache. It stops
on a failed study. Only one runner can use this box at a time.

```bash
nohup bash pilot.sh --run > "pilot-$(date +%s).log" 2>&1 < /dev/null &
```

The pilot uses seed 7 and 46 measured cases across smoke, cache and M1–M4.
Allow about 2.65 hours of arrivals plus 13 server starts, warmups, backlog
drain and shutdown. This is a diagnostic sample. Check the brackets and
failures before running all three seeds.

## Study commands

Omit `--run` to print any matrix and its offered-load time without starting
vLLM. Run studies separately to manage the rental. Full M1–M4 grids take
about 37.4 hours of arrivals before overhead or refinements.

```bash
bash start.sh m1 --run
bash start.sh m1 --refine --run
bash start.sh m2 --run
bash start.sh m3 --run
bash start.sh m4 --run
bash start.sh azure --run
```

- **Smoke** checks server startup, metrics, queue drain and streamed outputs.
- **Cache** plays the 4,516-request Poisson file twice on one 4:1 boot with
  caching off and twice on another with caching on. Repeating the exact
  prompts is intentional here. The second cache-on replay must record hits.
  This diagnoses reuse under controlled conditions. The original run used a
  different arrival order for its primer.
- **M1** runs Poisson arrivals on 4:1 and 6:1 for 180 s per point, including
  35 req/s on both. The pilot uses 30, 35 and 40 req/s.
- **M2** tests fixed request sizes under conditional Poisson arrivals,
  50% and 20% duty-cycle bursts, and scaled BurstGPT timing. Each condition
  sends the same 4,516 requests in a window of 4516/rate seconds. The complete
  trace retains the long quiet interval. The pilot tests 15 and 30 req/s.
  Multiple seeds change prompt content and synthetic timing. They reuse
  one real window, so they cannot establish generality across trace windows.
- **M3** compares 3:1 against 2:2 and 5:1 against 4:2. Prompt/output targets
  are 128/32, 128/256, 1024/32 and 512/128. The pilot uses 16 req/s for
  the short workload and 3 req/s for the other three. Compare the same
  load and shape within each card budget.
- **M4** compares static 4:1, static 6:1 and live attention 4→6→4 with
  identical arrivals over 120/180/180 s at 12/34/12 req/s. Growth and
  shrink start at 120 and 300 s. Choose rates from M1 if those defaults
  fail to separate the pools. Use a new output path when changing them.
- **Azure** replays the available sized inputs with a 256-token scheduling
  budget. **Sized BurstGPT** is optional and needs
  `hw_confirm_real_timing_sized.jsonl` from the repository's
  `bench/afd_sim/traffic/sized_hw_traces.py`. Place it alongside the timing
  files and run `bash start.sh sized --run`. The same request sizes in the
  same order are used with both timing files. The two sized studies set
  max model length to 3072 to accommodate long requests. All others use 2048.

### Custom grids and retries

```bash
bash start.sh m1 --rates 26 27 28 29 30 --seeds 7 17 27 --run
bash start.sh m2 --rates 2 4 8 --run
bash start.sh m4 --low 10 --high 32 --out /data/afd032/motivation-results/m4-10-32 --run
bash start.sh m1 --report
```

Rerun a command to retry failed or interrupted cells. A completed cell has
a validated `result.json`. Attempts have distinct timestamped folders.
The pilot and full sweep share results at identical settings. Changing the
software, duration or low/high parameters requires a fresh output directory.
Use `--refine` for one midpoint per seed and series with a monotone
pass/fail bracket wider than 0.5 req/s. Repeat to narrow it. Extend an
unbounded grid with `--rates`. Investigate nonmonotone results separately.
Missing responses, unexpected HTTP errors, p99 client lag above 50 ms,
unverified drain, cache contamination or bad scale events invalidate cells.
Three invalid cells stop a study. Startup and cache failures stop immediately.

## Controls and outputs

The launcher uses the original eager MC2 settings, including 128 sequences
per attention rank, a 256-token budget, HCCL_BUFFSIZE 512 and connector
buffer 2048. All experimental arms explicitly disable prefix caching except
the positive diagnostic. The runner checks the effective setting in the
engine log, snapshots aggregate prefix hits and queries before and after
each replay, and samples counters in flight. Missing counters are an error.
Warmups use separate prompts. Timed prompts are prepared before the clock
starts. Counts are tokenizer-dependent. Inspect recorded usage, prompt
medians and stream chunk differences before publishing TPOT.

Output lives in `/data/afd032/motivation-results/<study>/`. The manifest
records code revisions and tracked diff hashes. Inspect `boots/`, the
planned run IDs, input traces, client logs, metrics and raw JSONL to audit
each measurement. The CPU tests use a local mock streaming endpoint.

- `summary.csv` reports every validated run. Offered rate uses the arrival
  window. Throughput and goodput use the observed span through the last
  response. The joint deadline is TTFT ≤ 1.5 s and TPOT ≤ 0.4 s. Refused
  requests count as misses. Compare static goodput divided by total NPUs
  using `goodput_per_card`.
- `capacity.csv` lists the highest nominal rate passing 95% and the lowest
  failing rate per seed and configuration. A grid point is a bound.
- M4 charges active card-seconds through drain, counting the larger pool
  from scale-out request through scale-in completion. This estimates logical
  allocation, not physical billing. Compare `good_per_card_second`.
  `estimated.csv` combines the two small-pool phases and the large-pool
  high phase from static runs over a nominal 480 s. It is a counterfactual
  estimate with inherited queue effects, not a measured run or a strict bound.
