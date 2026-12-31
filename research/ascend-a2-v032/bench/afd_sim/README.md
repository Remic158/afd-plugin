# AFD ratio simulator

Predicts goodput and SLO attainment at Attention:FFN ratios the 8-card testbed
cannot reach. **It contains no measured numbers and no defaults.** Every cost is a
named parameter that is unset until calibration fits it; a run that needs an unset
one refuses to start.

## Research files

- [Calibration and predictions](PREDICTIONS.md)
- [Ratio sweep](RATIO.md)
- [Trace replay instructions](traffic/README.md)
- [Traffic results and measurement caveats](TRAFFIC.md)
- [Plotting script](../../figures/traffic-shift/plot.py) and [figure data](../../figures/traffic-shift/data)

Run the CPU tests from the repository root with the following commands.

```bash
cd research/ascend-a2-v032/bench
python -m pytest afd_sim/tests
```

## Model

Synchronous AFD runs every Attention rank in lockstep, so one iteration costs

    step = step_fixed_s
         + ffn_row_s      * rows_total / F
         + expert_touch_s * distinct experts touched / F
         + attn_context_s * KV tokens on the busiest Attention rank
         + attn_row_s     * rows on the busiest Attention rank
         + ffn_shard_s    / F
         + ffn_pool_s     + ffn_pool_row_s * rows_total      (only when F > 1)
         + ffn_card_s     * F
         + attn_card_s    * A

`serve.py` drives that step cost with open-loop arrivals, FCFS admission, chunked
prefill and the engine's own limits, and writes the harness's run format, so
`analyze.py` scores simulated and measured runs with the same code.

Stage times add because the measured deployment does not overlap microbatches.
Per-role timers at 2:2 confirm it: each role sits inside its own collective
waiting for the other, so neither overlaps the other's work. Measured, not
assumed.
`Pipeline.OVERLAP` takes the slowest stage instead, which is the model of
arXiv 2601.21351; it covers saturated throughput only.

The `ffn_pool` terms are an operator-selection rule, not a property of AFD. With
two or more FFN cards vllm-ascend all-gathers every row and its router logits
across the pool and reduce-scatters the result, each layer; one card skips it.
Each card then runs only the token-expert pairs it owns, so expert compute still
divides by F. On A2 the same code switches to MC2 at 16 or more FFN cards with at
most 24 experts each, so nothing fitted here carries over to that size.

## Use, from `bench/`

```bash
# 1. Would this sweep separate the parameters, and how small a slope can it see?
python3 -m afd_sim.plan --topology 2:2 --topology 4:2 --topology 2:1 \
    --topology 4:1 --topology 4:4 --batch 1 --batch 16 --batch 128 \
    --context 208 --context 1024 --noise 0.003
# 2. On the box, once per topology:
afd_sim/sweep.sh 2 2 runs/sweep
# 3. Fit, keeping 7:1 out so it tests the extrapolation:
python3 -m afd_sim.calibrate runs/sweep/*.jsonl --holdout 7:1 --out costs.json
#    probe.py sweeps (.json, --topology attention=2,ffn=2) load too, more coarsely.
# 4. Predict:
python3 -m afd_sim.ratio --costs costs.json --topology 7:1 --topology 9:1 ...
```

## Reading the output

- `lumped`: measured, but the data cannot tell it from the parameters named.
- `not distinguishable from zero`: widen the sweep before relying on it.
- `extrapolated`: load quantities outside the calibrated range. Any ratio past
  7:1 is always listed; the 7:1 holdout error is the evidence for trusting it.

## Known limits

- Rows and context are assumed evenly spread over Attention ranks when fitting.
- Prefill steps use the coefficients fitted on decode steps; check the simulated
  TTFT against a measured run before quoting one.
- The same topology has measured up to 5% apart between runs, so a card-count
  effect needs a within-run comparison, and fitted errors understate that drift.
- `--ttft-overhead` (first-token time beyond the prefill steps) is an input.
- The experts-touched term assumes uniform routing over Qwen3-30B-A3B's 128 experts.
- Expert load imbalance, preemption and resizes are not modelled.
