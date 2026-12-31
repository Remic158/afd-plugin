# Real-trace replay

Replays public serving traces through the calibrated step-cost model (not
synthetic Poisson arrivals) to ask: does the per-card-optimal A:F topology
move with real traffic, or does the total deployment size move instead?
Full write-up: [`../../TRAFFIC.md`](../TRAFFIC.md).

Neither trace is vendored in this repo (a few hundred KB to ~50 MB; keep the
repo small). Fetch them yourself:

```bash
# Azure LLM Inference Trace 2023 (conv), ISCA'24 Splitwise paper
git clone --filter=blob:none --sparse https://github.com/Azure/AzurePublicDataset.git
cd AzurePublicDataset && git sparse-checkout set data
# -> data/AzureLLMInferenceTrace_conv.csv

# BurstGPT_1 (61 days, ChatGPT+GPT-4 production mix)
git clone --filter=blob:none --sparse https://github.com/HPMLL/BurstGPT.git
cd BurstGPT && git sparse-checkout set data
# -> data/BurstGPT_1.csv
```

## Use

```bash
# recalibrate on post-connector-fix data first (see ../README.md); then:
python3 -m afd_sim.traffic.real_window_sweep \
    --costs costs_postfix.json \
    --azure /path/AzureLLMInferenceTrace_conv.csv \
    --burstgpt /path/BurstGPT_1.csv \
    --out results.json

python3 -m afd_sim.traffic.burstiness_control \
    --costs costs_postfix.json --burstgpt /path/BurstGPT_1.csv \
    --start 885600 --end 889200 --scale 24 \
    --out burstiness_sweep.csv

# size-carrying hardware-confirmation traces (the original hw_confirm_*.txt
# files carry arrival times only; this rebuilds the same windows with their
# real per-request sizes attached, now that replay.py --trace accepts them):
python3 -m afd_sim.traffic.sized_hw_traces \
    --burstgpt /path/BurstGPT_1.csv --azure /path/AzureLLMInferenceTrace_conv.csv \
    --poisson-times hw_confirm_poisson_timing.txt --out-dir .
```

`loaders.py` reduces each trace to `(t_seconds, prompt_tokens, output_tokens)`
triples; `replay.py` scores a topology against an arrival sequence the same
way `ratio.py` scores Poisson ones, using `analyze.meets_slo`.

## What each script found (2026-12-30), full detail in TRAFFIC.md

- `real_window_sweep.py`: at Azure's real prompt sizes (median ~1,000 tokens,
  far above the 128 used in every hardware benchmark in this project), TTFT
  attainment never reaches 95% at any topology up to 12:1 -- chunked
  prefill against the 256-row dispatch cap is the bottleneck, not the ratio.
  Repeated at native BurstGPT request sizes across all 1,463 full hours:
  79% never reach 95% either -- the same cap, not a one-trace artifact.
- `burstiness_control.py`: **its "per-card-optimal topology barely moves"
  reading is retracted.** It replays one window's *fixed* arrival count
  across topologies, which conflates "how big the pool must be for this
  window's own demand" with the ratio question once that demand saturates.
  Kept for the method lesson, not for the result.
- `saturated_shape_sweep.py` (the fix): binary-searches each topology's own
  sustained rate at 95% attainment, per arrival shape (Poisson/clustered/
  real timing) -- the same method `ratio.py` uses for Poisson, applied to
  the other two. Finding: **burstier shapes genuinely push the per-card
  efficient ratio wider**, holding the same request-size sample. Poisson
  reproduces `RATIO.md`'s plateau (peaks near A=5, flat after); clustered
  and real BurstGPT timing show no plateau within A=12 -- their efficient
  ratio sits at or past the widest this box can form.
- The hourly pool-size-over-time run (fixed 128/32 tokens, native BurstGPT
  timing, all 1,463 hours) shows the needed pool tracking real rate spikes
  directly -- mostly 1 card, up to 3 at the busiest hours.
- A=7 and above is model extrapolation: the box cannot form an 8-rank
  group (see `../afd-ratio-simulator.md` / `../RATIO.md`), so every number
  at A>=7 should be read as the model's extrapolation, not a testbed point.
