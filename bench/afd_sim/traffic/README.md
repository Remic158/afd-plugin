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
```

`loaders.py` reduces each trace to `(t_seconds, prompt_tokens, output_tokens)`
triples; `replay.py` scores a topology against an arrival sequence the same
way `ratio.py` scores Poisson ones, using `analyze.meets_slo`.

## What each script found (2026-12-30), full detail in TRAFFIC.md

- `real_window_sweep.py`: at Azure's real prompt sizes (median ~1,000 tokens,
  far above the 128 used in every hardware benchmark in this project), TTFT
  attainment never reaches 95% at any topology up to 12:1 -- chunked
  prefill against the 256-row dispatch cap is the bottleneck, not the ratio.
- `burstiness_control.py`: holding rate and request-size sample fixed and
  varying only arrival-time shape, the per-card-optimal topology barely
  moves (A=7-8 throughout), but the smallest deployment reaching 95%
  attainment goes from A=8 (Poisson) to beyond A=12 (the trace's own,
  heavier-tailed timing). Burstiness mostly changes how big the pool must
  be, not which split is most efficient once it is that big.
- A=7 and above are model extrapolation: the box cannot form an 8-rank
  group (see `../afd-ratio-simulator.md` / `../RATIO.md`), so every number
  at A>=7 should be read as the model's extrapolation, not a testbed point.
