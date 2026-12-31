# Measurement harness

See the [Ascend motivation runner](motivation/README.md) for the cache
controls, experiment grids, pilot and resume commands.

Everything the elastic-scaling measurements report is derived from run files in
one schema. `SCHEMA.md` is that schema and is the interface between the load
generator and the analysis; neither side may change it alone.

- `replay.py` — open-loop trace replay against an OpenAI-compatible endpoint.
  Streams, records a timestamp per output token, and can fire `/scale_elastic_ep`
  mid-run so a resize lands inside a measured window. Writes one JSONL per run.
- `analyze.py` — derives TTFT, TPOT, throughput, goodput, SLO attainment and the
  resize windows from those files. Every definition lives here and nowhere else.

A run that could not keep up with its own trace measured the generator rather
than the server, so `t_arrival` and `t_sent` are both on every request record
and `analyze.py` flags a run whose p99 lag exceeds 50 ms.

```bash
python3 bench/replay.py --system afd_elastic --topology attention=2,ffn=2 \
    --model qwen3-moe --rate 8 --duration 600 \
    --scale ffn:1@120 --scale ffn:2@360 \
    --out runs/afd-elastic-qwen3-poisson8.jsonl
python3 bench/analyze.py runs/afd-elastic-qwen3-poisson8.jsonl
python3 bench/analyze.py --series 1.0 runs/afd-elastic-qwen3-poisson8.jsonl
```
