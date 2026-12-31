# Run-record schema (v1)

The only interface between the two halves of the measurement work: the load
generator writes it, the analysis and plotting read it. Agree this before
either side writes code; change it only by bumping `schema` and saying so here.

One **JSONL file per run**, named `<run_id>.jsonl`. Every line is one JSON
object with a `type` field. Lines are appended as they are known, so a run that
dies half way still leaves a valid, readable file.

## Time

- One clock for the whole file: a **monotonic** clock on the generator host.
- Every `t*` field is **seconds since t0**, a float, where t0 is the generator's
  own start. `t0_unix` on the run record maps t0 to wall-clock time once, so two
  files can be lined up against each other and against a server log.
- Never write wall-clock timestamps on per-request fields. NTP steps mid-run
  have ruined this kind of measurement before.

## 1. `run` — exactly one, and it must be the first line

```json
{
  "type": "run",
  "schema": 1,
  "run_id": "2026-12-30T10-04-02Z-afd-elastic-qwen3-poisson8",
  "t0_unix": 1767088842.117,
  "system": "afd_elastic",
  "topology": {"attention": 2, "ffn": 2},
  "model": "Qwen3-30B-A3B",
  "served_model_name": "qwen3-moe",
  "dtype": "bfloat16",
  "max_model_len": 2048,
  "endpoint": "http://127.0.0.1:8000",
  "hardware": {"soc": "ascend910b2", "cards": 8, "cards_in_use": 4},
  "versions": {
    "vllm": "0.32.0",
    "vllm_ascend": "bd42eea0",
    "afd_plugin": "3c93a2a8",
    "cann": "9.3.0.P253"
  },
  "trace": {"name": "poisson", "rate_rps": 8.0, "duration_s": 600, "seed": 7,
            "prompt_tokens": 512, "output_tokens": 128},
  "slo": {"ttft_s": 1.0, "tpot_s": 0.05},
  "notes": "free text"
}
```

- `system` is the comparison axis and must be one of
  `colocated` · `pd` · `afd` · `afd_elastic`.
- `topology` keys follow the system: `{"attention": N, "ffn": M}` for AFD,
  `{"prefill": N, "decode": M}` for PD, `{"dp": N}` for colocated. It records the
  topology **at t0**; later changes are `event` records, not edits to this line.
- `trace.prompt_tokens` / `output_tokens` may be a number for a fixed shape or
  the name of a distribution; per-request truth is on each `request` record.
- `drain_before_run` records whether the engine was empty when the run started:
  `{"waited_s": 12.0, "drained": true}`. Killing a client does not abort what
  the engine already admitted, so a run that starts behind a backlog measures
  the previous run. `drained: false` means the wait timed out and the run is
  suspect; the analysis should say so rather than average it in.

## 2. `request` — one per request, written when it finishes

```json
{
  "type": "request",
  "id": "r000417",
  "t_arrival": 52.1000,
  "t_sent": 52.1043,
  "t_first_token": 52.9871,
  "t_last_token": 59.2210,
  "token_times": [52.9871, 53.0402, 53.0931],
  "prompt_tokens": 512,
  "output_tokens": 128,
  "status": "ok",
  "http_status": 200,
  "error": null
}
```

- `t_arrival` is when the trace says the request *should* have gone out;
  `t_sent` is when it did. **Both, always.** Their difference is how far the
  generator fell behind, and a run where it grows is a run that measured the
  client rather than the server. The analysis side must reject or flag a run
  whose p99 of `t_sent - t_arrival` exceeds 50 ms.
- `token_times` holds one entry per output token, the first equal to
  `t_first_token`. This is the only way to see a stall inside a resize window,
  which is the whole point of the exercise, so streaming must be on.
- `status` is one of `ok` · `error` · `timeout` · `refused` · `cancelled`.
  A request that got some tokens and then broke is `error` with the timestamps
  it managed, not a dropped line.
- Derived quantities are **not** stored: TTFT is `t_first_token - t_sent`, TPOT
  is `(t_last_token - t_first_token) / (output_tokens - 1)`, and queue lag is
  `t_sent - t_arrival`. Computing them in one place keeps the two halves from
  disagreeing about definitions.

## 3. `event` — control-plane actions, the thing requests get aligned to

```json
{"type": "event", "name": "scale_begin", "t": 120.004, "role": "ffn",
 "from_size": 2, "to_size": 1}
{"type": "event", "name": "scale_end", "t": 258.912, "role": "ffn",
 "from_size": 2, "to_size": 1, "http_status": 200,
 "message": "Scaled ffn to 1 data parallel engines"}
```

- `name` is one of `scale_begin` · `scale_end` · `note`.
- A resize is always a **pair** sharing `role`, `from_size` and `to_size`. The
  window is the span between them, and it is what every goodput and
  SLO-attainment time series is plotted against.
- `note` carries a free-text `message` for anything a human did mid-run.

## 4. `sample` — optional, periodic deployment state

```json
{"type": "sample", "t": 121.000,
 "metrics": {"num_requests_running": 14, "num_requests_waiting": 203,
             "gpu_cache_usage_perc": 0.71}}
```

Scraped from the server's `/metrics`, verbatim keys. Useful for showing that a
drain really did empty the engine, and harmless to omit.

## Conventions that are part of the contract

1. **Open loop.** Arrivals come from the trace, never from the previous
   response. A closed-loop generator cannot show a queue building during a
   resize, which is the effect being measured.
2. One run, one file, one `system`, one topology at t0. Comparisons happen in
   the analysis, never inside a file.
3. Append-only, flushed per line.
4. Unknown fields are ignored by readers, so either side may add one without
   breaking the other. Removing or renaming a field needs a `schema` bump.
5. The run is identified by `run_id` alone; the filename is a convenience.

## Motivation replay metadata

The optional `trace.prompt_seed` identifies the prompt stream separately
from the arrival seed. It defaults to the arrival seed. New samples sum
queue depth and prefix counters across engines and use the maximum GPU
cache utilization. The runner stores the effective cache mode, counter
snapshots and validation decisions beside each [run](motivation/README.md).
