#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

# Constant-batch calibration bursts for the topology that is up right now.
#
#   bench/afd_sim/sweep.sh ATTENTION FFN OUT_DIR
#
# Each condition is BATCH:PROMPT:OUTPUT. It sends ATTENTION*BATCH identical
# requests at t=0 and lets them decode together, so the step load is known.
# Override CONDITIONS, MODEL or ENDPOINT through the environment.
#
# The A2 dispatch operator takes at most 256 rows per rank, so prompts prefill
# 256 tokens a step at best. OUTPUT must outlast the prefill of the whole burst,
# or the batch is never full: 128:1024:160 yields no usable step at all. The
# long 128:128:1000 run covers context instead, growing it as it decodes.
#
# The first condition repeats at the end to show drift within the sweep.
# Server flags, the same at every topology: max-num-seqs 128,
# max-num-batched-tokens 256. About 7 minutes at 0.27 s per step.
set -euo pipefail

attention=$1 ffn=$2 out=$3
bench=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
default="1:128:160 1:256:8 1:1792:8 16:1024:160 128:128:1000 1:128:160"
index=0
for condition in ${CONDITIONS:-$default}; do
  IFS=: read -r batch prompt output <<< "$condition"
  index=$((index + 1))
  name="sweep-${attention}a${ffn}f-${index}-b${batch}-p${prompt}-o${output}"
  burst=$(mktemp)
  for ((i = 0; i < attention * batch; i++)); do echo 0; done > "$burst"
  python3 "$bench/replay.py" --system afd_elastic \
    --endpoint "${ENDPOINT:-http://127.0.0.1:8000}" \
    --model "${MODEL:-qwen3-moe}" \
    --topology "attention=${attention},ffn=${ffn}" \
    --trace "$burst" --duration 1 --ignore-eos \
    --prompt-tokens "$prompt" --output-tokens "$output" \
    --notes "calibration burst, batch ${batch} per attention rank" \
    --out "$out/$name.jsonl"
  rm -f "$burst"
done
