#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

# Constant-batch calibration bursts for the topology that is up right now.
#
#   bench/afd_sim/sweep.sh ATTENTION FFN OUT_DIR
#
# Each condition sends ATTENTION*batch identical requests at t=0 and lets them
# decode together, so the step load is known. Override BATCHES, CONTEXTS,
# OUTPUT_TOKENS, MODEL or ENDPOINT through the environment.
#
# The server needs max-num-seqs >= the largest batch, max-num-batched-tokens
# large enough to prefill the burst while its first requests still decode, and
# the same flags at every topology.
set -euo pipefail

attention=$1 ffn=$2 out=$3
bench=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
for batch in ${BATCHES:-1 16 128}; do
  for context in ${CONTEXTS:-128 1024}; do
    name="sweep-${attention}a${ffn}f-b${batch}-c${context}"
    burst=$(mktemp)
    for ((i = 0; i < attention * batch; i++)); do echo 0; done > "$burst"
    python3 "$bench/replay.py" --system afd_elastic \
      --endpoint "${ENDPOINT:-http://127.0.0.1:8000}" \
      --model "${MODEL:-qwen3-moe}" \
      --topology "attention=${attention},ffn=${ffn}" \
      --trace "$burst" --duration 1 \
      --prompt-tokens "$context" --output-tokens "${OUTPUT_TOKENS:-160}" \
      --notes "calibration burst, batch ${batch} per attention rank" \
      --out "$out/$name.jsonl"
    rm -f "$burst"
  done
done
