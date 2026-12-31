#!/usr/bin/env bash
# Run the probe: owner on one card, reader on another, same host.
#   ./run_probe.sh [owner_device] [reader_device] [bytes] [iters]
# Needs two free NPUs. Writes logs beside the binary.
set -euo pipefail

OWNER_DEV="${1:-6}"
READER_DEV="${2:-7}"
BYTES="${3:-9437184}"      # one Qwen3 expert-layer tensor, 9 MiB
ITERS="${4:-5}"
PORT="${PORT:-40291}"
IP="${IP:-127.0.0.1}"
HS="/tmp/hixl_probe_$$"

rm -f "${HS}.ready" "${HS}.done"
here="$(cd "$(dirname "$0")" && pwd)"

ASCEND_RT_VISIBLE_DEVICES="${OWNER_DEV}" "${here}/hixl_read_probe" \
  --role server --ip "${IP}" --port "${PORT}" --device 0 \
  --bytes "${BYTES}" --handshake "${HS}" > "${here}/owner.log" 2>&1 &
owner_pid=$!

ASCEND_RT_VISIBLE_DEVICES="${READER_DEV}" "${here}/hixl_read_probe" \
  --role client --ip "${IP}" --port "${PORT}" --device 0 \
  --bytes "${BYTES}" --iters "${ITERS}" --handshake "${HS}" > "${here}/reader.log" 2>&1
reader_rc=$?

wait "${owner_pid}" || true

echo "=== owner.log ==="
cat "${here}/owner.log"
echo "=== reader.log ==="
cat "${here}/reader.log"
echo "reader rc=${reader_rc}"
exit "${reader_rc}"
