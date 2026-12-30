#!/usr/bin/env bash
# Build the HIXL one-sided READ probe. No NPU needed to compile.
set -euo pipefail

ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
INC="${ASCEND_HOME}/include"
LIB="${ASCEND_HOME}/lib64"

if [ ! -d "${INC}/hixl" ]; then
  echo "no hixl headers under ${INC} -- this CANN does not ship HIXL" >&2
  exit 1
fi

# -lmetadef carries ge::AscendString's constructor, which hixl_types.h uses.
# -w silences CANN's own deprecation pragmas, which are not ours to fix.
set -x
g++ -std=c++17 -O2 -w -o hixl_read_probe hixl_read_probe.cpp \
  -I"${INC}" -I"${INC}/external" \
  -L"${LIB}" -lcann_hixl -lascendcl -lmetadef -Wl,-rpath,"${LIB}"
