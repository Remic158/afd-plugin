#!/usr/bin/env bash
# Build the HIXL one-sided READ probe. No NPU needed to compile.
set -euo pipefail

ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
ARCH_DIR="$(dirname "$(find /usr/local/Ascend -maxdepth 3 -name hixl -type d -path '*/include/*' | head -1)")"
if [ -z "${ARCH_DIR}" ]; then
  echo "cannot find CANN include dir holding hixl/" >&2
  exit 1
fi
LIB_DIR="$(dirname "${ARCH_DIR}")/lib64"

echo "include: ${ARCH_DIR}"
echo "lib:     ${LIB_DIR}"

# ge_api_error_codes.h is reached as external/ge_common/..., so both the include
# root and its parent go on the path.
INCS=(-I"${ARCH_DIR}" -I"${ARCH_DIR}/hixl" -I"${ASCEND_HOME}/include" -I"${ASCEND_HOME}/include/external")
LIBS=(-L"${LIB_DIR}" -L"${ASCEND_HOME}/lib64" -lcann_hixl -lascendcl)
for extra in graph ge_common error_manager; do
  if ls "${LIB_DIR}/lib${extra}.so" "${ASCEND_HOME}/lib64/lib${extra}.so" >/dev/null 2>&1; then
    LIBS+=("-l${extra}")
  fi
done

set -x
g++ -std=c++17 -O2 -o hixl_read_probe hixl_read_probe.cpp "${INCS[@]}" "${LIBS[@]}" -Wl,-rpath,"${LIB_DIR}"
