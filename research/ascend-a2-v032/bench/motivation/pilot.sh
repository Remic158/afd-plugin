#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

# No hardware access unless --run is explicit.
set -eu
cd "$(dirname -- "$0")"
if [[ $# -gt 1 || ( $# == 1 && $1 != --run ) ]]; then
  echo "Usage: bash pilot.sh [--run]" >&2
  exit 2
fi
for study in smoke cache m1 m2 m3 m4; do
  echo "=== $study ==="
  bash start.sh "$study" --pilot "$@"
done
