#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

# Run from any directory on the original Ascend host.
set -e
here="$(cd -- "$(dirname -- "$0")" && pwd)"
# shellcheck source=/dev/null
source /data/afd032/env.sh
cd "$here"
exec /data/afd032/venv/bin/python -u run.py "$@"
