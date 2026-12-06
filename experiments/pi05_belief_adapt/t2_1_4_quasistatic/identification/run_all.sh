#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"

# The host matplotlib 3.6.3 is ABI-incompatible with numpy 2.5.1. If the
# default interpreter cannot import matplotlib, fall back to the local
# plotting venv used for this run (if it exists).
if ! "$PY" -c "import matplotlib" >/dev/null 2>&1; then
  if [ -x /tmp/t214plotenv/bin/python ]; then
    PY=/tmp/t214plotenv/bin/python
  else
    echo "ERROR: $PY cannot import matplotlib; set PY to a NumPy-2-compatible" >&2
    echo "       matplotlib environment (see README.md)." >&2
    exit 2
  fi
fi

"$PY" "$HERE/run_integrity.py"
"$PY" "$HERE/run_physics.py"
"$PY" "$HERE/run_identification.py"

if [ -f "$HERE/../../../../docs/T2.1.4_IDENTIFICATION_REPORT.md" ]; then
  "$PY" "$HERE/make_sha256sums.py"
fi
