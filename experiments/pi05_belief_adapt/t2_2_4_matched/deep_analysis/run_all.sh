#!/usr/bin/env bash
# Reproduce the T2.2.4 deep attribution analysis.
# No retraining and no model inference: only stored JSON/CSV and stored test targets.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
cd "$REPO"

python3 "$HERE/run_deep_analysis.py"
python3 "$HERE/verify_outputs.py"
python3 "$HERE/make_sha256sums.py"
