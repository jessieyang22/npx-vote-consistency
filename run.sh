#!/usr/bin/env bash
# Full pipeline. First run downloads ~600 MB of N-PX XML from EDGAR (streamed; only ~3 MB is kept).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY -m npxvote.run
$PY -m pytest -q
