#!/bin/bash
# Resolve the project directory even when launched from another directory.
set -euo pipefail
STUDY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$STUDY_ROOT"
if [[ ! -x .venv/bin/python ]]; then
  echo "Run ./scripts/setup_study.sh first (or add --demo for a model-free preview)." >&2
  exit 1
fi
if [[ "${1:-}" == "--demo" ]]; then
  shift
  exec .venv/bin/python -m tools.run_experiment --config configs/study_live_meal.yaml --mode dry-run "$@"
fi
export PYTORCH_ENABLE_MPS_FALLBACK=0
.venv/bin/python -m tools.setup_study --check
exec .venv/bin/python -m tools.run_experiment --config configs/study_live_meal.yaml --mode webcam --record-camera "$@"
