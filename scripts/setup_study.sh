#!/bin/bash
# One-time setup. Does not start a server or open the camera.
set -euo pipefail
STUDY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$STUDY_ROOT"

if [[ "${1:-}" == "--demo" ]]; then
  STUDY_DEMO=1
  shift
else
  STUDY_DEMO=0
fi
if [[ $# -ne 0 ]]; then
  echo "Usage: ./scripts/setup_study.sh [--demo]" >&2
  exit 2
fi

if [[ ! -x .venv/bin/python ]]; then
  if ! command -v python3.12 >/dev/null 2>&1; then
    echo "Install Python 3.12 first (macOS with Homebrew: brew install python@3.12)." >&2
    exit 1
  fi
  python3.12 -m venv .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use a Python 3.12 .venv for the validated study setup"'

if [[ "$STUDY_DEMO" == 1 ]]; then
  .venv/bin/python -m pip install -r requirements.txt
  echo "Demo ready. Run ./scripts/start_study.sh --demo"
else
  if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Live tracking requires native Apple Silicon macOS. Use --demo for a model-free UI preview." >&2
    exit 1
  fi
  command -v git >/dev/null 2>&1 || { echo "Install Git / Xcode Command Line Tools first." >&2; exit 1; }
  .venv/bin/python -m pip install -r requirements-live.txt
  PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.setup_study
  echo "Live setup ready. Run ./scripts/start_study.sh"
fi
