#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
if [[ ! -f .runtime/activate-sam.sh ]]; then
  echo "Run python3 scripts/setup_legacy.py first." >&2
  exit 1
fi
source .runtime/activate-sam.sh
exec .venv-sam/bin/python -u -m experiments.sam_hypothesis "$@"
