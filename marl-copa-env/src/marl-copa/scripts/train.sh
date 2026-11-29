#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
# 引数なしでは短時間テスト。通常実験: --config configs/experiment.yaml
if [ "$#" -eq 0 ]; then
  set -- --config configs/smoke.yaml
fi
exec python3 -B -u -m support train "$@"
