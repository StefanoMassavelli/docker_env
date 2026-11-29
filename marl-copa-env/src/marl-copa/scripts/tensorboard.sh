#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
# 第1引数を実験ディレクトリに変更。追加のTensorBoard引数も指定可能。
LOG_DIR="${1:-results}"
if [ "$#" -gt 0 ]; then shift; fi
exec tensorboard --logdir "$LOG_DIR" --port 6006 "$@"
