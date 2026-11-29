#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
# 保存済みログだけで集計。推論を実行せず、元CSVも変更しない。
exec python3 -B -m support summarize "$@"
