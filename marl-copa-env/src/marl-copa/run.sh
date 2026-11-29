#!/usr/bin/env bash
set -euo pipefail
# 互換入口。新しいコマンドは scripts/ に集約。
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/scripts/train.sh" "$@"
