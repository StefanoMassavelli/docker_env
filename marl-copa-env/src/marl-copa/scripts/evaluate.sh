#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
# --experiment results/<実験ID> を指定。GIF有効時は必要ならXvfbを自動起動。
if [ -z "${DISPLAY:-}" ] && command -v xvfb-run >/dev/null 2>&1; then
  exec xvfb-run -a env LIBGL_ALWAYS_SOFTWARE=1 python3 -B -u -m support evaluate "$@"
fi
exec python3 -B -u -m support evaluate "$@"
