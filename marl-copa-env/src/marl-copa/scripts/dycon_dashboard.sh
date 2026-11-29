#!/usr/bin/env bash
# Orange live dashboard of the CURRENT DyCon launch: http://localhost:8088
# (the container uses --network host, so the host browser reaches it directly).
#   bash scripts/dycon_dashboard.sh             # follows the newest launch (switches automatically)
#   bash scripts/dycon_dashboard.sh TAG         # shows results/TAG only
#   bash scripts/dycon_dashboard.sh TAG 8090    # other port
# Every value on the page is explained in dycon/README-Values.md.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
ARGS=()
if [ "${1:-}" != "" ]; then ARGS+=(--run "$1"); fi
if [ "${2:-}" != "" ]; then ARGS+=(--port "$2"); fi
exec python3 -B -u -m dycon.dashboard "${ARGS[@]}"
