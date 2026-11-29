#!/usr/bin/env bash
# Calibration drift of the plan losses (L_div / L_cap / L_ent) from a run's metrics.csv, also mid-training
# (see dycon/plan_ratios.py). Value and gradient ratios to |L_TD|; an active term outside 1-30 % is flagged DRIFT.
#   bash scripts/plan_ratios.sh --run TAG                         # every DyCon seed of results/TAG, at 1M and at the last step
#   bash scripts/plan_ratios.sh --run TAG/dycon/seed1003 --at 200000 1000000 last --window 50000
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container. Read-only.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.plan_ratios "$@"
fi
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
exec docker exec -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.plan_ratios "$@"
