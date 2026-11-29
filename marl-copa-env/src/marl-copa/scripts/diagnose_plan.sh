#!/usr/bin/env bash
# Plan diagnostic of trained checkpoints (see dycon/diagnose_plan.py): plan-row entropy, same dominant role,
# failed-defence split and L_MI at the chosen checkpoints. No training; writes nothing unless --output / --json.
#   bash scripts/diagnose_plan.sh --runs tr_A1 tr_Bego1                      # step-5M and final checkpoints, 64 val episodes
#   bash scripts/diagnose_plan.sh --runs TAG/dycon/seed1003 --steps 1000000 last --episodes 32 --output docs/diagnosis_plan.md
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container. Uses the GPU (--device cpu to avoid it).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.diagnose_plan "$@"
fi
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
exec docker exec -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.diagnose_plan "$@"
