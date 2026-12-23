#!/usr/bin/env bash
# Train DyCon seeds (and optionally baselines) in parallel on the GPU. --tag TAG is REQUIRED:
# results go to <results root>/TAG/ (results/<date>_dycon/data or $DYCON_RESULTS_ROOT) (an existing TAG is refused).
# Default: method dycon, seeds of dycon/config/dycon.yaml (1001 1003 1005 1007 1009, 5 at a time), observation mode A.
#   bash scripts/dycon_train.sh --tag TAG
#   bash scripts/dycon_train.sh --tag TAG --seeds 1001 --total_steps 1000000
#   bash scripts/dycon_train.sh --tag TAG_B --obs-mode B --fov-deg 120 --fov-range-m 1.5
#   bash scripts/dycon_train.sh --tag TAG_Bego --obs-mode B --ego
#   bash scripts/dycon_train.sh --tag TAG --methods dycon aqmix copa
# Any dycon.train flag is forwarded to every run. Watch: bash scripts/dashboard.sh
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container.
# All commands: docs/COMMANDS.md
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.run_seeds "$@"
fi
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)
exec docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.run_seeds "$@"
