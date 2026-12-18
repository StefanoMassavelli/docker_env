#!/usr/bin/env bash
# Train DyCon v4 seeds in parallel on the GPU (5 seeds of the config, at most 5 at a time). --tag TAG is REQUIRED:
# results go to <results root>/TAG/ (results/<date>_v4/data or $DYCON_RESULTS_ROOT) (an existing TAG is refused). Design: dycon4/README.md
#   bash dycon4/scripts/train_v4.sh --tag tr_A_v4
#   bash dycon4/scripts/train_v4.sh --tag tr_Bego_v4 --obs-mode B --ego
#   bash dycon4/scripts/train_v4.sh --tag tr_A_v4_cenc --config my_v4_variant.yaml   (own config: must set v4.enabled: true)
# Any dycon.train flag is forwarded to every run. Do not start it while another campaign uses the GPU (5 trainings max).
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon4.run_seeds "$@"
fi
source "$PROJECT_ROOT/../../docker/common.sh"
require_docker
require_container
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)
exec docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon4.run_seeds "$@"
