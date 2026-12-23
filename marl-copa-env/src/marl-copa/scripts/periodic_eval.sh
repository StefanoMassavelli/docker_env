#!/usr/bin/env bash
# Periodic evaluation (plateau test) of the saved checkpoints of a run: final-eval procedure (greedy, stored scenarios,
# same metrics) on the first 200 scenarios of S5, one point per checkpoint. Every seed at the same time.
# Results in <results root>/<TAG>/<method>/seed<N>/periodic_eval/ (+ periodic_eval.csv); box plots in the training dashboard.
#
#   bash scripts/periodic_eval.sh --run T_run3                   # every checkpoint of every seed
#   bash scripts/periodic_eval.sh --run T_run3 --every 500000    # only steps that are multiples of 500k
#   bash scripts/periodic_eval.sh --run T_run3/dycon/seed1003 --episodes 200 --set S5
#
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.periodic_eval "$@"
fi
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)
exec docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.periodic_eval "$@"
