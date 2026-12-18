#!/usr/bin/env bash
# Aggregate the final evaluations over seeds: mean +/- std of the per-seed means, for every method with
# finished, evaluated runs. Writes <results root>/aggregate_final_eval_<set>_<ckpt>.json / .csv.
#
#   bash scripts/aggregate_final_eval.sh                          # set S5, checkpoint best
#   bash scripts/aggregate_final_eval.sh --set D3to5 --ckpt last
#   bash scripts/aggregate_final_eval.sh --tags A_run1 B_run1     # only these launches
#
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.aggregate_final_eval "$@"
fi
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)
exec docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.aggregate_final_eval "$@"
