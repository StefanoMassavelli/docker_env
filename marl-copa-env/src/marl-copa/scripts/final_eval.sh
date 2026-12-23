#!/usr/bin/env bash
# Final evaluation of a training launch: every seed at the same time, 1000 stored scenarios x 145 steps each
# (default set S5, checkpoint best_val). Results in <run folder>/<method>/seed<N>/evals/ (see docs/eval_metrics.md).
#
#   bash scripts/final_eval.sh --run T_run3                    # all seeds of T_run3 (dycon.paths.find_run)
#   bash scripts/final_eval.sh --run T_run3 --set D3->5 --ckpt last
#   bash scripts/final_eval.sh --list-runs
#   bash scripts/final_eval.sh                                 # the last training launch
#
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.evaluate "$@"
fi
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)
exec docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.evaluate "$@"
