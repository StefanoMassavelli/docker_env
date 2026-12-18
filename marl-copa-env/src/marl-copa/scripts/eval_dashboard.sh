#!/usr/bin/env bash
# Dashboard of the FINAL-EVALUATION metrics only (separate from the training dashboard; no TensorBoard;
# no training run needed). Default http://localhost:8090 (the next free port is used if busy).
#
#   bash scripts/eval_dashboard.sh                    # all evaluations of the results root (results/<date>_dycon/data)
#   bash scripts/eval_dashboard.sh --port 8095
#   bash scripts/eval_dashboard.sh --run T_run3       # only these runs (tags, or seed ids TAG/dycon/seed1001)
#   bash scripts/eval_dashboard.sh --logdir ablations/v4.2/noGRU/data  # another data folder (holds <TAG>/ runs)
#   --no_browser: do not open the browser (host only)
#
# Works on the HOST (runs inside the copa_lab_rtx50 container, opens the host browser) and INSIDE the container.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
ARGS=(); OPEN_BROWSER=1
for arg in "$@"; do if [[ "$arg" == --no_browser ]]; then OPEN_BROWSER=0; else ARGS+=("$arg"); fi; done
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.eval_dashboard "${ARGS[@]}"
fi
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
STATE="$PROJECT_ROOT/results/.eval_dashboard.json"
LAUNCHED_AT="$(date +%s)"
[[ "$OPEN_BROWSER" == 1 ]] && (
  for _ in $(seq 1 30); do
    if [[ -f "$STATE" ]] && python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s["started"] >= float(sys.argv[2]) - 1 else 1)' "$STATE" "$LAUNCHED_AT" 2>/dev/null; then
      xdg-open "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["url"])' "$STATE")" >/dev/null 2>&1 || true
      exit 0
    fi
    sleep 1
  done
) &
# Stop the server inside the container whenever this script ends (a signal to the docker client alone is
# not always forwarded). Only the pid recorded by the server, and only if it still is the eval dashboard.
stop_in_container() {
  local pid
  pid="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["pid"])' "$STATE" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && docker exec "$COPA_CONTAINER" grep -qa eval_dashboard "/proc/$pid/cmdline" 2>/dev/null; then
    docker exec "$COPA_CONTAINER" kill -INT "$pid" >/dev/null 2>&1 || true
  fi
}
trap stop_in_container EXIT
trap 'exit 130' INT TERM HUP
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)
docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.eval_dashboard \
  --state_file /root/marl-copa/results/.eval_dashboard.json "${ARGS[@]}"
