#!/usr/bin/env bash
# ONE command for the DyCon dashboard AND TensorBoard (task 7). Ctrl+C stops both.
#
#   bash scripts/dashboard.sh                      # follow the newest launch
#   bash scripts/dashboard.sh --run TAG            # one launch (TensorBoard on <results root>/TAG); TAG/<method>/seed<N> = its launch
#   bash scripts/dashboard.sh --logdir DIR         # TensorBoard on another directory
#   bash scripts/dashboard.sh --train-only         # every --train-only launch: stacked reward charts (no TensorBoard)
#   options: --port 8088 --tb_port 6006 (next free ports are used if busy) --no_browser --fps 6 --fixed_length
#
# Works on the HOST (runs the launcher inside the copa_lab_rtx50 container and opens both pages in the
# host browser) and INSIDE the container (prints the two URLs; open them in the host browser).
# All commands are argument lists; nothing is assembled into shell strings.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

if [[ -f /.dockerenv ]]; then                    # inside the container
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.launch_dashboards "$@"
fi

# On the host: reuse the container settings of docker/start.sh.
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
STATE="$PROJECT_ROOT/results/$(date +%F)_dycon/data/.dashboards.json"   # dycon.paths.results_root (2026-12-17)
LAUNCHED_AT="$(date +%s)"
OPEN_BROWSER=1
for arg in "$@"; do [[ "$arg" == --no_browser ]] && OPEN_BROWSER=0; done
# Open both URLs once the launcher has written them (newer than this command).
[[ "$OPEN_BROWSER" == 1 ]] && (
  for _ in $(seq 1 60); do
    if [[ -f "$STATE" ]] && python3 - "$STATE" "$LAUNCHED_AT" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
sys.exit(0 if s.get('started', 0) >= float(sys.argv[2]) - 1 else 1)
PY
    then
      mapfile -t URLS < <(python3 -c 'import json, sys; s = json.load(open(sys.argv[1])); [print(s[k]) for k in ("dashboard", "tensorboard") if s.get(k)]' "$STATE")
      for url in "${URLS[@]}"; do xdg-open "$url" >/dev/null 2>&1 || true; done
      exit 0
    fi
    sleep 1
  done
) &
# Stop the launcher inside the container whenever this script ends (Ctrl+C, terminal closed, kill): a
# signal to the docker client alone is not always forwarded into the container. The launcher's pid
# (inside the container) is in the state file it writes.
stop_in_container() {
  local pid
  pid="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["pid"])' "$STATE" 2>/dev/null || true)"
  # Only if that pid still is the launcher (never signal an unrelated process that reused the pid).
  if [[ -n "$pid" ]] && docker exec "$COPA_CONTAINER" grep -qa launch_dashboards "/proc/$pid/cmdline" 2>/dev/null; then
    docker exec "$COPA_CONTAINER" kill -INT "$pid" >/dev/null 2>&1 || true
  fi
}
trap stop_in_container EXIT
trap 'exit 130' INT TERM HUP
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)          # -it only from a terminal (scripts / CI have none)
docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.launch_dashboards --no_browser "$@"
