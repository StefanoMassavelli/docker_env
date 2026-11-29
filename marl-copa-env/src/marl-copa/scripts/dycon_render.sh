#!/usr/bin/env bash
# Render stored scenarios with a checkpoint to GIF or MP4 (same drawing as the dashboard GIFs).
#   bash scripts/dycon_render.sh --checkpoint results/TAG/dycon/seed1001/best_val --scenario_set val35
#   bash scripts/dycon_render.sh --checkpoint results/TAG/dycon/seed1001/best_val --scenario_set S5 --count 3 --format mp4
# Videos go to <checkpoint>/render-<set>/ (or --output DIR). See dycon/render.py.
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon.render "$@"
fi
source "$SCRIPT_DIR/../../../docker/common.sh"
require_docker
require_container
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)
exec docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon.render "$@"
