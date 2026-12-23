#!/usr/bin/env bash
# Final evaluation of a DyCon v4 launch (every seed at once; best_val; S5 by default) (found by dycon.paths.find_run).
#   bash dycon4/scripts/final_eval_v4.sh --run tr_A_v4 --set S5
#   bash dycon4/scripts/final_eval_v4.sh --list-runs
# Then: python3 -B -m dycon4.compare   (v4 vs v2 / A-QMIX / COPA table with Welch tests)
# No policy GIF unless --gif (the renderer draws 3 latent roles; v4 has 5 job types).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
if [[ -f /.dockerenv ]]; then
  cd "$PROJECT_ROOT"
  exec python3 -B -u -m dycon4.final_eval "$@"
fi
source "$PROJECT_ROOT/../../docker/common.sh"
require_docker
require_container
TTY=(); [[ -t 0 && -t 1 ]] && TTY=(-it)
exec docker exec "${TTY[@]}" -w "$COPA_WORKDIR" "$COPA_CONTAINER" python3 -B -u -m dycon4.final_eval "$@"
