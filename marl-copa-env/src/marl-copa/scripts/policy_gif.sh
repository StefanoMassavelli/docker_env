#!/usr/bin/env bash
# GIF of the best policy of a run, also while it is still training (see dycon/render.py, --run mode).
#   bash scripts/policy_gif.sh --run TAG                          # every seed of TAG (dycon.paths.find_run)
#   bash scripts/policy_gif.sh --run TAG/dycon/seed1003 --ckpt last
#   bash scripts/policy_gif.sh --run TAG --ckpt 2500960 --set D5->3 --count 3 --format mp4
# --ckpt best (default) = checkpoint chosen on Val so far; --train-only runs (no Val) use their latest checkpoint.
# Default episode: S5 #0 (the final-eval GIF scenario). Output: <run folder>/dashboard/<method>_seed<N>/policy_*.gif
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
