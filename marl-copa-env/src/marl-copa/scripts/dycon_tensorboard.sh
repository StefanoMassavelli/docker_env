#!/usr/bin/env bash
# Optional TensorBoard view of the runs of one launch (found by dycon.paths.find_run): http://localhost:6006
#   bash scripts/dycon_tensorboard.sh TAG [port]
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
RUN=$(python3 -B -c 'import sys; from dycon.paths import find_run; print(find_run(sys.argv[1]) or "")' "${1:?usage: dycon_tensorboard.sh TAG [port]}")
[[ -n $RUN ]] || { echo "no run $1 under results/, ablations/, archive/"; exit 1; }
exec tensorboard --logdir "$RUN" --port "${2:-6006}" --reload_interval 15
