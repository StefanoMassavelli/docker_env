#!/usr/bin/env bash
# Optional TensorBoard view of the runs of one launch (results/TAG): http://localhost:6006
#   bash scripts/dycon_tensorboard.sh TAG [port]
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
exec tensorboard --logdir "results/${1:?usage: dycon_tensorboard.sh TAG [port]}" --port "${2:-6006}" --reload_interval 15
