#!/usr/bin/env bash
# What one agent perceives at one step (whole map faded, only its inputs highlighted). See docs/agent_perception.md.
#   bash scripts/dycon_render_perception.sh --set val35 --scenario 0 --step 40 --agent 0 --agent 2 \
#        --checkpoint results/TAG/dycon/seed1001/best_val --output docs/figures/perception_two_agents.png
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
exec python3 -B -u -m dycon.render_perception "$@"
