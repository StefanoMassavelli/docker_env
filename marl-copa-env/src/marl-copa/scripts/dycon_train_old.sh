#!/usr/bin/env bash
# OLD DyCon training (user, 2026-11-22): exactly scripts/dycon_train.sh plus --legacy.
# --legacy = the training as it was before the role-complementarity work of 2026-11-19..21:
#   * no plan losses (L_div / L_cap / L_ent), no invader gate, no coherence reset, no psi read in the Q-head;
#   * none of their extra computations either: no sharp rows, no plan-entropy / role statistics, no
#     gradient-ratio measurement, no plan guard / drift tables (the code paths are skipped, not weighted 0).
# Kept from the current defaults: 7,500,000 steps and the 1.13 m mode-B cone (override as usual).
# --tag TAG is REQUIRED (results/TAG/, an existing TAG is refused); seeds default to 1001 1003 1005 1007 1009 (5 at a time).
#   bash scripts/dycon_train_old.sh --tag A_old --strategy_matrix
#   bash scripts/dycon_train_old.sh --tag Bego_old --obs-mode B --ego --strategy_matrix
#   bash scripts/dycon_train_old.sh --tag A_old_r02 --obs-radius 0.2
# Plan-loss flags (--lambda-div 0.1, --div-gate invader, --q-read-psi, ...) are refused with --legacy.
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container. All commands: docs/COMMANDS.md
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/dycon_train.sh" "$@" --legacy
