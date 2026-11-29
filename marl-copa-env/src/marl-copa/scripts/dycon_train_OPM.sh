#!/usr/bin/env bash
# OPM DyCon training (user, 2026-11-23): the OLD training (scripts/dycon_train_old.sh = --legacy) plus --invader-psi.
# --invader-psi: psi carries an invader report (seen, x, y, age) next to the learned summary W_psi e:
#   * the agent's own sighting, else the freshest report received this step (relayed round by round, so it
#     crosses up to K hops; age grows with the message delay); no memory across steps;
#   * the Q-head reads it (position relative to the agent), so a teammate that does not see the invader
#     still knows where it is; the plan consensus reads it too (psi enters g_theta / the attention keys).
#   * mode B needs --ego (the position must be in the common global frame).
# Everything else is the old training: no plan losses, no gradient ratios, no psi read, no coherence reset;
# 7,500,000 steps and the 1.13 m mode-B cone. --no-invader-psi gives exactly scripts/dycon_train_old.sh.
# --tag TAG is REQUIRED (results/TAG/, an existing TAG is refused); seeds default to 1001 1003 1005 1007 1009 (5 at a time).
#   bash scripts/dycon_train_OPM.sh --tag A_OPM --strategy_matrix
#   bash scripts/dycon_train_OPM.sh --tag Bego_OPM --obs-mode B --ego --strategy_matrix
# Works on the HOST (runs inside the copa_lab_rtx50 container) and INSIDE the container. All commands: docs/COMMANDS.md
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXTRA=(--invader-psi)
for a in "$@"; do
  case "$a" in --no-invader-psi|--no_invader_psi) EXTRA=() ;; esac
done
exec bash "$SCRIPT_DIR/dycon_train_old.sh" "$@" "${EXTRA[@]}"
