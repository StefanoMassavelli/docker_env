#!/usr/bin/env bash
# Observation-size ablation of DyCon v4 (user, 2026-12-01, final spec). Unattended; waits until
# dycon4/scripts/chain_mem.sh has finished before using the GPU.
#
# 3-seed trainings (seeds 1001 1005 1007; 1003 skipped), CHAIN_MAX_PARALLEL (default 3) at a time, one arm after the other:
#   Mode A (reference tr_A_v4, radius 0.1 L = 0.65 m):
#     tr_A_v4_obs02        --obs-radius 0.2      1.30 m disc
#     tr_A_v4_obs05        --obs-radius 0.5      3.25 m disc
#     tr_A_v4_obsinf       --obs-radius inf      full view (no masking)
#   Mode B + ego, set x: the same area as the mode-A standard disc (pi * 0.65^2 = 1.327 m^2; length = sqrt(2A / phi))
#   (reference tr_Bego_v4, 120 deg / 1.126 m, also the same area):
#     tr_Bego_v4_c30       30 deg / 2.252 m
#     tr_Bego_v4_c60       60 deg / 1.592 m
#     tr_Bego_v4_c90       90 deg / 1.300 m
#   Mode B + ego, set y: 120 deg with longer cones:
#     tr_Bego_v4_c120r2    120 deg / 2.0 m
#     tr_Bego_v4_c120r325  120 deg / 3.25 m
# Each arm: train -> final eval S5 (best_val, 1000 episodes per seed); the mode-A arms also S5_inv2 / S5_inv3
# (EVAL_PAR, default 5, evaluations at a time; user: only evaluations run 5 at a time).
# Reports (rewritten after every arm): results_v4/obs_compare_S5.txt (tier lists on the same 3 seeds, Welch vs tr_A_v4 /
#          tr_Bego_v4), results_v4/obs_invaders_S5.txt (dycon4.invaders, mode-A arms).
# Resumable; CHAIN_DRY=1 prints the commands. Log: results_v4/chain_obs.log
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_obs.sh
# Stop:          pkill -f "[c]hain_obs.sh"  then  pkill -INT -f "[d]ycon4?.run_seeds"; pkill -f "[d]ycon4?.evaluate"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R4=results_v4
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-5}
SEEDS3=(1001 1005 1007)
A_ARMS=("tr_A_v4_obs02:--obs-radius 0.2"
        "tr_A_v4_obs05:--obs-radius 0.5"
        "tr_A_v4_obsinf:--obs-radius inf")
B_ARMS=("tr_Bego_v4_c30:--obs-mode B --ego --fov-deg 30 --fov-range-m 2.252"
        "tr_Bego_v4_c60:--obs-mode B --ego --fov-deg 60 --fov-range-m 1.592"
        "tr_Bego_v4_c90:--obs-mode B --ego --fov-deg 90 --fov-range-m 1.300"
        "tr_Bego_v4_c120r2:--obs-mode B --ego --fov-deg 120 --fov-range-m 2.0"
        "tr_Bego_v4_c120r325:--obs-mode B --ego --fov-deg 120 --fov-range-m 3.25")
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $R4/chain_obs.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_mem.sh" > /dev/null; do sleep 300; done
  echo "=== chain_mem finished; starting $(date)"
  if pgrep -f "[d]ycon4?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
complete() { local tag=$1 s; for s in "${SEEDS3[@]}"; do [[ -d $R4/$tag/dycon/seed$s/best_val ]] || return 1; done; }
evaluated() { local tag=$1 s; for s in "${SEEDS3[@]}"; do compgen -G "$R4/$tag/dycon/seed$s/evals/S5_best_*/eval.json" > /dev/null || return 1; done; }

# ev TAG SEED SET   (one multi-invader evaluation; skipped when its summary exists)
ev() {
  local tag=$1 seed=$2 set_=$3
  local name=${set_#S5_}
  local out=$R4/$tag/robust/seed${seed}_$name ck=$R4/$tag/dycon/seed$seed/best_val
  [[ -f $out/summary.json ]] && return 0
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.evaluate --checkpoint $ck --scenario_set $set_ --output $out"; return 0; fi
  [[ -d $ck ]] || { echo "MISSING checkpoint $ck"; return 0; }
  mkdir -p $R4/$tag/robust; rm -rf "$out"
  python3 -B -m dycon4.evaluate --checkpoint "$ck" --scenario_set $set_ --output "$out" > /dev/null 2>"$out.err" \
    && rm -f "$out.err" && echo "ok $tag seed$seed $name" || echo "EVAL FAILED $tag seed$seed $name (see $out.err)"
}
inv_evals() {   # TAG: both multi-invader sets for the 3 seeds, EVAL_PAR at a time
  local tag=$1 s set_
  for set_ in S5_inv2 S5_inv3; do for s in "${SEEDS3[@]}"; do
    while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
    ev $tag $s $set_ &
  done; done
  wait
}
train() {   # TAG [run_seeds flags...]
  local tag=$1; shift
  if complete $tag; then echo "skip training $tag: 3 seeds with best_val"; return 0; fi
  if [[ -d $R4/$tag ]]; then echo "INCOMPLETE $R4/$tag exists without 3 best_val: left alone, step skipped"; return 1; fi
  [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
  run python3 -B -u -m dycon4.run_seeds --tag $tag --seeds "${SEEDS3[@]}" --max_parallel $MAXPAR "$@" \
    || { echo "TRAINING FAILED: $tag"; return 1; }
}
final() {
  if evaluated $1; then echo "skip final eval $1: done"; return 0; fi
  run python3 -B -u -m dycon4.final_eval --run $1 --set S5 || { echo "FINAL EVAL FAILED: $1"; return 1; }
}
tags_of() { local spec; for spec in "$@"; do printf '%s ' "${spec%%:*}"; done; }
tables() {
  if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare / dycon4.invaders -> $R4/obs_compare_S5.txt, obs_invaders_S5.txt"; return 0; fi
  # shellcheck disable=SC2046
  { echo "### Mode A observation radius, seeds 1001 1005 1007 (tier list; Welch vs tr_A_v4 = 0.1 L on the same seeds)"
    python3 -B -m dycon4.compare --tags tr_A_v4 $(tags_of "${A_ARMS[@]}") --ref tr_A_v4 --seeds "${SEEDS3[@]}"
    echo; echo "### Mode B + ego cone, seeds 1001 1005 1007 (Welch vs tr_Bego_v4 = 120 deg / 1.126 m on the same seeds)"
    python3 -B -m dycon4.compare --tags tr_Bego_v4 $(tags_of "${B_ARMS[@]}") --ref tr_Bego_v4 --seeds "${SEEDS3[@]}"
  } > $R4/obs_compare_S5.txt 2>&1
  # shellcheck disable=SC2046
  python3 -B -m dycon4.invaders --tags tr_A_v4 $(tags_of "${A_ARMS[@]}") --seeds "${SEEDS3[@]}" > $R4/obs_invaders_S5.txt 2>&1
}

echo "=== observation ablation, mode A (seeds ${SEEDS3[*]}) $(date)"
for spec in "${A_ARMS[@]}"; do
  tag=${spec%%:*}; flags=${spec#*:}
  echo "=== $tag ($flags) $(date)"
  # shellcheck disable=SC2086
  if train $tag $flags && final $tag; then inv_evals $tag; fi
  tables
done
echo "=== observation ablation, mode B + ego (seeds ${SEEDS3[*]}) $(date)"
for spec in "${B_ARMS[@]}"; do
  tag=${spec%%:*}; flags=${spec#*:}
  echo "=== $tag ($flags) $(date)"
  # shellcheck disable=SC2086
  train $tag $flags && final $tag
  tables
done
echo "=== all done $(date)"
