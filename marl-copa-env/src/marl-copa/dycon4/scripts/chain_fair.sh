#!/usr/bin/env bash
# Fair-baseline campaign (user, 2026-11-27): does DyCon v4's gain come from its plan / consensus, or from the memory and
# the shared information it has and A-QMIX lacks? Unattended, one step after the other, at most CHAIN_MAX_PARALLEL
# (default 3) trainings at once. Waits until dycon4/scripts/chain_v4.sh has finished before using the GPU.
#
# Phase 1 - A-QMIX network in the DyCon learner (dycon4/aqmix_comm.py; TD only, no plan / consensus), results_v4/:
#   tr_AQ_gru    carried GRU memory only                    (control: the learner / memory switch itself)
#   tr_AQ_mem    + the own v4 map as observation tokens     (memory, no radio)
#   tr_AQ_comm   + the v4 map shared over the radio + teammate tokens (K = 3, same channel as DyCon)
#   tr_AQF_mem   A-QMIX-full (global mask M*) + GRU + own map
#   tr_AQF_comm  A-QMIX-full + GRU + shared map + teammates
#   each: train -> final eval S5 (best_val); the comm arms also K0 (no messages) and packet loss 0.3 / 0.6 / 0.9
# Phase 2 - stock code retrained with 5 seeds on today's code / machine (results/): tr_COPA2, tr_AQMIX2, tr_AQF2
#   each: train (dycon.run_seeds) -> final eval S5 (dycon.final_eval)
# After every step: results_v4/fair_compare_S5.txt (vs stock A-QMIX and vs DyCon v4) and fair_robustness_S5.txt.
# Resumable: a tag whose 5 seeds have best_val is not retrained; existing evaluations are kept; an incomplete
#            tag folder is reported and left alone.
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_fair.sh
# Log:           results_v4/chain_fair.log
# Stop:          pkill -f "[c]hain_fair.sh"  then  pkill -INT -f "[d]ycon4?.run_seeds"   (inside the container)
# Dry run:       CHAIN_DRY=1 bash dycon4/scripts/chain_fair.sh   (prints the commands, runs nothing, does not wait)
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R4=results_v4
RS=results
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
SEEDS=(1001 1003 1005 1007 1009)
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container: docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_fair.sh"; exit 1; }
  mkdir -p $R4
  exec >> $R4/chain_fair.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_v4.sh" > /dev/null; do sleep 300; done      # the v4 campaign owns the GPU until it ends
  echo "=== chain_v4 finished; starting $(date)"
  if pgrep -f "[d]ycon4?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
# complete ROOT TAG METHOD: every seed has a best_val checkpoint
complete() { local s; for s in "${SEEDS[@]}"; do [[ -d $1/$2/$3/seed$s/best_val ]] || return 1; done; }
# evaluated ROOT TAG METHOD: every seed has an S5 best_val final evaluation
evaluated() { local s; for s in "${SEEDS[@]}"; do compgen -G "$1/$2/$3/seed$s/evals/S5_best_*/eval.json" > /dev/null || return 1; done; }

# train ROOT TAG METHOD MODULE [flags...]
train() {
  local root=$1 tag=$2 method=$3 mod=$4; shift 4
  if complete $root $tag $method; then echo "skip training $tag: 5 seeds with best_val"; return 0; fi
  if [[ -d $root/$tag ]]; then echo "INCOMPLETE $root/$tag exists without 5 best_val: left alone, step skipped"; return 1; fi
  [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
  run python3 -B -u -m $mod.run_seeds --tag $tag --max_parallel $MAXPAR "$@" || { echo "TRAINING FAILED: $tag"; return 1; }
}
# final ROOT TAG METHOD MODULE
final() {
  if evaluated $1 $2 $3; then echo "skip final eval $2: done"; return 0; fi
  run python3 -B -u -m $4.final_eval --run $2 --set S5 || { echo "FINAL EVAL FAILED: $2"; return 1; }
}
# ev RUN SEED NAME [dycon4.evaluate flags...]   (phase-1 runs; skipped when the summary exists)
ev() {
  local run=$1 seed=$2 name=$3; shift 3
  local out=$R4/$run/robust/seed${seed}_$name ck=$R4/$run/dycon/seed$seed/best_val
  [[ -f $out/summary.json ]] && return 0
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.evaluate --checkpoint $ck --scenario_set S5 --output $out $*"; return 0; fi
  [[ -d $ck ]] || { echo "MISSING checkpoint $ck"; return 0; }
  mkdir -p $R4/$run/robust
  rm -rf "$out"
  python3 -B -m dycon4.evaluate --checkpoint "$ck" --scenario_set S5 --output "$out" "$@" > /dev/null 2>"$out.err" \
    && rm -f "$out.err" && echo "ok $run seed$seed $name" || echo "EVAL FAILED $run seed$seed $name (see $out.err)"
}
comm_tests() {
  local run=$1 s
  for s in "${SEEDS[@]}"; do ev $run $s K0 --K 0; done
  for s in "${SEEDS[@]}"; do ev $run $s p0.3 --p_loss 0.3; ev $run $s p0.6 --p_loss 0.6; ev $run $s p0.9 --p_loss 0.9; done
}
TAGS="tr_A_v4 tr_A_v4_eps0 tr_A_v4_K0 tr_AQ_gru tr_AQ_mem tr_AQ_comm tr_AQF_mem tr_AQF_comm tr_COPA2 tr_AQMIX2 tr_AQF2 tr_AQMIX1 tr_AQF1 tr_COPA1"
tables() {
  if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare / dycon4.robustness -> $R4/fair_*_S5.txt"; return 0; fi
  { echo "### vs stock A-QMIX (retrained, tr_AQMIX2; tr_AQMIX1 until it exists)"
    python3 -B -m dycon4.compare --tags $TAGS --ref $( [[ -d $RS/tr_AQMIX2 ]] && echo tr_AQMIX2 || echo tr_AQMIX1 )
    echo; echo "### vs DyCon v4 (tr_A_v4)"
    python3 -B -m dycon4.compare --tags $TAGS --ref tr_A_v4; } > $R4/fair_compare_S5.txt 2>&1
  python3 -B -m dycon4.robustness --tags tr_A_v4 tr_AQ_comm tr_AQF_comm tr_A_abl_noplan tr_AQMIX1 --per_seed \
    > $R4/fair_robustness_S5.txt 2>&1
}

echo "=== Phase 1: A-QMIX network in the DyCon learner (memory / communication) $(date)"
for arm in aq_gru aq_mem aq_comm aqf_mem aqf_comm; do
  case $arm in aq_gru) tag=tr_AQ_gru;; aq_mem) tag=tr_AQ_mem;; aq_comm) tag=tr_AQ_comm;; aqf_mem) tag=tr_AQF_mem;; aqf_comm) tag=tr_AQF_comm;; esac
  echo "=== $tag ($arm) $(date)"
  if train $R4 $tag dycon dycon4 --config dycon4/config/$arm.yaml && final $R4 $tag dycon dycon4; then
    [[ $arm == *comm ]] && comm_tests $tag
  fi
  tables
done

echo "=== Phase 2: stock baselines retrained (5 seeds) $(date)"
for spec in tr_COPA2:copa tr_AQMIX2:aqmix tr_AQF2:aqmix_full; do
  tag=${spec%%:*}; method=${spec##*:}
  echo "=== $tag ($method) $(date)"
  train $RS $tag $method dycon --methods $method && final $RS $tag $method dycon
  tables
done
echo "=== all done $(date)"
