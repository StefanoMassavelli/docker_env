#!/usr/bin/env bash
# Memory ablations, schedule freeze and multi-invader evaluation (user, 2026-11-30). Unattended; waits until
# dycon4/scripts/chain_fair.sh has finished before using the GPU.
#
# Step 1 - evaluation sets S5_inv2 / S5_inv3 (dycon.scenarios_multi_invader; created once, hashed).
# Step 2 - multi-invader evaluation of already-trained policies (no retraining), S5_inv2 and S5_inv3, best_val:
#          tr_A_v4 (results_v4), tr_COPA2 / tr_AQMIX2 / tr_AQF2 (results; stock code), all 5 seeds.
#          Evaluations - and only evaluations - run EVAL_PAR (default 5) at a time (user).
# Step 3 - 3-seed trainings (seeds 1001 1005 1007; 1003 skipped), CHAIN_MAX_PARALLEL (default 3) at a time:
#          tr_A_v4_gru5       GRU state zeroed every 5 steps          (dycon4/config/v4_gru5.yaml)
#          tr_A_v4_mapS       map lifetimes 10 / 15 / 5              (dycon4/config/v4_mapshort.yaml)
#          tr_A_v4_gru5_mapS  both                                    (dycon4/config/v4_gru5_mapshort.yaml)
#          tr_A_v4_frz5       mode A, epsilon / T_r frozen at 5M      (--freeze-schedules-at 5000000)
#          tr_Bego_v4_frz5    mode B + ego, the same freeze
#          each: train -> final eval S5; the mode-A arms also S5_inv2 / S5_inv3.
# Reports (rewritten after every step): results_v4/mem_compare_S5.txt (tier lists on the same 3 seeds, vs tr_A_v4 /
#          tr_Bego_v4), results_v4/invaders_S5.txt (dycon4.invaders).
# Resumable; CHAIN_DRY=1 prints the commands. Log: results_v4/chain_mem.log
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_mem.sh
# Stop:          pkill -f "[c]hain_mem.sh"  then  pkill -INT -f "[d]ycon4?.run_seeds"; pkill -f "[d]ycon4?.evaluate"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R4=results_v4
RS=results
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-5}
SEEDS5=(1001 1003 1005 1007 1009)
SEEDS3=(1001 1005 1007)
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $R4/chain_mem.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_fair.sh" > /dev/null; do sleep 300; done
  echo "=== chain_fair finished; starting $(date)"
  if pgrep -f "[d]ycon4?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
complete() { local root=$1 tag=$2 method=$3 s; for s in "${SEEDS3[@]}"; do [[ -d $root/$tag/$method/seed$s/best_val ]] || return 1; done; }
evaluated() { local root=$1 tag=$2 method=$3 s; for s in "${SEEDS3[@]}"; do compgen -G "$root/$tag/$method/seed$s/evals/S5_best_*/eval.json" > /dev/null || return 1; done; }

# ev ROOT TAG METHOD MODULE SEED SET   (one multi-invader evaluation; skipped when its summary exists)
ev() {
  local root=$1 tag=$2 method=$3 mod=$4 seed=$5 set_=$6
  local name=${set_#S5_}                                  # inv2 / inv3
  local out=$root/$tag/robust/seed${seed}_$name ck=$root/$tag/$method/seed$seed/best_val
  [[ -f $out/summary.json ]] && return 0
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m $mod.evaluate --checkpoint $ck --scenario_set $set_ --output $out"; return 0; fi
  [[ -d $ck ]] || { echo "MISSING checkpoint $ck"; return 0; }
  mkdir -p $root/$tag/robust; rm -rf "$out"
  python3 -B -m $mod.evaluate --checkpoint "$ck" --scenario_set $set_ --output "$out" > /dev/null 2>"$out.err" \
    && rm -f "$out.err" && echo "ok $tag seed$seed $name" || echo "EVAL FAILED $tag seed$seed $name (see $out.err)"
}
# par_ev: read "ROOT TAG METHOD MODULE SEED SET" lines from stdin, run them EVAL_PAR at a time
par_ev() {
  local line
  while read -r line; do
    [[ -z $line ]] && continue
    while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
    ev $line &
  done
  wait
}
inv_jobs() {   # ROOT TAG METHOD MODULE SEED...: both multi-invader sets for every seed
  local root=$1 tag=$2 method=$3 mod=$4 s set_; shift 4
  for set_ in S5_inv2 S5_inv3; do for s in "$@"; do echo "$root $tag $method $mod $s $set_"; done; done
}
train() {   # TAG [run_seeds flags...]
  local tag=$1; shift
  if complete $R4 $tag dycon; then echo "skip training $tag: 3 seeds with best_val"; return 0; fi
  if [[ -d $R4/$tag ]]; then echo "INCOMPLETE $R4/$tag exists without 3 best_val: left alone, step skipped"; return 1; fi
  [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
  run python3 -B -u -m dycon4.run_seeds --tag $tag --seeds "${SEEDS3[@]}" --max_parallel $MAXPAR "$@" \
    || { echo "TRAINING FAILED: $tag"; return 1; }
}
final() {
  if evaluated $R4 $1 dycon; then echo "skip final eval $1: done"; return 0; fi
  run python3 -B -u -m dycon4.final_eval --run $1 --set S5 || { echo "FINAL EVAL FAILED: $1"; return 1; }
}
tables() {
  if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare --seeds 1001 1005 1007 / dycon4.invaders -> $R4/mem_compare_S5.txt, invaders_S5.txt"; return 0; fi
  { echo "### Mode A, seeds 1001 1005 1007 (tier list; Welch vs tr_A_v4 on the same seeds)"
    python3 -B -m dycon4.compare --tags tr_A_v4 tr_A_v4_gru5 tr_A_v4_mapS tr_A_v4_gru5_mapS tr_A_v4_frz5 tr_A_v4_K0 \
      tr_A_v4_eps0 tr_AQMIX2 tr_COPA2 --ref tr_A_v4 --seeds "${SEEDS3[@]}"
    echo; echo "### Mode B + ego, seeds 1001 1005 1007 (Welch vs tr_Bego_v4 on the same seeds)"
    python3 -B -m dycon4.compare --tags tr_Bego_v4 tr_Bego_v4_frz5 tr_Bego3 --ref tr_Bego_v4 --seeds "${SEEDS3[@]}"
  } > $R4/mem_compare_S5.txt 2>&1
  python3 -B -m dycon4.invaders > $R4/invaders_S5.txt 2>&1
}

echo "=== 1. multi-invader scenario sets $(date)"
run python3 -B -m dycon.scenarios_multi_invader

echo "=== 2. multi-invader evaluation of trained policies ($EVAL_PAR at a time) $(date)"
{ inv_jobs $R4 tr_A_v4 dycon dycon4 "${SEEDS5[@]}"
  inv_jobs $RS tr_COPA2 copa dycon "${SEEDS5[@]}"
  inv_jobs $RS tr_AQMIX2 aqmix dycon "${SEEDS5[@]}"
  inv_jobs $RS tr_AQF2 aqmix_full dycon "${SEEDS5[@]}"; } | par_ev
tables

echo "=== 3. memory ablations and schedule freeze (seeds ${SEEDS3[*]}) $(date)"
for spec in "tr_A_v4_gru5:--config dycon4/config/v4_gru5.yaml" \
            "tr_A_v4_mapS:--config dycon4/config/v4_mapshort.yaml" \
            "tr_A_v4_gru5_mapS:--config dycon4/config/v4_gru5_mapshort.yaml" \
            "tr_A_v4_frz5:--freeze-schedules-at 5000000"; do
  tag=${spec%%:*}; flags=${spec#*:}
  echo "=== $tag ($flags) $(date)"
  # shellcheck disable=SC2086
  if train $tag $flags && final $tag; then inv_jobs $R4 $tag dycon dycon4 "${SEEDS3[@]}" | par_ev; fi
  tables
done
echo "=== tr_Bego_v4_frz5 (mode B + ego, freeze at 5M) $(date)"
train tr_Bego_v4_frz5 --obs-mode B --ego --freeze-schedules-at 5000000 && final tr_Bego_v4_frz5
tables
echo "=== all done $(date)"
