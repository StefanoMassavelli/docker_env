#!/usr/bin/env bash
# Final evaluations + saved comparisons (user, 2026-12-02). Unattended; waits until dycon4/scripts/chain_obs.sh has
# finished before using the GPU.
#
# Step A - S4 and S3 final evaluations (best_val, 1000 episodes per seed) of tr_A_v4, tr_Bego_v4, tr_COPA2, tr_AQMIX1.
#          tr_AQMIX1 has 10 seeds: first all 10 at once (the only exception to 5 evaluations at a time, user); a
#          watchdog kills it if no progress.json changed for FREEZE_MIN (15) minutes or available RAM < MIN_RAM_MB
#          (4096), removes the unfinished folders and evaluates the 5 seeds whose S5 reward is closest to the run's
#          mean (python3 -m dycon4.eval_groups --most-similar tr_AQMIX1).
# Step B - S5_inv3 final evaluation of tr_A_v4_obs02 (5 agents, 3 invaders).
# Step C - COPA and A-QMIX trained with the agents' observation radius 0.2 L (the COPA coach keeps its global view),
#          seeds 1001 1005 1007, 3 at a time (stock dycon.run_seeds, results/), final eval S5 and S5_inv3, then copied
#          to results_v4/ (file count and bytes checked):  tr_COPA_obs02, tr_AQMIX_obs02.
# Step D - seven saved comparisons (dycon4.eval_groups: dashboard box plots + table + training graph + tier list) in
#          $EVAL_ROOT (default r_evals/evals_20261203):
#            1_standard_S5 / _S4 / _S3     tr_A_v4, tr_Bego_v4, tr_AQMIX1, tr_COPA2
#            2a_dycon_ablations_S5         tr_A_v4, eps0, K0, gru5, mapS, gru5_mapS
#            2b_v4_vs_aqmix_comm_S5        tr_A_v4, tr_A_v4_eps0, tr_AQ_comm, tr_AQF_comm
#            3_obs_ablation_S5             tr_A_v4 (0.1 L), obs02, obs05, obsinf - boxes in growing-radius order
#            4_obs02_vs_baselines_S5_inv3  tr_A_v4_obs02, tr_COPA_obs02, tr_AQMIX_obs02
# Resumable (done steps are skipped; an existing comparison folder is left alone); CHAIN_DRY=1 prints the commands.
# Log: results_v4/chain_evals.log
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_evals.sh
# Stop:          pkill -f "[c]hain_evals.sh"  then  pkill -INT -f "[d]ycon4?.run_seeds"; pkill -f "[d]ycon4?.(final_)?eval"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R4=results_v4
RS=results
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
FREEZE_MIN=${FREEZE_MIN:-15}
MIN_RAM_MB=${MIN_RAM_MB:-4096}
EVAL_ROOT=${EVAL_ROOT:-r_evals/evals_20261203}
SEEDS3=(1001 1005 1007)
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $R4/chain_evals.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_obs.sh" > /dev/null; do sleep 300; done
  echo "=== chain_obs finished; starting $(date)"
  if pgrep -f "[d]ycon4?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
# has_eval ROOT TAG SET [SEED...]: every listed seed (default: every seed with best_val) has a final evaluation on SET
has_eval() {
  local root=$1 tag=$2 set_=$3 d s; shift 3
  if (( $# )); then
    for s in "$@"; do compgen -G "$root/$tag/*/seed$s/evals/${set_}_best_*/eval.json" > /dev/null || return 1; done
    return 0
  fi
  compgen -G "$root/$tag/*/seed*/best_val" > /dev/null || return 1
  for d in $root/$tag/*/seed*/best_val; do
    compgen -G "$(dirname $d)/evals/${set_}_best_*/eval.json" > /dev/null || return 1
  done
}
# final ROOT TAG SET: one final evaluation of every seed (dycon4.final_eval on results_v4/, dycon.final_eval on results/)
final() {
  local root=$1 tag=$2 set_=$3 mod=dycon4
  [[ $root == "$RS" ]] && mod=dycon
  if has_eval $root $tag $set_; then echo "skip $tag $set_: done"; return 0; fi
  run python3 -B -u -m $mod.final_eval --run $tag --set $set_ --no_gif || { echo "FINAL EVAL FAILED: $tag $set_"; return 1; }
}

# aqmix10 SET: tr_AQMIX1, 10 seeds at once with the freeze watchdog; on a freeze, the 5 most similar seeds
aqmix10() {
  local set_=$1 tag=tr_AQMIX1 start pid newest now avail frozen= ids id d
  if has_eval $R4 $tag $set_; then echo "skip $tag $set_: all 10 seeds done"; return 0; fi
  ids=$(python3 -B -m dycon4.eval_groups --most-similar $tag --k 5)
  local five=(); for id in $ids; do five+=("${id##*seed}"); done
  if (( ${#five[@]} == 5 )) && has_eval $R4 $tag $set_ "${five[@]}"; then
    echo "skip $tag $set_: the 5 most similar seeds (${five[*]}) done"; return 0
  fi
  if [[ $DRY == 1 ]]; then
    echo "DRY: python3 -B -u -m dycon4.final_eval --run $tag --set $set_ --no_gif --max_parallel 10   (watchdog: ${FREEZE_MIN} min / ${MIN_RAM_MB} MB)"
    echo "DRY:   on a freeze: dycon4.final_eval --run <id> --set $set_ for the 5 most similar seeds: ${five[*]}"
    return 0
  fi
  echo "--- $tag $set_: all 10 seeds at once (watchdog ${FREEZE_MIN} min without progress or < ${MIN_RAM_MB} MB available)"
  start=$(date +%s)
  python3 -B -u -m dycon4.final_eval --run $tag --set $set_ --no_gif --max_parallel 10 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    now=$(date +%s)
    newest=$(find $R4/$tag/*/seed*/evals -mindepth 2 -maxdepth 2 -path "*/${set_}_best_*/*" -type f -newermt "@$start" \
             -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
    newest=${newest%.*}; newest=${newest:-$start}
    avail=$(free -m | awk '/^Mem:/{print $7}')
    if (( now - newest > FREEZE_MIN * 60 )); then frozen="no progress for $(( (now - newest) / 60 )) min"; fi
    if (( avail < MIN_RAM_MB )); then frozen="available RAM ${avail} MB < ${MIN_RAM_MB} MB"; fi
    [[ -n $frozen ]] && break
  done
  if [[ -z $frozen ]]; then
    wait $pid; local code=$?
    if (( code == 0 )) && has_eval $R4 $tag $set_; then echo "ok $tag $set_: all 10 seeds"; return 0; fi
    frozen="exit code $code / missing seeds"
  fi
  echo "FREEZE $tag $set_ ($frozen): killing the 10-seed evaluation, falling back to the 5 most similar seeds"
  pkill -f "[f]inal_eval.*$tag.*--set $set_" ; sleep 20; pkill -9 -f "[f]inal_eval.*$tag.*--set $set_"
  wait $pid 2>/dev/null
  for d in $(find $R4/$tag/*/seed*/evals -mindepth 1 -maxdepth 1 -type d -name "${set_}_best_*" -newermt "@$start"); do
    [[ -f $d/eval.json ]] || { echo "removed unfinished $d"; rm -rf "$d"; }
  done
  echo "--- $tag $set_: the 5 seeds closest to the S5 mean: ${five[*]}"
  for id in $ids; do
    python3 -B -u -m dycon4.final_eval --run $id --set $set_ --no_gif > /dev/null 2>&1 &
  done
  wait
  has_eval $R4 $tag $set_ "${five[@]}" && echo "ok $tag $set_: 5 seeds (${five[*]})" || echo "FINAL EVAL FAILED: $tag $set_ (5 seeds)"
}

# stock TAG METHOD: COPA / A-QMIX at 0.2 L in results/, final evals S5 + S5_inv3, copy to results_v4/
stock() {
  local tag=$1 method=$2 s ok=1 n1 n2 b1 b2
  for s in "${SEEDS3[@]}"; do [[ -d $RS/$tag/$method/seed$s/best_val ]] || ok=0; done
  if (( ok )); then echo "skip training $tag: 3 seeds with best_val"
  elif [[ -d $RS/$tag ]]; then echo "INCOMPLETE $RS/$tag exists without 3 best_val: left alone, step skipped"; return 1
  else
    [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
    run python3 -B -u -m dycon.run_seeds --tag $tag --methods $method --seeds "${SEEDS3[@]}" --max_parallel $MAXPAR \
      --obs-radius 0.2 || { echo "TRAINING FAILED: $tag"; return 1; }
  fi
  final $RS $tag S5 || return 1
  final $RS $tag S5_inv3 || return 1
  if [[ -d $R4/$tag ]] && has_eval $R4 $tag S5 && has_eval $R4 $tag S5_inv3; then echo "skip copy $tag: in $R4"; return 0; fi
  [[ -d $R4/$tag ]] && { echo "INCOMPLETE copy $R4/$tag: left alone"; return 1; }
  run cp -a $RS/$tag $R4/$tag || { echo "COPY FAILED: $tag"; return 1; }
  [[ $DRY == 1 ]] && return 0
  n1=$(find $RS/$tag -type f | wc -l); n2=$(find $R4/$tag -type f | wc -l)
  b1=$(du -sb $RS/$tag | cut -f1); b2=$(du -sb $R4/$tag | cut -f1)
  [[ $n1 == "$n2" && $b1 == "$b2" ]] && echo "copied $tag to $R4 ($n2 files, $b2 bytes)" \
    || echo "COPY MISMATCH $tag: $n1/$n2 files, $b1/$b2 bytes"
}

# save NAME SET ORDER REF TAG...: one comparison folder (skipped if it exists)
save() {
  local name=$1 set_=$2 order=$3 ref=$4; shift 4
  if [[ -d $EVAL_ROOT/$name ]]; then echo "skip comparison $name: exists"; return 0; fi
  run python3 -B -m dycon4.eval_groups --root $EVAL_ROOT --name $name --set $set_ --order $order --ref $ref --tags "$@" \
    || echo "COMPARISON FAILED: $name"
}

echo "=== A. S4 / S3 final evaluations of the standard runs $(date)"
for set_ in S4 S3; do
  for tag in tr_A_v4 tr_Bego_v4 tr_COPA2; do final $R4 $tag $set_; done
  aqmix10 $set_
done

echo "=== B. S5_inv3 final evaluation of tr_A_v4_obs02 $(date)"
final $R4 tr_A_v4_obs02 S5_inv3

echo "=== C. COPA and A-QMIX trained at 0.2 L (agents; the coach keeps its global view) $(date)"
stock tr_COPA_obs02 copa
stock tr_AQMIX_obs02 aqmix

echo "=== D. saved comparisons in $EVAL_ROOT $(date)"
for set_ in S5 S4 S3; do
  save 1_standard_$set_ $set_ input tr_A_v4 tr_A_v4 tr_Bego_v4 tr_AQMIX1 tr_COPA2
done
save 2a_dycon_ablations_S5 S5 input tr_A_v4 tr_A_v4 tr_A_v4_eps0 tr_A_v4_K0 tr_A_v4_gru5 tr_A_v4_mapS tr_A_v4_gru5_mapS
save 2b_v4_vs_aqmix_comm_S5 S5 input tr_A_v4 tr_A_v4 tr_A_v4_eps0 tr_AQ_comm tr_AQF_comm
save 3_obs_ablation_S5 S5 input tr_A_v4 tr_A_v4 tr_A_v4_obs02 tr_A_v4_obs05 tr_A_v4_obsinf
save 4_obs02_vs_baselines_S5_inv3 S5_inv3 input tr_A_v4_obs02 tr_A_v4_obs02 tr_COPA_obs02 tr_AQMIX_obs02
echo "=== all done $(date)"
