#!/usr/bin/env bash
# v2 campaign (user, 2026-11-25), unattended, one step after the other (never more than 5 trainings at once):
#   1. DyCon mode A, v2 defaults (no plan losses), seeds 1007 1009 -> merged into results/tr_A_abl_noplan (5 seeds)
#   2. A-QMIX seeds 1011..1019                                       -> merged into results/tr_AQMIX1 (10 seeds)
#   3. DyCon mode B + ego, v2 defaults, 5 seeds                      -> results/tr_Bego3
#   4. final evaluation (S5, best_val) of the new / grown runs + aggregation
#   5. robustness: packet loss 0.3 / 0.6 / 0.9, eps = 0 (messages kept, no plan averaging), K = 0 (no messages)
#      -> results/<run>/robust/seed<S>_<test>/summary.json
# Start (host):   docker exec -d -w /root/marl-copa copa_lab_rtx50 bash scripts/chain_v2.sh
# Log:            results/chain_v2.log
# Stop:           pkill -f "[c]hain_v2.sh"   then   pkill -INT -f "[d]ycon.run_seeds"   (inside the container)
set -u
cd /root/marl-copa || exit 1
exec > results/chain_v2.log 2>&1
echo "=== start $(date)"
if pgrep -f "[d]ycon.run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi

R=results
# merge SRC_TAG DST_TAG METHOD: move every seed (folder, log, dashboard folder) of SRC into DST, then remove SRC
merge() {
  local src=$1 dst=$2 method=$3 ok=1 d s
  for d in $R/$src/$method/seed*; do
    s=$(basename "$d")
    if [[ -e $R/$dst/$method/$s ]]; then echo "MERGE REFUSED: $R/$dst/$method/$s exists"; ok=0; continue; fi
    mv "$d" "$R/$dst/$method/" || ok=0
    mv "$R/$src/logs/$method-$s.log" "$R/$dst/logs/" 2>/dev/null
    mv "$R/$src/dashboard/${method}_$s" "$R/$dst/dashboard/" 2>/dev/null
  done
  if [[ $ok == 1 ]]; then rm -rf "${R:?}/$src"; echo "merged $src -> $dst: $(ls $R/$dst/$method | tr '\n' ' ')"; fi
}
# same_config NEW_SEED_DIR REF_SEED_DIR: effective configs equal except seed / tag / output / new keys
same_config() {
  diff <(grep -vE "seed|tag:|output|max_parallel_runs|invader_psi" "$1/effective_config.yaml") \
       <(grep -vE "seed|tag:|output|max_parallel_runs|invader_psi" "$2/effective_config.yaml")
}

echo "=== 1. mode A v2, seeds 1007 1009 $(date)"
if bash scripts/dycon_train.sh --tag tr_A_noplan_s79 --seeds 1007 1009 --strategy_matrix; then
  if same_config $R/tr_A_noplan_s79/dycon/seed1007 $R/tr_A_abl_noplan/dycon/seed1001; then
    merge tr_A_noplan_s79 tr_A_abl_noplan dycon
  else
    echo "CONFIG DIFFERS from tr_A_abl_noplan: kept separate as tr_A_noplan_s79"
  fi
else echo "TRAINING FAILED: tr_A_noplan_s79 (kept, not merged)"; fi

echo "=== 2. A-QMIX seeds 1011..1019 $(date)"
if bash scripts/dycon_train.sh --tag tr_AQMIX_s1119 --methods aqmix --seeds 1011 1013 1015 1017 1019; then
  merge tr_AQMIX_s1119 tr_AQMIX1 aqmix
else echo "TRAINING FAILED: tr_AQMIX_s1119 (kept, not merged)"; fi

echo "=== 3. mode B + ego v2, 5 seeds $(date)"
bash scripts/dycon_train.sh --tag tr_Bego3 --obs-mode B --ego --strategy_matrix || echo "TRAINING FAILED: tr_Bego3"
echo "=== trainings done $(date)"

echo "=== 4. final evaluation $(date)"
for t in tr_A_abl_noplan tr_AQMIX1 tr_Bego3; do bash scripts/final_eval.sh --run $t --set S5 || echo "FINAL EVAL FAILED: $t"; done
bash scripts/aggregate_final_eval.sh --set S5 --tags tr_AQMIX1 tr_A_abl_noplan tr_A2 tr_A_old1 tr_A_abl_K0 tr_A_abl_noread \
  tr_Bego3 tr_Bego2 tr_COPA1 tr_AQF1

echo "=== 5. robustness $(date)"
# ev RUN METHOD SEED NAME [evaluate flags...]   (skipped when the summary already exists)
ev() {
  local run=$1 method=$2 seed=$3 name=$4; shift 4
  local out=$R/$run/robust/seed${seed}_$name ck=$R/$run/$method/seed$seed/best_val
  [[ -f $out/summary.json ]] && return 0
  [[ -d $ck ]] || { echo "MISSING checkpoint $ck"; return 0; }
  rm -rf "$out"
  python3 -B -m dycon.evaluate --checkpoint "$ck" --scenario_set S5 --output "$out" "$@" > /dev/null 2>"$out.err" \
    && rm -f "$out.err" && echo "ok $run seed$seed $name" || echo "EVAL FAILED $run seed$seed $name (see $out.err)"
}
dycon_tests() {   # RUN SEEDS... : p_loss 0.3 / 0.6 / 0.9, eps 0, K 0 (K 0 skipped where knockout/seed<S>_K0 exists)
  local run=$1 s; shift
  mkdir -p $R/$run/robust
  for s in "$@"; do
    ev $run dycon $s p0.3 --p_loss 0.3
    ev $run dycon $s p0.6 --p_loss 0.6
    ev $run dycon $s p0.9 --p_loss 0.9
    ev $run dycon $s eps0 --eps 0
    [[ -f $R/$run/knockout/seed${s}_K0/summary.json ]] || ev $run dycon $s K0 --K 0
  done
}
dycon_tests tr_A_abl_noplan 1001 1003 1005 1007 1009
dycon_tests tr_Bego3 1001 1003 1005 1007 1009
dycon_tests tr_A2 1001 1003 1005
dycon_tests tr_A_old1 1001 1003 1005
dycon_tests tr_Bego2 1001 1003 1005
mkdir -p $R/tr_AQMIX1/robust
for s in 1001 1003 1005 1007 1009 1011 1013 1015 1017 1019; do ev tr_AQMIX1 aqmix $s p0.9 --p_loss 0.9; done
echo "=== all done $(date)"
