#!/usr/bin/env bash
# v5 fully latent generalisation check (user, 2026-12-11: "after the current running auxQ"): final evaluations of the
# 12 seeds of +v5A_fl (best_val) on S3, S4, S5_inv2, S5_inv3, then the comparison with DyCon v4 (+v4A_std, 5 seeds on
# these sets) and the 2026-12-04 baselines. Takes the shared training lock (results_v4/.train.lock) as soon as the
# auxQ training releases it, so no other training starts meanwhile; chain_mag1 / chain_umbra1 wait for this chain.
# Output: r_evals/v5fl_generalisation_<date>/ (box plots per set, table, the best-seed policy GIF) and
#         results_v5/v5fl_generalisation_table.txt. Log: results_v5/chain_v5gen.log
# Start (host): docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon5/scripts/chain_v5gen.sh
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
DRY=${CHAIN_DRY:-0}
EVAL_PAR=${EVAL_PAR:-4}
TAG=+v5A_fl
SETS="S3 S4 S5_inv2 S5_inv3"
SEEDS="1001 1003 1005 1007 1009 1011 1013 1015 1017 1019 1021 1023"
LOCK=results_v4/.train.lock
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> results_v5/chain_v5gen.log 2>&1
fi
echo "=== start v5gen $(date)"
has_eval() { compgen -G "results_v5/$TAG/dycon/seed$2/evals/${1}_best_*/eval.json" > /dev/null; }
if [[ $DRY != 1 ]]; then
  exec 9> "$LOCK"
  echo "waiting for the training lock (auxQ training) $(date)"
  flock 9
  echo "=== EVALUATIONS START v5 FL generalisation $(date)"
fi
for set_ in $SETS; do
  for s in $SEEDS; do
    has_eval $set_ $s && continue
    while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
    if [[ $DRY == 1 ]]; then echo "DRY: dycon5.final_eval --run $TAG/dycon/seed$s --set $set_ --no_gif"; continue; fi
    OMP_NUM_THREADS=2 python3 -B -u -m dycon5.final_eval --run $TAG/dycon/seed$s --set $set_ --no_gif > /dev/null 2>&1 &
  done
done
wait
if [[ $DRY != 1 ]]; then
  fail=0
  for set_ in $SETS; do for s in $SEEDS; do has_eval $set_ $s || { echo "FINAL EVAL FAILED: $TAG seed$s $set_"; fail=1; }; done; done
  flock -u 9; exec 9>&-
  (( fail )) || echo "EVALUATIONS DONE v5 FL generalisation $(date)"
  OUT=r_evals/v5fl_generalisation_$(date +%Y%m%d)
  python3 -B -c "from dycon4.final_report import generalisation; generalisation(['$OUT'])" > results_v5/v5fl_generalisation_table.txt 2>&1 \
    || echo "TABLE FAILED (see results_v5/v5fl_generalisation_table.txt)"
  cp results_v5/+v5A_fl/dashboard/dycon_seed1003/policy_best_*_S5_0.gif "$OUT/" 2>/dev/null
  echo "FINAL REPORT $OUT"
fi
echo "=== all done v5gen $(date)"
