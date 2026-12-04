#!/usr/bin/env bash
# Final evaluations needed by dycon4.report_figures (user, 2026-12-04), run beside the training campaign:
#   tr_AQF2 on S4 and S3; tr_AQMIX1, tr_A_v4, tr_AQF2, tr_COPA2 on S5_inv2 and S5_inv3 (2 / 3 invaders).
# One launch at a time, EVAL_MAX_PARALLEL (default 3) seeds at once; a launch waits while available RAM < MIN_RAM_GB
# (default 8). Skips a (run, set) that already has a best_val final evaluation for every seed. Log: results_v4/figure_evals.log
# Start (host): docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/figure_evals.sh
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R4=results_v4
PAR=${EVAL_MAX_PARALLEL:-3}
MIN_RAM_GB=${MIN_RAM_GB:-8}
[[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
exec >> $R4/figure_evals.log 2>&1
echo "=== start $(date)"
done_all() {   # TAG SET: every seed with best_val has a final evaluation on SET
  local d
  for d in $R4/$1/*/seed*/best_val; do
    compgen -G "$(dirname $d)/evals/${2}_best_*/eval.json" > /dev/null || return 1
  done
}
for job in "tr_AQF2 S4" "tr_AQF2 S3" \
           "tr_A_v4 S5_inv2" "tr_A_v4 S5_inv3" "tr_AQF2 S5_inv2" "tr_AQF2 S5_inv3" \
           "tr_COPA2 S5_inv2" "tr_COPA2 S5_inv3" "tr_AQMIX1 S5_inv2" "tr_AQMIX1 S5_inv3"; do
  set -- $job
  if done_all $1 $2; then echo "skip $1 $2: done"; continue; fi
  while (( $(free -g | awk '/^Mem:/{print $7}') < MIN_RAM_GB )); do sleep 60; done
  echo "--- $1 $2 $(date) (available RAM $(free -g | awk '/^Mem:/{print $7}') GB)"
  python3 -B -u -m dycon4.final_eval --run $1 --set $2 --no_gif --max_parallel $PAR > /dev/null 2>&1 \
    && done_all $1 $2 && echo "ok $1 $2" || echo "EVAL FAILED $1 $2"
done
echo "=== all done $(date)"
