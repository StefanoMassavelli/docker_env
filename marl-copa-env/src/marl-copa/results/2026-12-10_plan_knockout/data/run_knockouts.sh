#!/usr/bin/env bash
# Plan knockouts (user, 2026-12-10): tau = 0, z uniform, both; v5 FL (tr_A_v5_fl) and v4 (+v4A_std), seeds 1001-1011,
# S5 (1000 episodes), best_val, on the GPU with 2 CPU threads each (CPU runs starved the trainings). 3 at a time. Log: run_knockouts.log
cd /root/marl-copa || exit 1
export PYTHONPATH=/root/marl-copa OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
D=r_evals/plan_knockout_20261210
exec >> $D/run_knockouts.log 2>&1
echo "=== start $(date)"
for spec in v5_FL:results_v5/tr_A_v5_fl v4_std:results_v4/+v4A_std; do
  label=${spec%%:*}; root=${spec#*:}
  for k in tau z both; do
    for s in 1001 1003 1005 1007 1009 1011; do
      out=$D/$label/$k/seed$s
      [[ -f $out/summary.json ]] && continue
      while (( $(jobs -rp | wc -l) >= 3 )); do sleep 10; done
      echo "--- $label $k seed$s $(date +%H:%M)"
      python3 -B $D/knockout_eval.py --knock $k -- --checkpoint $root/dycon/seed$s/best_val --scenario_set S5 \
        --device cuda --output $out > /dev/null 2>&1 || echo "KNOCKOUT EVAL FAILED: $label $k seed$s" &
    done
  done
done
wait
python3 -B -m dycon5.evaluate --checkpoint results_v5/tr_A_v5_fl/dycon/seed1003/best_val --scenario_set S5 --device cuda \
  --output $D/v5_FL/none/seed1003 > /dev/null 2>&1 || echo "CHECK EVAL FAILED"
for f in $(find $D -name summary.json | sort); do :; done
echo "=== all done $(date) ($(find $D -name summary.json | wc -l) summaries)"
