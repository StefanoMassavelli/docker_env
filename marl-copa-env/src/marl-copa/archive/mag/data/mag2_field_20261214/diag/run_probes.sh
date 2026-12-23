#!/bin/bash
# Short Mag2 probes (seed 1001; VARIANTS, default "nofield qdetach") in parallel, each stopped after its 200k checkpoint or if host RAM > 42 GiB.
# User 2026-12-14: run after the current training. Started under the shared training lock, so it waits for v42.
# Run inside the container: flock results_v4/.train.lock bash r_evals/mag2_field_20261214/diag/run_probes.sh
cd /root/marl-copa; export PYTHONPATH=/root/marl-copa
LOG=r_evals/mag2_field_20261214/diag/probes.log
declare -A PID
VARIANTS=${VARIANTS:-"nofield qdetach"}
for v in $VARIANTS; do
  python3 -B -u -m dycon_mag2.train --config dycon_mag2/config/diag/probe_$v.yaml --method dycon --seed 1001 \
    --tag diag_probe_$v > r_evals/mag2_field_20261214/diag/probe_$v.out 2>&1 &
  PID[$v]=$!; echo "PROBE START $v pid ${PID[$v]} $(date)" >> $LOG
done
while :; do
  sleep 30; alive=0
  used=$(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{printf "%.1f",(t-a)/1048576}' /proc/meminfo)
  for v in $VARIANTS; do
    kill -0 ${PID[$v]} 2>/dev/null || continue; alive=1
    if compgen -G "results_mag2/diag_probe_$v/dycon/seed1001/checkpoints/step_0002*" > /dev/null \
       || awk -v u=$used 'BEGIN{exit !(u>42)}'; then
      kids=$(pgrep -P ${PID[$v]} | tr "\n" " ")     # children first: killing the parent alone orphans its workers
      kill -TERM ${PID[$v]}; sleep 10; kill -KILL $kids ${PID[$v]} 2>/dev/null
      echo "PROBE STOP $v (used $used GiB) $(date)" >> $LOG
    fi
  done
  (( alive )) || break
done
for v in $VARIANTS; do                     # field gates at the 100k / 200k checkpoints
  RUN=results_mag2/diag_probe_$v/dycon/seed1001 OMP_NUM_THREADS=4 python3 -B r_evals/mag2_field_20261214/diag/timeline.py \
    1001 step_000100920 step_000200680 2>&1 | grep '^{' > r_evals/mag2_field_20261214/diag/timeline_$v.jsonl
done
echo "PROBES DONE ($VARIANTS) $(date)" >> $LOG
