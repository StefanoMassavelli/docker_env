#!/bin/bash
# Short probes before the 2026-12-17 chain (plan 2026-12-16, verification step 2): Mag3 and the v4.2 learned-merge arm,
# seed 1001, in parallel; each stopped after its 200k checkpoint, or both if the host RAM exceeds 42 GiB.
# Run inside the container: flock results_v4/.train.lock bash r_evals/mag3_field_20261217/run_probes.sh
cd /root/marl-copa; export PYTHONPATH=/root/marl-copa
D=r_evals/mag3_field_20261217
LOG=$D/probes.log
declare -A PID CK
python3 -B -u -m dycon_mag3.train --config dycon_mag3/config/mag3.yaml --method dycon --seed 1001 --tag probe_mag3 \
  > $D/probe_mag3.out 2>&1 &
PID[mag3]=$!; CK[mag3]=results_mag3/probe_mag3/dycon/seed1001/checkpoints
python3 -B -u -m dycon42.train --config dycon42/config/v42_lmerge.yaml --method dycon --seed 1001 --tag probe_lmerge \
  > $D/probe_lmerge.out 2>&1 &
PID[lmerge]=$!; CK[lmerge]=results_v42/probe_lmerge/dycon/seed1001/checkpoints
echo "PROBE START mag3 pid ${PID[mag3]} lmerge pid ${PID[lmerge]} $(date)" >> $LOG
peak=0
while :; do
  sleep 30; alive=0
  used=$(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{printf "%.1f",(t-a)/1048576}' /proc/meminfo)
  peak=$(awk -v a=$peak -v b=$used 'BEGIN{print (b>a)?b:a}')
  for v in mag3 lmerge; do
    kill -0 ${PID[$v]} 2>/dev/null || continue; alive=1
    if compgen -G "${CK[$v]}/step_0002*" > /dev/null || awk -v u=$used 'BEGIN{exit !(u>42)}'; then
      kids=$(pgrep -P ${PID[$v]} | tr "\n" " ")     # children first: killing the parent alone orphans its workers
      kill -TERM ${PID[$v]}; sleep 10; kill -KILL $kids ${PID[$v]} 2>/dev/null
      echo "PROBE STOP $v (used $used GiB, peak $peak GiB) $(date)" >> $LOG
    fi
  done
  (( alive )) || break
done
steps=$(ls ${CK[mag3]} 2>/dev/null | tr "\n" " ")
RUN=results_mag3/probe_mag3/dycon/seed1001 OMP_NUM_THREADS=4 python3 -B $D/timeline.py $steps 2>&1 | grep '^{' > $D/timeline_probe.jsonl
echo "PROBES DONE peak $peak GiB $(date)" >> $LOG
