#!/bin/bash
# S3 / S4 / S5_inv2 / S5_inv3 final evaluations of the "+" runs for the v4.2 report (user, 2026-12-16).
# Run inside the container from /root/marl-copa:   nohup bash r_evals/v42_report_20261216/make/evals.sh &
# One process per (seed, set), at most EVAL_PAR at a time; done evaluations are skipped; per-job timeout
# (freeze guard); a job is started only if MemAvailable >= MIN_AVAIL_GB. Log: make/evals.log
set -u
cd /root/marl-copa || exit 1
LOG=r_evals/v42_report_20261216/make/evals.log
exec >> $LOG 2>&1
EVAL_PAR=${EVAL_PAR:-5}
MIN_AVAIL_GB=${MIN_AVAIL_GB:-8}
SETS="S3 S4 S5_inv2 S5_inv3"
SEEDS="1001 1003 1005 1007 1009 1011 1013 1015 1017 1019 1021 1023"
# root tag method package
RUNS="results_v4:+COPA_std:copa:dycon4 results_v4:+AQMIX_std:aqmix:dycon4 results_v4:+v4A_std:dycon:dycon4 results_v42:+v42A:dycon:dycon42"
echo "=== start $(date)"
avail_gb() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
job() {   # root tag method pkg seed set
  local root=$1 tag=$2 m=$3 pkg=$4 s=$5 set_=$6
  echo "START $tag seed$s $set_ $(date +%H:%M:%S)"
  OMP_NUM_THREADS=2 timeout 100m nice -n 10 python3 -B -u -m $pkg.final_eval --run $tag/$m/seed$s --set $set_ --no_gif \
    > /dev/null 2>&1
  if compgen -G "$root/$tag/$m/seed$s/evals/${set_}_best_*/eval.json" > /dev/null; then
    echo "DONE  $tag seed$s $set_ $(date +%H:%M:%S)"
  else
    echo "FAILED $tag seed$s $set_ (exit $?) $(date +%H:%M:%S)"
  fi
}
for spec in $RUNS; do
  IFS=: read -r root tag m pkg <<< "$spec"
  for set_ in $SETS; do
    for s in $SEEDS; do
      compgen -G "$root/$tag/$m/seed$s/evals/${set_}_best_*/eval.json" > /dev/null && continue
      while (( $(jobs -rp | wc -l) >= EVAL_PAR )) || (( $(avail_gb) < MIN_AVAIL_GB )); do sleep 10; done
      job $root $tag $m $pkg $s $set_ &
      sleep 3
    done
  done
done
wait
echo "=== all evals done $(date)"
