#!/usr/bin/env bash
# Sequence of 2026-12-14 (user), unattended, in the container (shared training lock results_v4/.train.lock):
#   A. Magnet2: tr_A_mag2, seeds 1001 1003 1005 (no outlier removal) -> S5 evaluations -> results_mag2/mag2_compare_S5.txt
#      -> learned-vs-reality field report r_evals/mag2_field_20261214/ (in the background, CPU)   "MAG2 REPORT READY"
#   B. corrected v42 (3 fixed rounds, compact replay): tr_A_v42, 6 seeds -> S5 evaluations -> results_v42/v42_compare_S5.txt
#      -> paired test vs +v4A_std on the same seeds -> results_v42/v42_vs_v4_paired.txt               "DECISION ..."
# Step C (rename v42 -> v4.2 and the obs-radius-0.2 run) is done by hand after the decision.
# Parallel trainings: PAR_MAG2 / PAR_V42 (set from the RAM probes). The host RAM guard (scripts/host_ram_guard.sh)
# kills everything above 50 GiB. CHAIN_DRY=1 prints the commands. Log: results_v4/chain_20261214.log
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
DRY=${CHAIN_DRY:-0}
PAR_MAG2=${PAR_MAG2:-3}
PAR_V42=${PAR_V42:-3}
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> results_v4/chain_20261214.log 2>&1
fi
run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; else "$@"; fi; }
echo "=== start chain_20261214 $(date) (PAR_MAG2=$PAR_MAG2 PAR_V42=$PAR_V42)"

# --- A. Magnet2
export CHAIN_DRY=$DRY
CHAIN_SEEDS="1001 1003 1005" CHAIN_K_OUT=0 CHAIN_MAX_PARALLEL=$PAR_MAG2 \
  bash scripts/chain_arm.sh dycon_mag2 tr_A_mag2 dycon_mag2/config/mag2.yaml results_mag2 mag2 \
  "+v4A_std +mag1A +v5A_fl +COPA_std +AQMIX_memComm +AQMIX_std" "+mag1A" \
  && echo "MAG2 ARM DONE $(date)" || echo "MAG2 ARM FAILED $(date)"
if [[ $DRY == 1 ]]; then echo "DRY: python3 -B r_evals/mag2_field_20261214/compare.py --tag tr_A_mag2 --seeds 1001 1003 1005 &"
elif compgen -G "results_mag2/tr_A_mag2/dycon/seed100[135]/best_val" > /dev/null; then
  ( OMP_NUM_THREADS=2 python3 -B r_evals/mag2_field_20261214/compare.py --tag tr_A_mag2 --seeds 1001 1003 1005 \
      > r_evals/mag2_field_20261214/compare.log 2>&1 \
    && echo "MAG2 REPORT READY $(date)" || echo "MAG2 REPORT FAILED $(date)" ) &
  report=$!
fi

# --- B. corrected v42
if [[ -d results_v42/tr_A_v42_K6 && ! -f results_v42/tr_A_v42_K6/dycon/seed1001/completed.json ]]; then
  run mv results_v42/tr_A_v42_K6 results_v42/_aborted_tr_A_v42_K6_20261214
fi
CHAIN_MAX_PARALLEL=$PAR_V42 \
  bash scripts/chain_arm.sh dycon42 tr_A_v42 dycon42/config/v42.yaml results_v42 v42 \
  "+v4A_std +mag1A tr_A_mag2 +v5A_fl +AQMIX_memComm +AQMIX_std +COPA_std" "" \
  && echo "V42 ARM DONE $(date)" || echo "V42 ARM FAILED $(date)"
if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon42.paired --tag tr_A_v42 --out results_v42/v42_vs_v4_paired.txt"
else
  python3 -B -m dycon42.paired --tag tr_A_v42 --out results_v42/v42_vs_v4_paired.txt 2> /dev/null | grep "^DECISION" \
    || echo "DECISION FAILED"
  [[ -n ${report:-} ]] && wait "$report"
fi
echo "=== all done chain_20261214 $(date)"
