#!/usr/bin/env bash
# DyCon v4.2, observation radius 0.2, 6 seeds (user 2026-12-14, after the rename decision of 2026-12-15).
# 1. scripts/chain_arm.sh: shared training lock, tr_A_v42_obs02 (seeds 1001-1011, 2 in parallel: ~15 GB per v4.2
#    training, host RAM guard at 50 GiB), S5 final evaluations, 1 outlier removed, tier lists in
#    results_v42/v42_obs02_compare_S5.txt (vs +v4A_std, tr_A_v42, +v4A_obs02);
# 2. paired S5 tests on the same seeds: vs +v4A_obs02 (same radius) and vs tr_A_v42 (radius 0.1)
#    -> results_v42/v42_obs02_paired.txt.
# Inside the container: nohup bash dycon42/scripts/chain_v42_obs02.sh > /dev/null 2>&1 &   (CHAIN_DRY=1: print only)
# Log: results_v42/chain_v42_obs02.log (chain_arm events) + the paired lines.
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
export PYTHONPATH=$PWD
LOG=results_v42/chain_v42_obs02.log
CHAIN_MAX_PARALLEL=${CHAIN_MAX_PARALLEL:-2} \
  bash scripts/chain_arm.sh dycon42 tr_A_v42_obs02 dycon42/config/v42_obs02.yaml results_v42 v42_obs02 \
  "tr_A_v42 +v4A_obs02 +v4A_std tr_A_v42_latent +COPA_std +AQMIX_memComm" "+v4A_obs02 tr_A_v42"
code=$?
[[ ${CHAIN_DRY:-0} == 1 ]] && { echo "DRY: dycon42.paired --tag tr_A_v42_obs02 --ref +v4A_obs02 / --ref tr_A_v42"; exit 0; }
{
  for ref in +v4A_obs02 tr_A_v42; do
    echo "=== paired vs $ref"; python3 -B -m dycon42.paired --tag tr_A_v42_obs02 --ref $ref 2>&1
  done
} > results_v42/v42_obs02_paired.txt
echo "PAIRED DONE (arm exit $code) $(date)" >> $LOG
echo "=== all done chain_v42_obs02 $(date)" >> $LOG
