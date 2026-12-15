#!/usr/bin/env bash
# HISTORICAL (renamed 2026-12-15): the aborted dynamic-K (cap 6) run, moved to results_v42/_aborted_tr_A_v42_K6_20261214.
# dycon42/config/v42.yaml now has 3 fixed rounds; the v4.2 run itself (tr_A_v42) came from scripts/chain_20261214.sh.
# DyCon v4.2, 6 seeds (user, 2026-12-13: "a 6 seeds DyCon6 run using explicit jobs like DyCon4, but still with a
# dynamic number of rounds"; aim: complementary jobs, more reward). Unattended; no gate.
#
# 1. scripts/chain_arm.sh: waits for the shared training lock (after the Mag1 12-seed training), trains tr_A_v42_K6
#    (seeds 1001-1011, dycon42/config/v42.yaml), S5 final evaluations, 1 outlier removed, tier lists vs +v4A_std and
#    vs tr_A_v42_latent / +v5A_fl -> results_v42/v42_compare_S5.txt;
# 2. results_v42/v42_homogeneity.txt: the problem-3 measures of every seed next to v4 / v5 (and v42's 3 seeds).
# Log: results_v42/chain_v42_K6.log. Start (host):
#   docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon42/scripts/chain_v42_K6.sh
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
RR=results_v42
bash scripts/chain_arm.sh dycon42 tr_A_v42_K6 dycon42/config/v42.yaml $RR v42 \
  "+v4A_std tr_A_v42_latent +mag1A tr_A_mag1 +v5A_fl tr_A_v5_eb +AQMIX_memComm +AQMIX_std +COPA_std" "tr_A_v42_latent +v5A_fl" || exit 1
[[ ${CHAIN_DRY:-0} == 1 ]] && { echo "DRY: python3 -B -m dycon42.homogeneity --root $RR --tag tr_A_v42_K6 --compare --label v42"; exit 0; }
{
  echo "=== homogeneity $(date)"
  python3 -B -m dycon42.homogeneity --root $RR --tag tr_A_v42_K6 --compare --label v42 --out $RR/v42_homogeneity.txt > /dev/null 2>&1 \
    && { grep -a "^v42_3seeds\|^v42 " $RR/v42_latent_homogeneity.txt $RR/gate_3seeds.txt 2>/dev/null | head -1 | sed 's/^[^:]*://' >> $RR/v42_homogeneity.txt
         echo "HOMOGENEITY DONE: $(grep -a '^v42' $RR/v42_homogeneity.txt)"; } \
    || echo "HOMOGENEITY FAILED"
  echo "=== all done v42 chain $(date)"
} >> $RR/chain_v42_K6.log 2>&1
