#!/usr/bin/env bash
# Problem 1 (user, 2026-12-11): v4 with an auxiliary plan-aware critic, tr_A_v4_auxQ (dycon4/agent_auxq.py,
# dycon4/config/v4_auxq.yaml). 6 seeds, S5, 1 outlier removed; tables vs +v4A_std, noplanQ and the A-QMIX memory
# baselines in results_v4/auxq_compare_S5.txt. Shares the training lock with chain_mag1 / chain_umbra1.
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_auxq.sh
# Stop:          pkill -f "[c]hain_auxq.sh|[c]hain_arm.sh dycon4 "; pkill -INT -f "[d]ycon4.run_seeds --tag tr_A_v4_auxQ"
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
exec bash scripts/chain_arm.sh dycon4 tr_A_v4_auxQ dycon4/config/v4_auxq.yaml results_v4 auxq \
  "+v4A_std tr_A_v4_noplanQ +v4A_noCons +AQMIX_memComm tr_AQ_mem +AQMIX_std" "tr_A_v4_noplanQ +AQMIX_memComm"
