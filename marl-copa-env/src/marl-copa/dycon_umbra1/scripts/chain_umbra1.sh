#!/usr/bin/env bash
# DyCon_Umbra1 test run (user, 2026-12-11): tr_A_umbra1 (UMBRA-lite V0), 6 seeds, S5, 1 outlier removed; tables vs
# +v4A_std, v5 EB / FL, Mag1 and the A-QMIX baselines in results_umbra1/umbra1_compare_S5.txt. Waits for the shared
# training lock (one 6-seed launch at a time).
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon_umbra1/scripts/chain_umbra1.sh
# Stop:          pkill -f "[c]hain_umbra1.sh|[c]hain_arm.sh dycon_umbra1 "; pkill -INT -f "[d]ycon_umbra1.run_seeds"
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
# 2026-12-11: the v5 FL generalisation check (dycon5/scripts/chain_v5gen.sh) runs right after the auxQ training
while pgrep -f "[c]hain_v5gen.sh" > /dev/null; do sleep 60; done
exec bash scripts/chain_arm.sh dycon_umbra1 tr_A_umbra1 dycon_umbra1/config/umbra1.yaml results_umbra1 umbra1 \
  "+v4A_std tr_A_v5_eb +v5A_fl tr_A_mag1 +AQMIX_memComm +AQMIX_std" "tr_A_v5_eb"
