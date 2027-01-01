#!/usr/bin/env bash
# User 2026-12-18: arm noMap (claims on, map merge off) queued after lmerge. The chain shell was stopped while lmerge
# trains; when lmerge's chain_arm.sh exits, chain_20261217.sh starts again (finished arms are skipped).
cd /root/marl-copa || exit 1
while pgrep -f "[c]hain_arm.sh dycon42 tr_A_v42_lmerge" > /dev/null; do sleep 60; done
echo "=== RESUME: restarting chain_20261217 (noMap queued after lmerge, user 2026-12-18) $(date)" >> results_v42/chain_20261217.log
exec bash scripts/chain_20261217.sh
