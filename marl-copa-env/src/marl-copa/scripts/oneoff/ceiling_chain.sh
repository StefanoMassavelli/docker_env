#!/bin/bash
# Ceiling test, all jobs (2027-01-01). Runs in the container from a frozen copy of the code, 6 at a time; finished jobs are skipped.
# Usage: bash scripts/oneoff/ceiling_chain.sh
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=1
MAPS="S5 S5_inv2 S5_inv3 S5_scarce S5_scarce_inv2 S5_scarce_inv3"
S6="1001 1003 1005 1007 1009 1011"; S12="$S6 1013 1015 1017 1019 1021 1023"
jobs() {
  for m in $MAPS; do echo "tr_A_v4 1001 $m 1000 greedy_go maps_go all_greedy_go all_go"; done
  for m in $MAPS; do for s in $S6; do for r in tr_A_v42 tr_A_v4; do echo "$r $s $m 300 maps all"; done; done; done
  for m in $MAPS; do for s in $S12; do for r in +v42A +v4A_std +v4A_noCons; do echo "$r $s $m 1000 self"; done; done
                     for s in $S6; do echo "tr_A_v42_noCons $s $m 1000 self"; done; done
}
one() { r=$1; s=$2; m=$3; n=$4; shift 4
  python3 -B scripts/oneoff/ceiling_test.py --run "$r" --seed "$s" --set "$m" --episodes "$n" --n_envs 20 --planner "$@" 2>&1 | grep -v Warning | tail -5; }
export -f one
jobs | xargs -P 6 -L 1 bash -c 'one "$@"' _
echo CEILING_COMPLETE
