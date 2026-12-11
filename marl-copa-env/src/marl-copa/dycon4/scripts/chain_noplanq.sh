#!/usr/bin/env bash
# v4 without the plan -> action channel (user, 2026-12-10): tr_A_v4_noplanQ (dycon4/agent_noplan.py,
# dycon4/config/v4_noplanq.yaml). Waits for chain_v5fl12.sh; refuses to start while another training runs.
#
# Step 1 - mode A, 6 seeds (1001 1003 1005 1007 1009 1011), 3 at a time; S5 final eval; the 1 seed farthest from the
#          median removed (excluded_seeds.yaml), as every 6-seed test arm.
# Step 2 - results_v4/noplanq_compare_S5.txt: tier lists vs +v4A_std and the A-QMIX memory baselines, trimmed, all
#          seeds, and on the same 6 seeds.
# Resumable; CHAIN_DRY=1 prints the commands. Log: results_v4/chain_noplanq.log
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_noplanq.sh
# Stop:          pkill -f "[c]hain_noplanq.sh"  then  pkill -INT -f "[d]ycon4.run_seeds"; pkill -f "[d]ycon4.(final_)?eval"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R4=results_v4
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-5}
SEEDS6="1001 1003 1005 1007 1009 1011"
TAG=tr_A_v4_noplanQ
CFG=dycon4/config/v4_noplanq.yaml
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $R4/chain_noplanq.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_(obs|evals|seeds12|v4abl|v5|v5fl12).sh" > /dev/null; do sleep 300; done
  if pgrep -f "[d]ycon[45]?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

has_eval() {   # TAG SET SEED...: every listed seed has a best_val final evaluation on SET
  local tag=$1 set_=$2 s; shift 2
  for s in "$@"; do compgen -G "$R4/$tag/dycon/seed$s/evals/${set_}_best_*/eval.json" > /dev/null || return 1; done
}

echo "=== 1. $TAG (--config $CFG), seeds $SEEDS6 $(date)"
ok=1
for s in $SEEDS6; do [[ -d $R4/$TAG/dycon/seed$s/best_val ]] || ok=0; done
if (( ok )); then echo "skip training $TAG: done"
elif [[ -d $R4/$TAG ]]; then echo "INCOMPLETE $R4/$TAG exists without every best_val: left alone"; exit 1
elif [[ $DRY == 1 ]]; then echo "DRY: python3 -B -u -m dycon4.run_seeds --tag $TAG --seeds $SEEDS6 --max_parallel $MAXPAR --config $CFG"
else
  free -g | sed 's/^/[memory] /'
  # shellcheck disable=SC2086
  python3 -B -u -m dycon4.run_seeds --tag $TAG --seeds $SEEDS6 --max_parallel $MAXPAR --config $CFG \
    || { echo "TRAINING FAILED: $TAG"; exit 1; }
fi
for s in $SEEDS6; do
  has_eval $TAG S5 $s && continue
  while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -u -m dycon4.final_eval --run $TAG/dycon/seed$s --set S5 --no_gif"; continue; fi
  python3 -B -u -m dycon4.final_eval --run $TAG/dycon/seed$s --set S5 --no_gif > /dev/null 2>&1 &
done
wait
[[ $DRY == 1 ]] || for s in $SEEDS6; do has_eval $TAG S5 $s || echo "FINAL EVAL FAILED: $TAG seed$s"; done
if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.outliers --tags $TAG --k 1 --write"
elif grep -q "^'$TAG':" dycon4/config/excluded_seeds.yaml; then echo "skip outliers $TAG: recorded"
else python3 -B -m dycon4.outliers --tags $TAG --k 1 --write | tee -a $R4/noplanq_outliers.txt
fi

echo "=== 2. tables $(date)"
TAGS="+v4A_std $TAG +v4A_noCons +AQMIX_memComm tr_AQ_mem +AQMIX_std"
if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare ($TAGS) > $R4/noplanq_compare_S5.txt"
else
  # shellcheck disable=SC2086
  { echo "### Outliers removed (+ runs: 2 of 12; 6-seed arms: 1) - tier list, Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std
    echo; echo "### All seeds (no removal)"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std --all-seeds
    echo; echo "### Same 6 seeds ($SEEDS6), all seeds kept"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std --all-seeds --seeds $SEEDS6
    echo; echo "### All seeds, Welch vs +AQMIX_memComm"
    python3 -B -m dycon4.compare --tags $TAGS --ref +AQMIX_memComm --all-seeds
  } > $R4/noplanq_compare_S5.txt 2>&1
fi
echo "=== all done $(date)"
