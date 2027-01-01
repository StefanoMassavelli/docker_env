#!/usr/bin/env bash
# One 6-seed test arm, unattended (user, 2026-12-11: "6 seeds chain" for the auxQ arm, DyCon_Mag1 and DyCon_Umbra1).
# Used by archive/scripts/chain_20261217.sh and scripts/chain_ablations_20261217.sh.
#
#   bash scripts/chain_arm.sh PKG TAG CONFIG RESULTS_ROOT NAME "COMPARE_TAGS" ["EXTRA_REF ..."]
#
# RESULTS_ROOT: the data folder of the runs, e.g. ablations/v4.2/noGRU/data; exported as $DYCON_RESULTS_ROOT, so PKG
# trains / evaluates there (dycon.paths.results_root; user 2026-12-17).
# 1. waits for the shared training lock (results/.train.lock, flock): only ONE 6-seed launch trains at a time,
#    3 seeds in parallel (about 10 GB RAM per training, 62 GB host: at most 3 trainings at once);
# 2. trains TAG, seeds 1001-1011 (PKG.run_seeds --config CONFIG), releases the lock;
# 3. S5 final evaluation of every seed (PKG.final_eval, EVAL_PAR at a time), the 1 seed farthest from the median removed;
# 4. RESULTS_ROOT/NAME_compare_S5.txt: tier lists vs +v4A_std (trimmed, all seeds, same 6 seeds) and vs each EXTRA_REF.
# Resumable; CHAIN_DRY=1 prints the commands. Log: RESULTS_ROOT/chain_NAME.log
# Events for the watcher: "=== TRAINING START", "SEED END <tag> seedN", "ALL SEEDS TRAINED", "EVALUATIONS DONE",
# "TRAINING FAILED", "FINAL EVAL FAILED", "=== all done".
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1   # the tree holding this script (/root/marl-copa in the container)
PKG=$1 TAG=$2 CFG=$3 RR=$4 NAME=$5 CMP=$6 EXTRA=${7:-}
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-3}
SEEDS6=${CHAIN_SEEDS:-"1001 1003 1005 1007 1009 1011"}   # CHAIN_SEEDS: another seed list (2026-12-14)
KOUT=${CHAIN_K_OUT:-1}                                   # CHAIN_K_OUT: seeds removed as outliers (0 = none)
LOCK=results/.train.lock
export DYCON_RESULTS_ROOT=$RR
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  mkdir -p "$RR"
  exec >> "$RR/chain_$NAME.log" 2>&1
fi
echo "=== start $NAME ($TAG, $PKG, --config $CFG) $(date)"

has_eval() {   # SEED...: every listed seed has a best_val S5 final evaluation
  local s
  for s in "$@"; do compgen -G "$RR/$TAG/dycon/seed$s/evals/S5_best_*/eval.json" > /dev/null || return 1; done
}
all_trained() { local s; for s in $SEEDS6; do [[ -d $RR/$TAG/dycon/seed$s/best_val && -f $RR/$TAG/dycon/seed$s/completed.json ]] || return 1; done; }

# --- 1-2. training under the shared lock
if all_trained; then echo "skip training $TAG: done"
elif [[ -d $RR/$TAG ]]; then echo "INCOMPLETE $RR/$TAG exists without every best_val: left alone (TRAINING FAILED)"; exit 1
elif [[ $DRY == 1 ]]; then echo "DRY: flock $LOCK python3 -B -u -m $PKG.run_seeds --tag $TAG --seeds $SEEDS6 --max_parallel $MAXPAR --config $CFG"
else
  exec 9> "$LOCK"
  echo "waiting for the training lock $(date)"
  flock 9
  echo "=== TRAINING START $TAG $(date)"
  free -g | sed 's/^/[memory] /'
  # seed-end watcher: one line per finished seed (completed.json appears at the end of a seed's training)
  ( for s in $SEEDS6; do
      until [[ -f $RR/$TAG/dycon/seed$s/completed.json ]]; do sleep 60; pgrep -f "[-]m $PKG[.]run_seeds --tag $TAG" > /dev/null || break; done
      [[ -f $RR/$TAG/dycon/seed$s/completed.json ]] && echo "SEED END $TAG seed$s $(date)"
    done ) &
  watcher=$!
  # shellcheck disable=SC2086
  python3 -B -u -m $PKG.run_seeds --tag $TAG --seeds $SEEDS6 --max_parallel $MAXPAR --config $CFG
  code=$?
  sleep 70; kill $watcher 2> /dev/null; wait $watcher 2> /dev/null
  flock -u 9; exec 9>&-
  (( code == 0 )) || { echo "TRAINING FAILED: $TAG (exit $code) $(date)"; exit 1; }
  echo "ALL SEEDS TRAINED $TAG $(date)"
fi

# --- 3. evaluations + outlier
for s in $SEEDS6; do
  has_eval $s && continue
  while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -u -m $PKG.final_eval --run $TAG/dycon/seed$s --set S5 --no_gif"; continue; fi
  OMP_NUM_THREADS=2 python3 -B -u -m $PKG.final_eval --run $TAG/dycon/seed$s --set S5 --no_gif > /dev/null 2>&1 &
done
wait
if [[ $DRY != 1 ]]; then
  fail=0; for s in $SEEDS6; do has_eval $s || { echo "FINAL EVAL FAILED: $TAG seed$s"; fail=1; }; done
  (( fail )) || echo "EVALUATIONS DONE $TAG $(date)"
fi
if (( KOUT == 0 )); then echo "no outlier removal for $TAG (CHAIN_K_OUT=0)"
elif [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.outliers --tags $TAG --k $KOUT --write"
elif grep -q "^'$TAG':" dycon4/config/excluded_seeds.yaml; then echo "skip outliers $TAG: recorded"
else python3 -B -m dycon4.outliers --tags $TAG --k $KOUT --write | tee -a "$RR/${NAME}_outliers.txt"
fi

# --- 4. tables
OUT=$RR/${NAME}_compare_S5.txt
if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare ($TAG $CMP) > $OUT"
else
  # shellcheck disable=SC2086
  { echo "### $TAG - outliers removed (+ runs: 2 of 12; 6-seed arms: 1) - tier list, Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAG $CMP --ref +v4A_std
    echo; echo "### All seeds (no removal)"
    python3 -B -m dycon4.compare --tags $TAG $CMP --ref +v4A_std --all-seeds
    echo; echo "### Same seeds ($SEEDS6), all seeds kept"
    python3 -B -m dycon4.compare --tags $TAG $CMP --ref +v4A_std --all-seeds --seeds $SEEDS6
    for ref in $EXTRA; do
      echo; echo "### All seeds, Welch vs $ref"
      python3 -B -m dycon4.compare --tags $TAG $CMP --ref $ref --all-seeds
    done
  } > "$OUT" 2>&1
fi
echo "=== all done $NAME $(date)"
