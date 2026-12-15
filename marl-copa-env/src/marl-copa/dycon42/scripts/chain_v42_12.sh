#!/usr/bin/env bash
# DyCon v4.2, 12 seeds (user, 2026-12-15: "Add also 6 more seeds for v4.2 before the Mag2 new probe"). Unattended,
# under the shared training lock (after the v4.2 obs-0.2 training). Same pattern as dycon_mag1/scripts/chain_mag1_12.sh.
#
# 1. +v42A = tr_A_v42 (seeds 1001-1011, copied) + 6 new seeds 1013-1023 (dycon42/config/v42.yaml), 2 in parallel
#    (~15 GB per v4.2 training; host RAM guard at 50 GiB);
# 2. S5 final evaluation of the new seeds; the 2 seeds farthest from the median of 12 removed (every "+" run);
# 3. results_v42/v42_12_compare_S5.txt: tier lists vs +v4A_std and vs +COPA_std (trimmed and all seeds), and
#    results_v42/v42_12_vs_v4_paired.txt: paired S5 test vs +v4A_std on the 12 common seeds.
# Resumable; CHAIN_DRY=1 prints the commands. Log: results_v42/chain_v42_12.log
# Events for the watcher: "=== TRAINING START", "SEED END", "ALL SEEDS TRAINED", "EVALUATIONS DONE", "FAILED",
# "=== all done v42_12".
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
RR=results_v42
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-2}
EVAL_PAR=${EVAL_PAR:-3}
NEW6="1013 1015 1017 1019 1021 1023"
TAG=+v42A
SRC=tr_A_v42
PKG=dycon42
CFG=dycon42/config/v42.yaml
LOCK=results_v4/.train.lock
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $RR/chain_v42_12.log 2>&1
fi
echo "=== start v42_12 ($TAG = $SRC + $NEW6) $(date)"

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
has_eval() { local s; for s in "$@"; do compgen -G "$RR/$TAG/dycon/seed$s/evals/S5_best_*/eval.json" > /dev/null || return 1; done; }
trained() { local s; for s in $NEW6; do [[ -d $RR/$TAG/dycon/seed$s/best_val && -f $RR/$TAG/dycon/seed$s/completed.json ]] || return 1; done; }

# --- 1. training of the new seeds under the shared lock
if trained; then echo "skip training $TAG: done"
elif [[ -d $RR/$TAG ]]; then echo "INCOMPLETE $RR/$TAG exists without every best_val: left alone (TRAINING FAILED)"; exit 1
elif [[ $DRY == 1 ]]; then echo "DRY: flock $LOCK python3 -B -u -m $PKG.run_seeds --tag $TAG --seeds $NEW6 --max_parallel $MAXPAR --config $CFG"
else
  exec 9> "$LOCK"
  echo "waiting for the training lock $(date)"
  flock 9
  echo "=== TRAINING START $TAG $(date)"
  free -g | sed 's/^/[memory] /'
  ( for s in $NEW6; do
      until [[ -f $RR/$TAG/dycon/seed$s/completed.json ]]; do sleep 60; pgrep -f "[-]m $PKG[.]run_seeds --tag [+]v42A" > /dev/null || break; done
      [[ -f $RR/$TAG/dycon/seed$s/completed.json ]] && echo "SEED END $TAG seed$s $(date)"
    done ) &
  watcher=$!
  # shellcheck disable=SC2086
  python3 -B -u -m $PKG.run_seeds --tag $TAG --seeds $NEW6 --max_parallel $MAXPAR --config $CFG
  code=$?
  sleep 70; kill $watcher 2> /dev/null; wait $watcher 2> /dev/null
  flock -u 9; exec 9>&-
  (( code == 0 )) || { echo "TRAINING FAILED: $TAG (exit $code) $(date)"; exit 1; }
  echo "ALL SEEDS TRAINED $TAG $(date)"
fi

# --- 2. evaluations of the new seeds, copy of the 6 old ones, outliers (12 seeds: 2 removed)
for s in $NEW6; do
  has_eval $s && continue
  while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -u -m $PKG.final_eval --run $TAG/dycon/seed$s --set S5 --no_gif"; continue; fi
  OMP_NUM_THREADS=2 python3 -B -u -m $PKG.final_eval --run $TAG/dycon/seed$s --set S5 --no_gif > /dev/null 2>&1 &
done
wait
if [[ $DRY != 1 ]]; then
  fail=0; for s in $NEW6; do has_eval $s || { echo "FINAL EVAL FAILED: $TAG seed$s"; fail=1; }; done
  (( fail )) || echo "EVALUATIONS DONE $TAG $(date)"
fi
for d in $RR/$SRC/dycon/seed*; do
  [[ -d $d/best_val ]] || continue
  s=$(basename $d)
  [[ -d $RR/$TAG/dycon/$s ]] && continue
  run cp -a $d $RR/$TAG/dycon/$s || { echo "COPY FAILED: $d"; continue; }
  [[ $DRY == 1 ]] && continue
  python3 - "$RR/$TAG/dycon/$s" "$TAG" <<'PY'
import json, sys
from pathlib import Path
for f in Path(sys.argv[1]).glob('evals/*/eval.json'):          # the COPIES only: run id under the new tag
    d = json.loads(f.read_text())
    run_id = str(d.get('run', ''))
    if '/' in run_id:
        d['run'] = sys.argv[2] + run_id[run_id.index('/'):]
        f.write_text(json.dumps(d))
PY
  n1=$(find $d -type f | wc -l); n2=$(find $RR/$TAG/dycon/$s -type f | wc -l)
  [[ $n1 == "$n2" ]] && echo "copied $SRC/dycon/$s -> $TAG ($n2 files)" || echo "COPY MISMATCH $s: $n1 / $n2 files"
done
n=$(compgen -G "$RR/$TAG/dycon/seed*/evals/S5_best_*/eval.json" | sed 's#/evals/.*##' | sort -u | wc -l)
if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.outliers --tags $TAG --k 2 --write"
elif [[ $n != 12 ]]; then echo "OUTLIERS SKIPPED $TAG: $n seeds with an S5 evaluation"
elif grep -q "^'$TAG':" dycon4/config/excluded_seeds.yaml; then echo "skip outliers $TAG: recorded"
else python3 -B -m dycon4.outliers --tags $TAG --k 2 --write | tee -a $RR/v42_12_outliers.txt
fi

# --- 3. tables
OUT=$RR/v42_12_compare_S5.txt
TAGS="$TAG +v4A_std +COPA_std +mag1A +v5A_fl +AQMIX_memComm +AQMIX_std"
if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare ($TAGS) > $OUT"
else
  # shellcheck disable=SC2086
  { echo "### Outliers removed (+ runs: 2 of 12) - tier list, Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std
    echo; echo "### All seeds (no removal), Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std --all-seeds
    echo; echo "### All seeds, Welch vs +COPA_std"
    python3 -B -m dycon4.compare --tags $TAGS --ref +COPA_std --all-seeds
  } > "$OUT" 2>&1
fi
if [[ $DRY == 1 ]]; then echo "DRY: dycon42.paired --tag $TAG --ref +v4A_std > $RR/v42_12_vs_v4_paired.txt"
else python3 -B -m dycon42.paired --tag $TAG --ref +v4A_std --seeds 1001 1003 1005 1007 1009 1011 1013 1015 1017 1019 1021 1023 --out $RR/v42_12_vs_v4_paired.txt 2>&1 | grep "^DECISION\|paired difference"
fi
echo "=== all done v42_12 $(date)"
