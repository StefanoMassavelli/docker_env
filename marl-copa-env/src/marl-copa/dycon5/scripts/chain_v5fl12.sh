#!/usr/bin/env bash
# DyCon v5 fully latent (FL), 12 seeds (user, 2026-12-10: "run other 6 seeds of v5 FL so to have a comparison with v4").
# Unattended; refuses to start while another training runs.
#
# Step 1 - +v5A_fl = tr_A_v5_fl (mode A, dycon5/config/v5_fl.yaml): its 6 seeds (1001-1011) copied + 6 new seeds
#          1013-1023; S5 final eval of the new seeds; the 2 seeds farthest from the median removed (excluded_seeds.yaml),
#          as for every "+" run (12 seeds).
# Step 2 - results_v5/v5fl12_compare_S5.txt: tier lists vs +v4A_std (12 seeds), all seeds and trimmed.
# Resumable; CHAIN_DRY=1 prints the commands. Log: results_v5/chain_v5fl12.log
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon5/scripts/chain_v5fl12.sh
# Stop:          pkill -f "[c]hain_v5fl12.sh"  then  pkill -INT -f "[d]ycon5.run_seeds"; pkill -f "[d]ycon5.(final_)?eval"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R5=results_v5
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-5}
NEW6="1013 1015 1017 1019 1021 1023"
TAG=+v5A_fl
SRC=tr_A_v5_fl
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $R5/chain_v5fl12.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_(obs|evals|seeds12|v4abl|v5).sh" > /dev/null; do sleep 300; done
  if pgrep -f "[d]ycon[45]?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
has_eval() {   # TAG SET SEED...: every listed seed has a best_val final evaluation on SET
  local tag=$1 set_=$2 s; shift 2
  for s in "$@"; do compgen -G "$R5/$tag/dycon/seed$s/evals/${set_}_best_*/eval.json" > /dev/null || return 1; done
}
evals() {      # TAG SEED...: S5 final evaluation of the listed seeds that have none, EVAL_PAR at a time
  local tag=$1 s; shift
  for s in "$@"; do
    has_eval $tag S5 $s && continue
    while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
    if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -u -m dycon5.final_eval --run $tag/dycon/seed$s --set S5 --no_gif"; continue; fi
    python3 -B -u -m dycon5.final_eval --run $tag/dycon/seed$s --set S5 --no_gif > /dev/null 2>&1 &
  done
  wait
  [[ $DRY == 1 ]] || for s in "$@"; do has_eval $tag S5 $s || echo "FINAL EVAL FAILED: $tag seed$s"; done
}

echo "=== 1. $TAG = $SRC + seeds $NEW6 $(date)"
ok=1
for s in $NEW6; do [[ -d $R5/$TAG/dycon/seed$s/best_val ]] || ok=0; done
if (( ok )); then echo "skip training $TAG: done"
elif [[ -d $R5/$TAG ]]; then echo "INCOMPLETE $R5/$TAG exists without every best_val: left alone"; exit 1
else
  [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
  # shellcheck disable=SC2086
  run python3 -B -u -m dycon5.run_seeds --tag $TAG --seeds $NEW6 --max_parallel $MAXPAR \
      --config dycon5/config/v5_fl.yaml || { echo "TRAINING FAILED: $TAG"; exit 1; }
fi
# shellcheck disable=SC2086
evals $TAG $NEW6
for d in $R5/$SRC/dycon/seed*; do
  [[ -d $d/best_val ]] || continue
  s=$(basename $d)
  [[ -d $R5/$TAG/dycon/$s ]] && continue
  run cp -a $d $R5/$TAG/dycon/$s || { echo "COPY FAILED: $d"; continue; }
  [[ $DRY == 1 ]] && continue
  python3 - "$R5/$TAG/dycon/$s" "$TAG" <<'PY'
import json, sys
from pathlib import Path
for f in Path(sys.argv[1]).glob('evals/*/eval.json'):          # the COPIES only: run id under the new tag
    d = json.loads(f.read_text())
    run_id = str(d.get('run', ''))
    if '/' in run_id:
        d['run'] = sys.argv[2] + run_id[run_id.index('/'):]
        f.write_text(json.dumps(d))
PY
  n1=$(find $d -type f | wc -l); n2=$(find $R5/$TAG/dycon/$s -type f | wc -l)
  [[ $n1 == "$n2" ]] && echo "copied $SRC/dycon/$s -> $TAG ($n2 files)" || echo "COPY MISMATCH $s: $n1 / $n2 files"
done
n=$(compgen -G "$R5/$TAG/dycon/seed*/evals/S5_best_*/eval.json" | sed 's#/evals/.*##' | sort -u | wc -l)
if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.outliers --tags $TAG --k 2 --write"
elif [[ $n != 12 ]]; then echo "OUTLIERS SKIPPED $TAG: $n seeds with an S5 evaluation"
elif grep -q "^'$TAG':" dycon4/config/excluded_seeds.yaml; then echo "skip outliers $TAG: recorded"
else python3 -B -m dycon4.outliers --tags $TAG --k 2 --write | tee -a $R5/v5_outliers.txt
fi

echo "=== 2. tables $(date)"
TAGS="+v4A_std +v4A_obs02 $TAG tr_A_v5_eb"
if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare ($TAGS) > $R5/v5fl12_compare_S5.txt"
else
  # shellcheck disable=SC2086
  { echo "### Outliers removed (+ runs: 2 of 12; tr_ test run: 1 of 6) - tier list, Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std
    echo; echo "### All seeds (no removal)"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std --all-seeds
  } > $R5/v5fl12_compare_S5.txt 2>&1
fi
echo "=== all done $(date)"
