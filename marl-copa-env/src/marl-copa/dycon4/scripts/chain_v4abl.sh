#!/usr/bin/env bash
# 12-seed mode-B v4, deployment-memory and consensus-timing ablations (user, 2026-12-07). Unattended; refuses to start
# while another training runs.
#
# Step 1 - +v4B_std = tr_Bego_v4 (mode B + ego, v4.yaml): its 5 seeds (1001-1009) copied + 7 new seeds 1011-1023;
#          S5 final eval of the new seeds; the 2 seeds farthest from the median removed (excluded_seeds.yaml), as for
#          every "+" run.
# Step 2 - mode-A ablations, 6 seeds (1001 1003 1005 1007 1009 1011), 3 at a time; S5 final eval; the 1 seed
#          farthest from the median removed (user: "remove the outlier"):
#            tr_A_v4_gru73   GRU memory zeroed every 73 steps   (dycon4/config/v4_gru73.yaml; map not reset)
#            tr_A_v4_gru37   GRU memory zeroed every 37 steps   (v4_gru37.yaml)
#            tr_A_v4_c4      consensus (K = 3) every 4 steps     (v4_c4.yaml)
#            tr_A_v4_cevent  consensus only on new observations  (v4_cevent.yaml)
# Step 3 - results_v4/v4abl_compare_S5.txt: tier lists vs +v4A_std, trimmed and all seeds, also on the same 6 seeds.
# Resumable; CHAIN_DRY=1 prints the commands. Log: results_v4/chain_v4abl.log
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_v4abl.sh
# Stop:          pkill -f "[c]hain_v4abl.sh"  then  pkill -INT -f "[d]ycon4?.run_seeds"; pkill -f "[d]ycon4?.(final_)?eval"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R4=results_v4
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-5}
NEW7="1011 1013 1015 1017 1019 1021 1023"
SEEDS6="1001 1003 1005 1007 1009 1011"
ARMS="tr_A_v4_gru73:v4_gru73 tr_A_v4_gru37:v4_gru37 tr_A_v4_c4:v4_c4 tr_A_v4_cevent:v4_cevent"
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $R4/chain_v4abl.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_(obs|evals|seeds12).sh" > /dev/null; do sleep 300; done
  if pgrep -f "[d]ycon4?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
has_eval() {   # TAG SET SEED...: every listed seed has a best_val final evaluation on SET
  local tag=$1 set_=$2 s; shift 2
  for s in "$@"; do compgen -G "$R4/$tag/dycon/seed$s/evals/${set_}_best_*/eval.json" > /dev/null || return 1; done
}
# evals TAG SEED...: S5 final evaluation of the listed seeds that have none, EVAL_PAR at a time
evals() {
  local tag=$1 s; shift
  for s in "$@"; do
    has_eval $tag S5 $s && continue
    while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
    if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -u -m dycon4.final_eval --run $tag/dycon/seed$s --set S5 --no_gif"; continue; fi
    python3 -B -u -m dycon4.final_eval --run $tag/dycon/seed$s --set S5 --no_gif > /dev/null 2>&1 &
  done
  wait
  [[ $DRY == 1 ]] || for s in "$@"; do has_eval $tag S5 $s || echo "FINAL EVAL FAILED: $tag seed$s"; done
}
# train TAG "SEEDS" FLAGS...: new seeds of a run (skipped when all have best_val; refused for a partial folder)
train() {
  local tag=$1 seeds=$2 s ok=1; shift 2
  for s in $seeds; do [[ -d $R4/$tag/dycon/seed$s/best_val ]] || ok=0; done
  if (( ok )); then echo "skip training $tag: done"; return 0; fi
  if [[ -d $R4/$tag ]]; then echo "INCOMPLETE $R4/$tag exists without every best_val: left alone, run skipped"; return 1; fi
  [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
  # shellcheck disable=SC2086
  run python3 -B -u -m dycon4.run_seeds --tag $tag --seeds $seeds --max_parallel $MAXPAR "$@" \
    || { echo "TRAINING FAILED: $tag"; return 1; }
}
# outliers TAG K: record the K seeds farthest from the median (once)
outliers() {
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.outliers --tags $1 --k $2 --write"; return 0; fi
  grep -q "^'$1':" dycon4/config/excluded_seeds.yaml && { echo "skip outliers $1: recorded"; return 0; }
  python3 -B -m dycon4.outliers --tags $1 --k $2 --write | tee -a $R4/v4abl_outliers.txt
}

echo "=== 1. +v4B_std = tr_Bego_v4 + seeds $NEW7 $(date)"
if train +v4B_std "$NEW7" --obs-mode B --ego; then
  # shellcheck disable=SC2086
  evals +v4B_std $NEW7
  for d in $R4/tr_Bego_v4/dycon/seed*; do
    [[ -d $d/best_val ]] || continue
    s=$(basename $d)
    [[ -d $R4/+v4B_std/dycon/$s ]] && continue
    run cp -a $d $R4/+v4B_std/dycon/$s || { echo "COPY FAILED: $d"; continue; }
    [[ $DRY == 1 ]] && continue
    python3 - "$R4/+v4B_std/dycon/$s" "+v4B_std" <<'PY'
import json, sys
from pathlib import Path
for f in Path(sys.argv[1]).glob('evals/*/eval.json'):          # the COPIES only: run id under the new tag
    d = json.loads(f.read_text())
    run_id = str(d.get('run', ''))
    if '/' in run_id:
        d['run'] = sys.argv[2] + run_id[run_id.index('/'):]
        f.write_text(json.dumps(d))
PY
    n1=$(find $d -type f | wc -l); n2=$(find $R4/+v4B_std/dycon/$s -type f | wc -l)
    [[ $n1 == "$n2" ]] && echo "copied tr_Bego_v4/dycon/$s -> +v4B_std ($n2 files)" || echo "COPY MISMATCH $s: $n1 / $n2 files"
  done
  n=$(compgen -G "$R4/+v4B_std/dycon/seed*/evals/S5_best_*/eval.json" | sed 's#/evals/.*##' | sort -u | wc -l)
  [[ $DRY == 1 || $n == 12 ]] && outliers +v4B_std 2 || echo "OUTLIERS SKIPPED +v4B_std: $n seeds with an S5 evaluation"
fi

echo "=== 2. ablations, seeds $SEEDS6 $(date)"
for arm in $ARMS; do
  tag=${arm%%:*}; cfg=${arm#*:}
  echo "=== $tag (--config dycon4/config/$cfg.yaml) $(date)"
  if train $tag "$SEEDS6" --config dycon4/config/$cfg.yaml; then
    # shellcheck disable=SC2086
    evals $tag $SEEDS6
    outliers $tag 1
  fi
done

echo "=== 3. tables $(date)"
TAGS="+v4A_std +v4B_std tr_A_v4_gru73 tr_A_v4_gru37 tr_A_v4_c4 tr_A_v4_cevent"
if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare ($TAGS) > $R4/v4abl_compare_S5.txt"
else
  # shellcheck disable=SC2086
  { echo "### Outliers removed (+ runs: 2 of 12; ablations: 1 of 6) - tier list, Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std
    echo; echo "### All seeds (no removal)"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std --all-seeds
    echo; echo "### Same 6 seeds ($SEEDS6), all seeds kept"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std --all-seeds --seeds $SEEDS6
  } > $R4/v4abl_compare_S5.txt 2>&1
fi
echo "=== all done $(date)"
