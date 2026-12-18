#!/usr/bin/env bash
# DyCon v5 test training (user, 2026-12-09: "only 6 seeds then trim one, it is a test run"). Unattended; refuses to
# start while another training runs.
#
# Step 1 - mode A, 6 seeds (1001 1003 1005 1007 1009 1011), 3 at a time, per v5 job mode:
#            tr_A_v5_eb   entity-based jobs (8 map slots)      dycon5/config/v5_eb.yaml
#            tr_A_v5_fl   fully latent jobs (5, pointer decoder) dycon5/config/v5_fl.yaml
#          S5 final evaluation; the 1 seed farthest from the median removed (excluded_seeds.yaml).
# Step 2 - results_v5/v5_compare_S5.txt: tier lists vs +v4A_std, trimmed, all seeds, and on the same 6 seeds.
# Resumable; CHAIN_DRY=1 prints the commands. Log: results_v5/chain_v5.log
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon5/scripts/chain_v5.sh
# Stop:          pkill -f "[c]hain_v5.sh"  then  pkill -INT -f "[d]ycon5.run_seeds"; pkill -f "[d]ycon5.(final_)?eval"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R5=results_v5
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-5}
SEEDS6="1001 1003 1005 1007 1009 1011"
ARMS="tr_A_v5_eb:v5_eb tr_A_v5_fl:v5_fl"
mkdir -p $R5
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $R5/chain_v5.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_(obs|evals|seeds12|v4abl).sh" > /dev/null; do sleep 300; done
  if pgrep -f "[d]ycon[45]?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
has_eval() {   # TAG SET SEED...: every listed seed has a best_val final evaluation on SET
  local tag=$1 set_=$2 s; shift 2
  for s in "$@"; do compgen -G "$R5/$tag/dycon/seed$s/evals/${set_}_best_*/eval.json" > /dev/null || return 1; done
}
# evals TAG SEED...: S5 final evaluation of the listed seeds that have none, EVAL_PAR at a time
evals() {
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
# train TAG "SEEDS" FLAGS...: the seeds of a run (skipped when all have best_val; refused for a partial folder)
train() {
  local tag=$1 seeds=$2 s ok=1; shift 2
  for s in $seeds; do [[ -d $R5/$tag/dycon/seed$s/best_val ]] || ok=0; done
  if (( ok )); then echo "skip training $tag: done"; return 0; fi
  if [[ -d $R5/$tag ]]; then echo "INCOMPLETE $R5/$tag exists without every best_val: left alone, run skipped"; return 1; fi
  [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
  # shellcheck disable=SC2086
  run python3 -B -u -m dycon5.run_seeds --tag $tag --seeds $seeds --max_parallel $MAXPAR "$@" \
    || { echo "TRAINING FAILED: $tag"; return 1; }
}
# outliers TAG K: record the K seeds farthest from the median (once)
outliers() {
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.outliers --tags $1 --k $2 --write"; return 0; fi
  grep -q "^'$1':" dycon4/config/excluded_seeds.yaml && { echo "skip outliers $1: recorded"; return 0; }
  python3 -B -m dycon4.outliers --tags $1 --k $2 --write | tee -a $R5/v5_outliers.txt
}

echo "=== 1. v5 test runs, seeds $SEEDS6 $(date)"
for arm in $ARMS; do
  tag=${arm%%:*}; cfg=${arm#*:}
  echo "=== $tag (--config dycon5/config/$cfg.yaml) $(date)"
  if train $tag "$SEEDS6" --config dycon5/config/$cfg.yaml; then
    # shellcheck disable=SC2086
    evals $tag $SEEDS6
    outliers $tag 1
  fi
done

echo "=== 2. tables $(date)"
TAGS="+v4A_std tr_A_v5_eb tr_A_v5_fl"
if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare ($TAGS) > $R5/v5_compare_S5.txt"
else
  # shellcheck disable=SC2086
  { echo "### Outliers removed (+v4A_std: 2 of 12; v5 test runs: 1 of 6) - tier list, Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std
    echo; echo "### All seeds (no removal)"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std --all-seeds
    echo; echo "### Same 6 seeds ($SEEDS6), all seeds kept"
    python3 -B -m dycon4.compare --tags $TAGS --ref +v4A_std --all-seeds --seeds $SEEDS6
  } > $R5/v5_compare_S5.txt 2>&1
fi
echo "=== all done $(date)"
