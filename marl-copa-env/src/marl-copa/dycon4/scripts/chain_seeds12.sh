#!/usr/bin/env bash
# 12-seed campaign of the confirmed runs (user, 2026-12-02). Unattended; waits until dycon4/scripts/chain_obs.sh and
# dycon4/scripts/chain_evals.sh have finished before using the GPU.
#
# New names: "+" marks a confirmed run (user). Each run = the seeds of the original run COPIED (training is
# deterministic per seed: retraining them gives the same numbers) + new seeds trained with the original flags:
#   +v4A_std        = tr_A_v4         (DyCon4 learner, v4.yaml)            copied 1001-1009 (5)  new 1011-1023 (7)
#   +v4A_noCons     = tr_A_v4_eps0    (DyCon4 learner, v4_eps0.yaml)       copied 5              new 7
#   +v4A_obs02      = tr_A_v4_obs02   (DyCon4 learner, --obs-radius 0.2)    copied 1001 1005 1007 new 1003 1009 + 7
#   +AQMIX_memComm  = tr_AQ_comm      (DyCon4 learner, aq_comm.yaml)       copied 5              new 7
#   +COPA_std       = tr_COPA2        (stock COPA QLearner, results/)       copied 5              new 7
#   +AQMIX_std      = tr_AQMIX1       (stock A-QMIX QLearner, results/)     copied 1001-1019 (10) new 1021 1023
# Step 0 - same-code check: seed 1001 of v4 and of COPA retrained up to 100k steps (full 7.5M schedule, then
#          stopped) and compared with the original metrics.csv. Passes when identical, or (DyCon4 learner, not bitwise
#          deterministic on the GPU; user 2026-12-04) when every value of the first 3 logged update steps matches
#          within 1e-4 relative. Otherwise the chain STOPS (old and new seeds are never mixed).
# Step 1 - per run: train the new seeds (3 at a time), final eval S5 of the new seeds, copy the old seed folders in
#          (the "run" field of the COPIED eval.json files is renamed; originals untouched). Stock runs live in
#          results/ and are then copied whole to results_v4/.
# Step 2 - outliers: the 2 seeds farthest from the median S5 reward of each run -> dycon4/config/excluded_seeds.yaml
#          (python3 -m dycon4.outliers --write; data kept) -> results_v4/seeds12_outliers.txt.
# Step 3 - results_v4/seeds12_compare_S5.txt (tier list of the 6 runs + the key pairs, Welch, 10 seeds each) and the
#          saved comparison r_evals/seeds12/12seeds_S5 (dycon4.eval_groups).
# Resumable; CHAIN_DRY=1 prints the commands. Log: results_v4/chain_seeds12.log
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_seeds12.sh
# Stop:          pkill -f "[c]hain_seeds12.sh"  then  pkill -INT -f "[d]ycon4?.run_seeds"; pkill -f "[d]ycon4?.(final_)?eval"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R4=results_v4
RS=results
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-5}
NEW7="1011 1013 1015 1017 1019 1021 1023"
RUNS="+v4A_std +v4A_noCons +v4A_obs02 +AQMIX_memComm +COPA_std +AQMIX_std"
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $R4/chain_seeds12.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]]; then
  while pgrep -f "[c]hain_(obs|evals).sh" > /dev/null; do sleep 300; done
  echo "=== chain_obs / chain_evals finished; starting $(date)"
  if pgrep -f "[d]ycon4?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi
fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
# has_eval ROOT TAG METHOD SET SEED...: every listed seed has a best_val final evaluation on SET
has_eval() {
  local root=$1 tag=$2 method=$3 set_=$4 s; shift 4
  for s in "$@"; do compgen -G "$root/$tag/$method/seed$s/evals/${set_}_best_*/eval.json" > /dev/null || return 1; done
}

# --- step 0: reproducibility --------------------------------------------------------------------------------------
# repro NAME ORIGINAL_SEED_DIR CMD...: retrain up to 100k steps in /tmp, compare metrics.csv rows <= 100k
repro() {
  local name=$1 orig=$2; shift 2
  local out=/tmp/repro12_$name marker=$R4/.repro12_ok_$name pid t0 last
  if [[ -f $marker ]]; then echo "skip repro $name: identical earlier ($(cat $marker))"; return 0; fi
  if [[ $DRY == 1 ]]; then echo "DRY: $* --output $out   (stopped after 100k steps; compared with $orig/metrics.csv)"; return 0; fi
  rm -rf $out $out.log
  "$@" --output $out > $out.log 2>&1 &
  pid=$!
  t0=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    last=$(tail -1 $out/metrics.csv 2>/dev/null | cut -d, -f1)
    [[ ${last:-0} =~ ^[0-9]+$ ]] && (( last > 101000 )) && break
    (( $(date +%s) - t0 > 3600 )) && { echo "repro $name: no 100k steps after 1 h"; break; }
  done
  pkill -INT -P $pid 2>/dev/null; kill -INT $pid 2>/dev/null; sleep 15
  pkill -9 -P $pid 2>/dev/null; kill -9 $pid 2>/dev/null; pkill -9 -f -- "--output $out" 2>/dev/null; wait $pid 2>/dev/null
  if python3 - "$orig/metrics.csv" "$out/metrics.csv" <<'PY'
import csv, sys
def rows(path):
    with open(path) as f:
        return [(int(float(r['env_steps'])), r['tag'], r['value']) for r in csv.DictReader(f)
                if int(float(r['env_steps'])) <= 100000]
a, b = rows(sys.argv[1]), rows(sys.argv[2])
# "Same code" (user decision 2026-12-04): bit-for-bit for the stock code; the DyCon4 learner is not bitwise
# deterministic on the GPU (float noise from the first update), so it passes when every value of the first 3 logged
# update steps matches within 1e-4 relative (same rows, same tags); after that the runs diverge as RL runs do.
if len(a) <= 100 or len(b) < len(a):
    print('%d original rows, %d new rows <= 100k: TOO FEW' % (len(a), len(b))); sys.exit(1)
if a == b[:len(a)]:
    print('%d original rows, %d new rows <= 100k: IDENTICAL' % (len(a), len(b))); sys.exit(0)
first = sorted({s for s, _, _ in a})[:3]
ra = [r for r in a if r[0] in first]
rb = [r for r in b if r[0] in first]
worst = 0.0
ok = len(ra) == len(rb) and len(ra) > 0
for x, y in zip(ra, rb):
    if x[:2] != y[:2]:
        ok = False
        break
    u, v = float(x[2]), float(y[2])
    worst = max(worst, abs(u - v) / max(abs(u), 1e-6))
ok = ok and worst < 1e-4
print('%d original rows, %d new rows <= 100k: %s (first 3 update steps %s: %d values, worst relative difference %.1e)'
      % (len(a), len(b), 'SAME CODE, float noise' if ok else 'DIFFERENT', first, len(ra), worst))
sys.exit(0 if ok else 1)
PY
  then date > $marker; rm -rf $out $out.log; echo "repro $name: passed"
  else echo "REPRO MISMATCH $name (see $out.log): the old seeds would not match new ones - chain stopped"; return 1
  fi
}

# --- step 1: one run ------------------------------------------------------------------------------------------------
# grow NEW OLD METHOD KIND "NEW SEEDS" [train flags...]   KIND: v4 (dycon4, results_v4) | stock (dycon, results)
grow() {
  local new=$1 old=$2 method=$3 kind=$4 seeds=$5; shift 5
  local root=$R4 mod=dycon4 extra=() s ok=1 src d n1 n2 b1 b2 missing=()
  if [[ $kind == stock ]]; then root=$RS; mod=dycon; extra=(--methods $method); fi
  echo "=== $new = $old + seeds $seeds $(date)"
  for s in $seeds; do [[ -d $root/$new/$method/seed$s/best_val ]] || ok=0; done
  if (( ok )); then echo "skip training $new: new seeds done"
  elif [[ -d $root/$new ]]; then echo "INCOMPLETE $root/$new exists without the new best_val: left alone, run skipped"; return 1
  else
    [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
    # shellcheck disable=SC2086
    run python3 -B -u -m $mod.run_seeds --tag $new "${extra[@]}" --seeds $seeds --max_parallel $MAXPAR "$@" \
      || { echo "TRAINING FAILED: $new"; return 1; }
  fi
  # final evaluation (S5) of the new seeds only, EVAL_PAR at a time
  for s in $seeds; do has_eval $root $new $method S5 $s || missing+=($s); done
  for s in "${missing[@]}"; do
    while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
    if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -u -m $mod.final_eval --run $new/$method/seed$s --set S5 --no_gif"; continue; fi
    python3 -B -u -m $mod.final_eval --run $new/$method/seed$s --set S5 --no_gif > /dev/null 2>&1 &
  done
  wait
  [[ $DRY == 1 ]] || for s in $seeds; do has_eval $root $new $method S5 $s || echo "FINAL EVAL FAILED: $new seed$s"; done
  # copy the old seeds (with their evaluations) from the original run
  src=$R4/$old; [[ $kind == stock ]] && src=$RS/$old
  for d in $src/$method/seed*; do
    [[ -d $d/best_val ]] || continue
    s=$(basename $d)
    [[ -d $root/$new/$method/$s ]] && continue
    run cp -a $d $root/$new/$method/$s || { echo "COPY FAILED: $d"; return 1; }
    [[ $DRY == 1 ]] && continue
    python3 - "$root/$new/$method/$s" "$old" "$new" <<'PY'
import json, sys
from pathlib import Path
seed_dir, old, new = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
for f in seed_dir.glob('evals/*/eval.json'):          # the COPIES only: run id under the new tag
    d = json.loads(f.read_text())                     # (merged seeds may carry another launch name: replace any)
    run_id = str(d.get('run', ''))
    if '/' in run_id:
        d['run'] = new + run_id[run_id.index('/'):]
        f.write_text(json.dumps(d))
PY
    n1=$(find $d -type f | wc -l); n2=$(find $root/$new/$method/$s -type f | wc -l)
    [[ $n1 == "$n2" ]] && echo "copied $old/$method/$s -> $new ($n2 files)" || echo "COPY MISMATCH $s: $n1 / $n2 files"
  done
  # stock runs: the whole tag to results_v4/ (where every dycon4 tool looks first)
  if [[ $kind == stock ]]; then
    if [[ -d $R4/$new ]]; then echo "skip copy $new to $R4: exists"; return 0; fi
    run cp -a $RS/$new $R4/$new || { echo "COPY FAILED: $new"; return 1; }
    [[ $DRY == 1 ]] && return 0
    n1=$(find $RS/$new -type f | wc -l); n2=$(find $R4/$new -type f | wc -l)
    b1=$(du -sb $RS/$new | cut -f1); b2=$(du -sb $R4/$new | cut -f1)
    [[ $n1 == "$n2" && $b1 == "$b2" ]] && echo "copied $new to $R4 ($n2 files, $b2 bytes)" \
      || echo "COPY MISMATCH $new: $n1/$n2 files, $b1/$b2 bytes"
  fi
}

echo "=== 0. reproducibility check (seed 1001, first 100k steps) $(date)"
repro v4 $R4/tr_A_v4/dycon/seed1001 python3 -B -u -m dycon4.train --config dycon4/config/v4.yaml --method dycon \
  --seed 1001 --tag +v4A_std || exit 1
repro copa $RS/tr_COPA2/copa/seed1001 python3 -B -u -m dycon.train --method copa --seed 1001 --tag +COPA_std || exit 1

echo "=== 1. new seeds + copied seeds $(date)"
grow +v4A_std       tr_A_v4       dycon v4    "$NEW7"
grow +v4A_noCons    tr_A_v4_eps0  dycon v4    "$NEW7" --config dycon4/config/v4_eps0.yaml
grow +v4A_obs02     tr_A_v4_obs02 dycon v4    "1003 1009 $NEW7" --obs-radius 0.2
grow +AQMIX_memComm tr_AQ_comm    dycon v4    "$NEW7" --config dycon4/config/aq_comm.yaml
grow +COPA_std      tr_COPA2      copa  stock "$NEW7"
grow +AQMIX_std     tr_AQMIX1     aqmix stock "1021 1023"

echo "=== 2. outliers: the 2 seeds farthest from the median of each run $(date)"
ready=()
for t in $RUNS; do
  n=$(compgen -G "$R4/$t/*/seed*/evals/S5_best_*/eval.json" | sed 's#/evals/.*##' | sort -u | wc -l)
  if [[ $DRY == 1 || $n == 12 ]]; then ready+=($t); else echo "OUTLIERS SKIPPED $t: $n seeds with an S5 evaluation (12 expected)"; fi
done
if (( ${#ready[@]} )); then
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.outliers --tags ${ready[*]} --k 2 --write > $R4/seeds12_outliers.txt"
  else python3 -B -m dycon4.outliers --tags "${ready[@]}" --k 2 --write | tee $R4/seeds12_outliers.txt; fi
fi

echo "=== 3. tables $(date)"
if [[ $DRY == 1 ]]; then
  echo "DRY: dycon4.compare (6 runs + key pairs, ref +v4A_std) > $R4/seeds12_compare_S5.txt"
  echo "DRY: python3 -B -m dycon4.eval_groups --root r_evals/seeds12 --name 12seeds_S5 --set S5 --order input --ref +v4A_std --tags $RUNS"
else
  { echo "### 12 seeds, 2 outliers removed per run (tier list; Welch vs +v4A_std)"
    # shellcheck disable=SC2086
    python3 -B -m dycon4.compare --tags $RUNS --ref +v4A_std
    for other in +v4A_noCons +AQMIX_memComm +COPA_std +v4A_obs02 +AQMIX_std; do
      echo; echo "### +v4A_std vs $other"
      python3 -B -m dycon4.compare --tags +v4A_std $other --ref +v4A_std
    done
  } > $R4/seeds12_compare_S5.txt 2>&1
  if [[ -d r_evals/seeds12/12seeds_S5 ]]; then echo "skip comparison 12seeds_S5: exists"
  else
    # shellcheck disable=SC2086
    python3 -B -m dycon4.eval_groups --root r_evals/seeds12 --name 12seeds_S5 --set S5 --order input --ref +v4A_std \
      --tags $RUNS || echo "COMPARISON FAILED: 12seeds_S5"
  fi
fi
echo "=== all done $(date)"
