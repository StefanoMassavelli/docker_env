#!/usr/bin/env bash
# ARCHIVED 2026-12-18 (user) with v5: the v4.2-latent chain (tr_A_v42_latent). Frozen, not runnable: its config is
# archive/v5/v42_latent.yaml and dycon42 refuses v42.jobs: latent.
# DyCon v4.2, 12 seeds, after everything else (user, 2026-12-12). Log: $RR/chain_v42_latent.log (RR = the data folder of tr_A_v42_latent)
#
# 1. waits until the 2026-12-11 campaign is over (no chain_auxq / chain_mag1 / chain_umbra1 / chain_arm / chain_v5gen /
#    chain_final running; that campaign is over since 2026-12-12), then for the shared training lock;
# 2. trains tr_A_v42_latent, seeds 1001-1023 (odd, 12), 3 at a time (dycon42.run_seeds);
# 3. GATE (user decision): when the first 3 seeds (1001 1003 1005) have finished, problem 3 must be resolved: mean
#    same-target pairs of free agents <= 0.25 (v4 level; v5 FL 0.62) by dycon42.homogeneity on their best_val policies.
#    Otherwise the training is KILLED (run_seeds and its trainings stopped); the 3 trained seeds are still evaluated;
# 4. S5 final evaluation of every trained seed; outliers (12 seeds: the 2 farthest from the median);
# 5. $RR/v42_latent_compare_S5.txt (tier lists vs v4, v5, Mag1, Umbra1, A-QMIX, COPA) and $RR/v42_latent_homogeneity.txt;
# 6. fills section 8 of docs/DYCON42_FEASIBILITY.md and touches $RR/.v42_latent_ready (host: scripts/host_v42_latent_commit.sh
#    commits and pushes).
# Events for the watcher: "=== TRAINING START", "SEED END", "GATE PASSED", "GATE FAILED", "TRAINING KILLED",
# "ALL SEEDS TRAINED", "TRAINING FAILED", "EVALUATIONS DONE", "FINAL EVAL FAILED", "=== all done v42".
# Start (host):  docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon42/scripts/chain_v42_latent.sh
# Dry run:       CHAIN_DRY=1 bash dycon42/scripts/chain_v42_latent.sh
# Stop:          pkill -f "[c]hain_v42_latent.sh"; pkill -INT -f "[d]ycon42.run_seeds"
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
DRY=${CHAIN_DRY:-0}
TAG=tr_A_v42_latent
CFG=dycon42/config/v42_latent.yaml
RR=$(python3 -B -m dycon.paths tr_A_v42_latent "results/$(date +%F)_v42_latent/data")   # data folder of the run (layout 2026-12-17)
SEEDS="1001 1003 1005 1007 1009 1011 1013 1015 1017 1019 1021 1023"
FIRST3="1001 1003 1005"
GATE=${V42_GATE:-0.25}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
EVAL_PAR=${EVAL_PAR:-3}
LOCK=results/.train.lock
export DYCON_RESULTS_ROOT=$RR
REFS="+v4A_std +v5A_fl tr_A_v5_eb tr_A_mag1 tr_A_umbra1 +AQMIX_memComm +AQMIX_std +COPA_std"
mkdir -p "$RR"
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> "$RR/chain_v42_latent.log" 2>&1
fi
echo "=== start v42 ($TAG, --config $CFG) $(date)"

# --- 1. after everything else
if [[ $DRY != 1 ]]; then
  until ! pgrep -f "[c]hain_(auxq|mag1|umbra1|arm|v5gen|final).sh" > /dev/null; do
    sleep 300
  done
  echo "campaign over: starting $(date)"
fi

trained() { [[ -d $RR/$TAG/dycon/seed$1/best_val && -f $RR/$TAG/dycon/seed$1/completed.json ]]; }
has_eval() { compgen -G "$RR/$TAG/dycon/seed$1/evals/S5_best_*/eval.json" > /dev/null; }
gate_state() { [[ -f $RR/gate_3seeds.txt ]] && grep -o "GATE [A-Z]*" "$RR/gate_3seeds.txt" | head -1; }

run_gate() {   # writes $RR/gate_3seeds.txt; returns 0 = passed
  OMP_NUM_THREADS=2 python3 -B -m dycon42.homogeneity --root $RR --tag $TAG --seeds $FIRST3 --gate "$GATE" \
    --label v42_3seeds --compare --out "$RR/gate_3seeds.txt" > /dev/null 2>&1
}

# --- 2-3. training under the shared lock, with the gate after the first 3 seeds
all12=1; for s in $SEEDS; do trained $s || all12=0; done
if (( all12 )); then echo "skip training $TAG: done"
elif [[ $(gate_state) == "GATE FAILED" ]]; then echo "skip training $TAG: the gate failed before"
elif [[ -d $RR/$TAG ]]; then echo "INCOMPLETE $RR/$TAG exists without every best_val: left alone (TRAINING FAILED)"; exit 1
elif [[ $DRY == 1 ]]; then
  echo "DRY: flock $LOCK python3 -B -u -m dycon42.run_seeds --tag $TAG --seeds $SEEDS --max_parallel $MAXPAR --config $CFG"
  echo "DRY: gate when $FIRST3 finish: python3 -B -m dycon42.homogeneity --root $RR --tag $TAG --seeds $FIRST3 --gate $GATE"
else
  exec 9> "$LOCK"
  echo "waiting for the training lock $(date)"
  flock 9
  echo "=== TRAINING START $TAG $(date)"
  free -g | sed 's/^/[memory] /'
  # shellcheck disable=SC2086
  python3 -B -u -m dycon42.run_seeds --tag $TAG --seeds $SEEDS --max_parallel $MAXPAR --config $CFG > "$RR/run_seeds.log" 2>&1 &
  rs=$!
  ended="" gated=0 killed=0
  while kill -0 $rs 2> /dev/null; do
    sleep 60
    for s in $SEEDS; do
      [[ " $ended " == *" $s "* ]] && continue
      [[ -f $RR/$TAG/dycon/seed$s/completed.json ]] && { echo "SEED END $TAG seed$s $(date)"; ended="$ended $s"; }
    done
    if (( ! gated )); then
      done3=1; for s in $FIRST3; do trained $s || done3=0; done
      if (( done3 )); then
        gated=1
        echo "gate: measuring the first 3 seeds $(date)"
        if run_gate; then
          echo "GATE PASSED $(grep GATE "$RR/gate_3seeds.txt") $(date)"
        else
          echo "GATE FAILED $(grep GATE "$RR/gate_3seeds.txt" || echo '(no measure: see gate_3seeds.txt)') $(date)"
          pkill -INT -f "[d]ycon42.run_seeds --tag $TAG"; sleep 30
          pkill -INT -f "[d]ycon42.train .*--tag $TAG"; sleep 30
          pkill -KILL -f "[d]ycon42.train .*--tag $TAG"; pkill -KILL -f "[d]ycon42.run_seeds --tag $TAG"
          killed=1
          echo "TRAINING KILLED $TAG (problem 3 not resolved after 3 seeds) $(date)"
          break
        fi
      fi
    fi
  done
  wait $rs 2> /dev/null; code=$?
  flock -u 9; exec 9>&-
  if (( ! killed )); then
    for s in $SEEDS; do [[ " $ended " == *" $s "* ]] || { trained $s && echo "SEED END $TAG seed$s $(date)"; }; done
    all12=1; for s in $SEEDS; do trained $s || all12=0; done
    (( all12 )) || { echo "TRAINING FAILED: $TAG (exit $code) $(date)"; exit 1; }
    echo "ALL SEEDS TRAINED $TAG $(date)"
  fi
fi

# --- 4. evaluations (every trained seed) + outliers
EVAL_SEEDS=""; for s in $SEEDS; do trained $s && EVAL_SEEDS="$EVAL_SEEDS $s"; done
[[ $DRY == 1 ]] && EVAL_SEEDS=$SEEDS
for s in $EVAL_SEEDS; do
  has_eval $s && continue
  while (( $(jobs -rp | wc -l) >= EVAL_PAR )); do sleep 5; done
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -u -m dycon42.final_eval --run $TAG/dycon/seed$s --set S5 --no_gif"; continue; fi
  OMP_NUM_THREADS=2 python3 -B -u -m dycon42.final_eval --run $TAG/dycon/seed$s --set S5 --no_gif > /dev/null 2>&1 &
done
wait
if [[ $DRY != 1 ]]; then
  fail=0; for s in $EVAL_SEEDS; do has_eval $s || { echo "FINAL EVAL FAILED: $TAG seed$s"; fail=1; }; done
  (( fail )) || echo "EVALUATIONS DONE $TAG ($(echo $EVAL_SEEDS | wc -w) seeds) $(date)"
fi
n_eval=$(echo $EVAL_SEEDS | wc -w)
if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.outliers --tags $TAG --k 2 --write"
elif (( n_eval < 12 )); then echo "skip outliers: $n_eval seeds"
elif grep -q "^'$TAG':" dycon4/config/excluded_seeds.yaml; then echo "skip outliers $TAG: recorded"
else python3 -B -m dycon4.outliers --tags $TAG --k 2 --write | tee -a "$RR/v42_outliers.txt"
fi

# --- 5. tables
OUT=$RR/v42_latent_compare_S5.txt
if [[ $DRY == 1 ]]; then echo "DRY: dycon4.compare ($TAG $REFS) > $OUT; dycon42.homogeneity --compare > $RR/v42_latent_homogeneity.txt"
else
  # shellcheck disable=SC2086
  { echo "### $TAG - outliers removed (12 seeds: 2) - tier list, Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAG $REFS --ref +v4A_std
    echo; echo "### All seeds (no removal), Welch vs +v4A_std"
    python3 -B -m dycon4.compare --tags $TAG $REFS --ref +v4A_std --all-seeds
    echo; echo "### All seeds, Welch vs +v5A_fl"
    python3 -B -m dycon4.compare --tags $TAG $REFS --ref +v5A_fl --all-seeds
  } > "$OUT" 2>&1
  OMP_NUM_THREADS=2 python3 -B -m dycon42.homogeneity --root $RR --tag $TAG --label v42 --compare \
    --out "$RR/v42_latent_homogeneity.txt" > /dev/null 2>&1 || echo "homogeneity table FAILED"
fi

# --- 6. study section 8 + commit flag
if [[ $DRY == 1 ]]; then echo "DRY: fill docs/DYCON42_FEASIBILITY.md section 8; touch $RR/.v42_latent_ready"
else
  python3 - "$RR" <<'PY'
import sys
from pathlib import Path
doc = Path('docs/DYCON42_FEASIBILITY.md')
s = doc.read_text()
head = '## 8. Results'
i = s.index(head)
parts = [head, '', '*Filled in automatically by `dycon42/scripts/chain_v42_latent.sh` (S5, best_val; Welch on seed means).*', '']
for name, f in (('Gate after the first 3 seeds (problem 3)', 'gate_3seeds.txt'),
                ('Reward (S5)', 'v42_latent_compare_S5.txt'),
                ('Homogeneity, every trained seed', 'v42_latent_homogeneity.txt')):
    f = Path(sys.argv[1]) / f
    t = Path(f).read_text().strip() if Path(f).exists() else '(not produced)'
    parts += ['### %s' % name, '', '```', t, '```', '']
doc.write_text(s[:i] + '\n'.join(parts))
print('study section 8 filled')
PY
  touch "$RR/.v42_latent_ready"
fi
echo "=== all done v42 $(date)"
