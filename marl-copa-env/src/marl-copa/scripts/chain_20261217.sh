#!/usr/bin/env bash
# Campaign 2026-12-17 (plan approved by the user 2026-12-16): STRICTLY SHORTEST FIRST, unattended, in the container.
#
#   1. Mag3 stage 1: tr_A_mag3, seeds 1001 1003 1005, 2 in parallel -> S5 -> r_evals/mag3_field_20261217/compare.py:
#      field corr >= 0.8 AND S5 >= 134.1 -> "MAG3 PASS", else "MAG3 STOP" (stage 2 skipped).
#   2. Mag3 stage 2 (PASS only): +mag3A = tr_A_mag3 + 9 new seeds (1007-1023), 2 in parallel; 2 outliers of 12;
#      paired vs +v4A_std on the 12 seeds -> results_mag3/mag3_12_vs_v4_paired.txt.
#   3. v4.2 consensus batch, 6 seeds each, 3 in parallel: noCons, lmerge, noMap (user 2026-12-18), K5; paired vs tr_A_v42.
#   4. v4.2 coefficient arms (lambda_job / lambda_pred / lambda_int x {0, 0.2, 0.3}), 6 seeds each; paired vs tr_A_v42.
#   5. results_v42/campaign_20261217_summary.txt (tier list of every new arm) and results_v42/.campaign_20261217_done
#      (the host waiter scripts/host_commit_20261217.sh then commits and pushes).
# Every training waits for the shared lock (results_v4/.train.lock) inside scripts/chain_arm.sh, so nothing else trains
# at the same time; the host RAM guard (scripts/host_ram_guard.sh, 55 GiB) must be running (checked from its log).
# Resumable (each arm skips what is done); CHAIN_DRY=1 prints the commands. Log: results_v42/chain_20261217.log
# Events for the watcher: "=== ARM START", "=== TRAINING START", "SEED END", "ALL SEEDS TRAINED", "EVALUATIONS DONE",
# "FAILED", "MAG3 PASS", "MAG3 STOP", "PAIRED", "=== all done chain_20261217".
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export PYTHONPATH=$PWD
DRY=${CHAIN_DRY:-0}
LOG=results_v42/chain_20261217.log
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  exec >> $LOG 2>&1
fi
echo "=== start chain_20261217 $(date)"
run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
guard_ok() {   # the host guard logs "guard start" and, when stopped, "guard stop" / "TRIGGERED" after it
  local last; last=$(grep -a "guard start\|guard stop\|TRIGGERED" r_evals/ram_20261214/guard.log | tail -1)
  [[ $last == "guard start"* ]]
}
if [[ $DRY != 1 ]] && ! guard_ok; then echo "FAILED: host RAM guard not running (r_evals/ram_20261214/guard.log)"; exit 1; fi

arm() {   # PKG TAG CONFIG ROOT NAME "COMPARE" "EXTRA" [env...]: one arm through chain_arm.sh
  local pkg=$1 tag=$2 cfg=$3 rr=$4 name=$5 cmp=$6 extra=$7
  echo "=== ARM START $tag $(date)"
  run bash scripts/chain_arm.sh "$pkg" "$tag" "$cfg" "$rr" "$name" "$cmp" "$extra"
  local code=$?
  if [[ $DRY != 1 ]]; then tail -n 4 "$rr/chain_$name.log" | sed "s/^/[$name] /"; fi
  (( code == 0 )) || echo "FAILED: arm $tag (exit $code) $(date)"
  return $code
}
paired() {   # TAG REF OUT [SEEDS...]
  local tag=$1 ref=$2 out=$3; shift 3
  local seeds=()
  (( $# )) && seeds=(--seeds "$@")
  if [[ $DRY == 1 ]]; then echo "DRY: dycon42.paired --tag $tag --ref $ref ${seeds[*]} > $out"; return; fi
  python3 -B -m dycon42.paired --tag "$tag" --ref "$ref" "${seeds[@]}" --out "$out" > /dev/null 2>&1
  echo "PAIRED $tag vs $ref: $(grep -h 'paired difference\|^DECISION' "$out" | tr '\n' ' ') $(date)"
}

# --- 1. Mag3 stage 1
CHAIN_SEEDS="1001 1003 1005" CHAIN_MAX_PARALLEL=2 CHAIN_K_OUT=0 \
  arm dycon_mag3 tr_A_mag3 dycon_mag3/config/mag3.yaml results_mag3 mag3 "+v4A_std tr_A_v42 +mag1A" ""
DEC=STOP
if [[ $DRY == 1 ]]; then echo "DRY: python3 -B r_evals/mag3_field_20261217/compare.py --tag tr_A_mag3"; DEC=PASS
elif [[ -f r_evals/mag3_field_20261217/decision.json ]]; then   # resumed chain: keep the recorded decision
  grep -q '"decision": "PASS"' r_evals/mag3_field_20261217/decision.json && DEC=PASS
  echo "Mag3 decision recorded: $DEC (r_evals/mag3_field_20261217/decision.json)"
elif compgen -G "results_mag3/tr_A_mag3/dycon/seed100[135]/evals/S5_best_*/eval.json" > /dev/null; then
  line=$(OMP_NUM_THREADS=4 python3 -B r_evals/mag3_field_20261217/compare.py --tag tr_A_mag3 2>&1 | grep '^MAG3 ' | tail -1)
  echo "${line:-FAILED: Mag3 compare produced no decision} $(date)"
  [[ $line == "MAG3 PASS"* ]] && DEC=PASS
else echo "FAILED: Mag3 stage 1 has no S5 evaluations; MAG3 STOP $(date)"
fi

# --- 2. Mag3 stage 2 (12 seeds)
NEW9="1007 1009 1011 1013 1015 1017 1019 1021 1023"
if [[ $DEC == PASS ]]; then
  CHAIN_SEEDS="$NEW9" CHAIN_MAX_PARALLEL=2 CHAIN_K_OUT=0 \
    arm dycon_mag3 +mag3A dycon_mag3/config/mag3.yaml results_mag3 mag3_12 "+v4A_std +v42A" "" && {
    for s in 1001 1003 1005; do                                   # the stage-1 seeds join the 12-seed launch
      [[ -d results_mag3/+mag3A/dycon/seed$s ]] && continue
      run cp -a results_mag3/tr_A_mag3/dycon/seed$s results_mag3/+mag3A/dycon/seed$s || { echo "FAILED: copy seed$s"; continue; }
      [[ $DRY == 1 ]] && continue
      python3 - "results_mag3/+mag3A/dycon/seed$s" "+mag3A" <<'PY'
import json, sys
from pathlib import Path
for f in Path(sys.argv[1]).glob('evals/*/eval.json'):          # the copies only: run id under the new tag
    d = json.loads(f.read_text())
    run_id = str(d.get('run', ''))
    if '/' in run_id:
        d['run'] = sys.argv[2] + run_id[run_id.index('/'):]
        f.write_text(json.dumps(d))
PY
      echo "copied tr_A_mag3 seed$s -> +mag3A"
    done
    if [[ $DRY == 1 ]]; then echo "DRY: dycon4.outliers --tags +mag3A --k 2 --write"
    elif ! grep -q "^'+mag3A':" dycon4/config/excluded_seeds.yaml; then
      python3 -B -m dycon4.outliers --tags +mag3A --k 2 --write | tee -a results_mag3/mag3_12_outliers.txt
    fi
    if [[ $DRY != 1 ]]; then
      { python3 -B -m dycon4.compare --tags +mag3A +v4A_std +v42A +mag1A +COPA_std --ref +v4A_std
        echo; echo "### All seeds"; python3 -B -m dycon4.compare --tags +mag3A +v4A_std +v42A +mag1A +COPA_std --ref +v4A_std --all-seeds
      } > results_mag3/mag3_12_compare_S5.txt 2>&1
    fi
    paired +mag3A +v4A_std results_mag3/mag3_12_vs_v4_paired.txt 1001 1003 1005 $NEW9
  }
else echo "MAG3 STOP: stage 2 skipped $(date)"
fi

# --- 3. v4.2 consensus batch (shortest first: noCons, lmerge, K5; noMap queued after lmerge by the user 2026-12-18)
for a in noCons lmerge noMap K5; do
  arm dycon42 tr_A_v42_$a dycon42/config/v42_$a.yaml results_v42 v42_$a "tr_A_v42 +v4A_std" "tr_A_v42" && \
    paired tr_A_v42_$a tr_A_v42 results_v42/v42_${a}_paired.txt
done

# --- 4. v4.2 coefficient arms
for lam in job pred int; do
  for x in 0 2 3; do
    a=${lam}${x}
    arm dycon42 tr_A_v42_$a dycon42/config/arms/v42_$a.yaml results_v42 v42_$a "tr_A_v42 +v4A_std" "tr_A_v42" && \
      paired tr_A_v42_$a tr_A_v42 results_v42/v42_${a}_paired.txt
  done
done

# --- 5. summary and the end marker for the host commit
TAGS="tr_A_v42 tr_A_v42_noCons tr_A_v42_lmerge tr_A_v42_noMap tr_A_v42_K5"
for lam in job pred int; do for x in 0 2 3; do TAGS="$TAGS tr_A_v42_$lam$x"; done; done
if [[ $DRY == 1 ]]; then echo "DRY: summary ($TAGS tr_A_mag3 +v4A_std) + .campaign_20261217_done"
else
  # shellcheck disable=SC2086
  { echo "### Campaign 2026-12-17: every new arm, all seeds, same 6 seeds (1001-1011), Welch vs tr_A_v42"
    python3 -B -m dycon4.compare --tags $TAGS +v4A_std --ref tr_A_v42 --all-seeds --seeds 1001 1003 1005 1007 1009 1011
    echo; echo "### Paired tests vs tr_A_v42 (same seeds)"
    for f in results_v42/v42_{noCons,lmerge,noMap,K5,job0,job2,job3,pred0,pred2,pred3,int0,int2,int3}_paired.txt; do
      [[ -f $f ]] && echo "$(basename $f .txt): $(grep -h 'paired difference' $f)"
    done
    echo; echo "### Mag3"; cat r_evals/mag3_field_20261217/decision.json 2>/dev/null
    [[ -f results_mag3/mag3_12_vs_v4_paired.txt ]] && grep -h 'paired difference\|^DECISION' results_mag3/mag3_12_vs_v4_paired.txt
  } > results_v42/campaign_20261217_summary.txt 2>&1
  cp results_v42/campaign_20261217_summary.txt docs/campaign_20261217_summary.txt   # results_v42/ is git-ignored
  date > results_v42/.campaign_20261217_done
fi
echo "=== all done chain_20261217 $(date)"
