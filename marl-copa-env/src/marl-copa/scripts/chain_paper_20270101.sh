#!/usr/bin/env bash
# Trainings of the paper ladder (plan of 2027-01-01, step 9), unattended, in the container:
#   docker exec -d copa_lab_rtx50 bash /root/marl-copa/scripts/chain_paper_20270101.sh
#
#   1. 6 seeds each (1001-1011): v4.5 tokens, v4.5 local; the encoder with the higher S5 mean is used from here on.
#   2. 12 seeds each: ladder steps 2, 3, 4.
#   3. 3 seeds each: v4.5 with the encoder `goal` and its twin (pilot). The chain then STOPS ("WAITING") for the line
#      "pilot goal" or "pilot keep" in decisions.txt; `goal` replaces the encoder of 1 in everything below.
#   4. 6 seeds each: the v4.5 twin, v4.6, the v4.6 twin.
#   5. to 12 seeds (+ 1013-1023): the better of v4.5 / v4.6 (higher S5 mean, 6 seeds), its twin, and the v4.5 twin (ladder step 6).
#   6. 12 seeds: ladder step 7 (hand-written values).
# Every arm through scripts/chain_arm.sh: shared lock, 3 trainings in parallel, S5 on best_val. Outliers: 1 of 6, 2 of 12.
# Only the normal S5 decides, never the harder maps. Decisions: DATA/decisions.txt (kept when the chain is resumed).
# Resumable (finished arms are skipped); CHAIN_DRY=1 prints the commands. Needs the host RAM guard (55 GiB).
# Events: "=== ARM START", "DECISION", "FAILED", "WAITING", "=== all done chain_paper_20270101".
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export PYTHONPATH=$PWD
DRY=${CHAIN_DRY:-0}
RR=results/2027-01-01_paper-ladder/data
DEC=$RR/decisions.txt
GUARD_LOG=results/2026-12-14_ram/data/guard.log
SIX="1001 1003 1005 1007 1009 1011"
NEW="1013 1015 1017 1019 1021 1023"
THREE="1001 1003 1005"
REST="1007 1009 1011"
REFS="+COPA_std +AQMIX_std +AQMIX_memComm +v42A"
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  mkdir -p $RR
  exec >> $RR/chain_paper.log 2>&1
  exec 8> $RR/.chain.lock; flock -n 8 || { echo "already running"; exit 1; }
  last=$(grep -a "guard start\|guard stop\|TRIGGERED" $GUARD_LOG | tail -1)
  [[ $last == "guard start"* ]] || { echo "FAILED: host RAM guard not running"; exit 1; }
fi
echo "=== start chain_paper_20270101 $(date)"

arm() {   # PKG TAG CONFIG SEEDS K_OUT COMPARE
  echo "=== ARM START $2 $(date)"
  if CHAIN_SEEDS=$4 CHAIN_K_OUT=$5 CHAIN_MAX_PARALLEL=3 bash scripts/chain_arm.sh "$1" "$2" "$3" $RR "${2#+}" "$6" ""; then
    [[ $DRY == 1 ]] || tail -n 3 "$RR/chain_${2#+}.log" | sed "s/^/[$2] /"
  else echo "FAILED: arm $2 $(date)"; exit 1; fi
}
mean6() {   # TAG: mean S5 reward over the six seeds, all kept
  python3 -B - "$1" $SIX <<'PY'
import sys
from dycon4.compare import seed_means
d = seed_means(sys.argv[1], include_excluded=True)['dycon']
print('%.3f' % (sum(d[int(s)]['reward'] for s in sys.argv[2:]) / len(sys.argv[2:])))
PY
}
choose() {   # NAME TAG_A VALUE_A TAG_B VALUE_B: prints the value of the run with the higher mean; recorded once
  local a b v
  if [[ -f $DEC ]] && grep -q "^$1 " $DEC; then grep "^$1 " $DEC | awk '{print $2}'; return; fi
  if [[ $DRY == 1 ]]; then echo "$3"; return; fi
  a=$(mean6 "$2") b=$(mean6 "$4")
  [[ -n $a && -n $b ]] || { echo "FAILED: no mean for $2 / $4" >&2; return 1; }
  v=$(awk -v a="$a" -v b="$b" -v x="$3" -v y="$5" 'BEGIN{print (a >= b) ? x : y}')
  echo "$1 $v ($2 $a, $4 $b) $(date)" >> $DEC
  echo "$v"
}
twelve() {   # PKG TAG12 CONFIG TAG6: trains the six new seeds as TAG12, then the six old ones join as copies
  extend "$1" "$2" "$3" "$4" "$NEW" "$SIX" 2
}
extend() {   # PKG TAG CONFIG FROM NEW_SEEDS OLD_SEEDS K_OUT: trains NEW_SEEDS as TAG, then OLD_SEEDS of FROM join as copies
  arm "$1" "$2" "$3" "$5" 0 "$REFS"
  for s in $6; do
    [[ -d $RR/$2/dycon/seed$s ]] && continue
    if [[ $DRY == 1 ]]; then echo "DRY: copy $4 seed$s -> $2"; continue; fi
    cp -a "$RR/$4/dycon/seed$s" "$RR/$2/dycon/.seed$s.tmp" || { echo "FAILED: copy $4 seed$s"; exit 1; }
    python3 - "$RR/$2/dycon/.seed$s.tmp" "$2" <<'PY'
import json, sys
from pathlib import Path
for f in Path(sys.argv[1]).glob('evals/*/eval.json'):          # the copies only: run id under the new tag
    d = json.loads(f.read_text())
    run = str(d.get('run', ''))
    if '/' in run:
        d['run'] = sys.argv[2] + run[run.index('/'):]
        f.write_text(json.dumps(d))
PY
    mv "$RR/$2/dycon/.seed$s.tmp" "$RR/$2/dycon/seed$s"
    echo "copied $4 seed$s -> $2"
  done
  if [[ $DRY == 1 ]]; then echo "DRY: dycon4.outliers --tags $2 --k $7 --write"
  elif ! grep -q "^'$2':" dycon4/config/excluded_seeds.yaml; then
    python3 -B -m dycon4.outliers --tags "$2" --k "$7" --write | tee -a "$RR/${2#+}_outliers.txt"; fi
}

# --- 1. six seeds
arm dycon45 tr_A_v45       dycon45/config/v45.yaml       "$SIX" 1 "$REFS"
arm dycon45 tr_A_v45_local dycon45/config/v45_local.yaml "$SIX" 1 "tr_A_v45 $REFS"
ENC=$(choose encoder tr_A_v45 tokens tr_A_v45_local local) || exit 1
E=; [[ $ENC == local ]] && E=_local
echo "DECISION encoder $ENC $(date)"

# --- 2. ladder steps 2, 3, 4, twelve seeds each (moved forward on 2027-01-02, the user leaves the order to us)
arm dycon4 +AQMIX_radio dycon4/config/ladder2_radio.yaml "$SIX $NEW" 2 "$REFS"
arm dycon4 +AQMIX_gru   dycon4/config/ladder3_gru.yaml   "$SIX $NEW" 2 "$REFS"
arm dycon4 +AQMIX_map   dycon4/config/ladder4_map.yaml   "$SIX $NEW" 2 "$REFS"

# --- 3. pilot of the encoder `goal` (docs/PLAN_NEEDED_PROPOSAL.md, approved by the user on 2027-01-02): three seeds, with its twin
arm dycon45 tr_A_v45_goal3      dycon45/config/v45_goal.yaml      "$THREE" 0 "tr_A_v45 $REFS"
arm dycon45 tr_A_v45_goal3_twin dycon45/config/v45_goal_twin.yaml "$THREE" 0 "tr_A_v45_goal3 $REFS"
PILOT=$([[ -f $DEC ]] && awk '$1 == "pilot" {print $2}' $DEC)          # "pilot goal" or "pilot keep", written by hand after the plan test
[[ $DRY == 1 ]] && PILOT=${CHAIN_PILOT:-goal}
[[ $PILOT == goal || $PILOT == keep ]] || { echo "WAITING: pilot trained; write 'pilot goal' or 'pilot keep' into $DEC and start again $(date)"; exit 0; }
echo "DECISION pilot $PILOT $(date)"

# --- 4. six seeds: the twins and v4.6
if [[ $PILOT == goal ]]; then
  E=_goal V45=tr_A_v45_goal
  extend dycon45 tr_A_v45_goal      dycon45/config/v45_goal.yaml      tr_A_v45_goal3      "$REST" "$THREE" 1
  extend dycon45 tr_A_v45_goal_twin dycon45/config/v45_goal_twin.yaml tr_A_v45_goal3_twin "$REST" "$THREE" 1
  TWIN=tr_A_v45_goal_twin
else
  V45=tr_A_v45$E TWIN=tr_A_v45_twin
  arm dycon45 $TWIN dycon45/config/v45${E}_twin.yaml "$SIX" 1 "$V45 $REFS"
fi
arm dycon46 tr_A_v46      dycon46/config/v46$E.yaml        "$SIX" 1 "$V45 $REFS"
arm dycon46 tr_A_v46_twin dycon46/config/v46${E}_twin.yaml "$SIX" 1 "tr_A_v46 $V45 $REFS"
BEST=$(choose version $V45 v45 tr_A_v46 v46) || exit 1
echo "DECISION version $BEST $(date)"

# --- 5. twelve seeds: the winner, its twin, ladder step 6
if [[ $BEST == v45 ]]; then twelve dycon45 +v45A dycon45/config/v45$E.yaml $V45
else
  twelve dycon46 +v46A      dycon46/config/v46$E.yaml        tr_A_v46
  twelve dycon46 +v46A_twin dycon46/config/v46${E}_twin.yaml tr_A_v46_twin
fi
twelve dycon45 +v45A_twin dycon45/config/v45${E}_twin.yaml $TWIN

# --- 6. ladder step 7, twelve seeds
arm dycon45 +v45A_hand  dycon45/config/v45${E}_hand.yaml "$SIX $NEW" 2 "$REFS"
echo "=== all done chain_paper_20270101 $(date)"
