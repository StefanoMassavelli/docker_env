#!/usr/bin/env bash
# Ablation chain 2026-12-17 (user 2026-12-17: try v4.3, and the v4.2 learning-layer ablations), unattended, in the
# container; started by archive/scripts/after_campaign_20261217.sh once the campaign is committed and the results reorganized.
#
#   1. v4.3 (set consensus rule, dycon43/config/v43.yaml): tr_A_v43 -> ablations/v4.3/_reference/data
#   2-3. v4.4 (user 2026-12-23: right after v4.3; observation-only messages, dycon44/config/v44_<arm>.yaml), arms rule and
#      learned: tr_A_v44_<arm> -> ablations/v4.4/<arm>/data; also paired vs tr_A_v43
#   4-10. v4.2 arms noGRU, noMapMem, noMem, noPred, flatCert, noCtxQ, vdn (dycon42/config/v42_<arm>.yaml):
#      tr_A_v42_<arm> -> ablations/v4.2/<arm>/data
# Every arm through scripts/chain_arm.sh: 6 seeds (1001-1011), 3 in parallel, radius 0.1 (mode A), S5 on best_val,
# 1 outlier of 6 removed; then a paired test vs tr_A_v42 (found with dycon.paths.find_run) on the same seeds.
# Every training waits for the shared lock (results/.train.lock) inside chain_arm.sh; the host RAM guard
# (scripts/host_ram_guard.sh, 55 GiB) must be running (checked from its log).
# Resumable (each arm skips what is done); CHAIN_DRY=1 prints the commands. Log: results/2026-12-23_ablation-chain/data/chain_ablations_20261217.log
# Events for the watcher: "=== ARM START", "=== TRAINING START", "SEED END", "ALL SEEDS TRAINED", "EVALUATIONS DONE",
# "FAILED", "PAIRED", "=== all done chain_ablations_20261217". Summary: results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt.
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1   # the tree holding this script (/root/marl-copa in the container)
export PYTHONPATH=$PWD
DRY=${CHAIN_DRY:-0}
LOG=results/2026-12-23_ablation-chain/data/chain_ablations_20261217.log
GUARD_LOG=results/2026-12-14_ram/data/guard.log
SEEDS="1001 1003 1005 1007 1009 1011"
ARMS44="rule learned"
ARMS="noGRU noMapMem noMem noPred flatCert noCtxQ vdn"
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
  mkdir -p results
  exec >> $LOG 2>&1
fi
echo "=== start chain_ablations_20261217 $(date)"
run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
guard_ok() {   # the host guard logs "guard start" and, when stopped, "guard stop" / "TRIGGERED" after it
  local last; last=$(grep -a "guard start\|guard stop\|TRIGGERED" $GUARD_LOG | tail -1)
  [[ $last == "guard start"* ]]
}
if [[ $DRY != 1 ]] && ! guard_ok; then echo "FAILED: host RAM guard not running ($GUARD_LOG)"; exit 1; fi
REF=$(python3 -B -m dycon.paths tr_A_v42 NONE)
if [[ $REF == NONE ]]; then echo "FAILED: reference tr_A_v42 not found (dycon.paths.find_run)"; [[ $DRY == 1 ]] || exit 1; fi
echo "reference tr_A_v42 in $REF"

arm() {   # PKG TAG CONFIG ROOT NAME "COMPARE" "EXTRA": one arm through chain_arm.sh (as chain_20261217.sh)
  local pkg=$1 tag=$2 cfg=$3 rr=$4 name=$5 cmp=$6 extra=$7
  echo "=== ARM START $tag $(date)"
  run bash scripts/chain_arm.sh "$pkg" "$tag" "$cfg" "$rr" "$name" "$cmp" "$extra"
  local code=$?
  if [[ $DRY != 1 ]]; then tail -n 4 "$rr/chain_$name.log" | sed "s/^/[$name] /"; fi
  (( code == 0 )) || echo "FAILED: arm $tag (exit $code) $(date)"
  return $code
}
paired() {   # TAG REF OUT: paired t-test on SEEDS (all seeds kept)
  local tag=$1 ref=$2 out=$3
  if [[ $DRY == 1 ]]; then echo "DRY: dycon42.paired --tag $tag --ref $ref --seeds $SEEDS > $out"; return; fi
  # shellcheck disable=SC2086
  python3 -B -m dycon42.paired --tag "$tag" --ref "$ref" --seeds $SEEDS --out "$out" > /dev/null 2>&1
  echo "PAIRED $tag vs $ref: $(grep -h 'paired difference\|^DECISION' "$out" | tr '\n' ' ') $(date)"
}

# --- 1. v4.3
export CHAIN_SEEDS=$SEEDS CHAIN_MAX_PARALLEL=3
RR=ablations/v4.3/_reference/data
arm dycon43 tr_A_v43 dycon43/config/v43.yaml $RR v43 "tr_A_v42 +v4A_std" "tr_A_v42" && \
  paired tr_A_v43 tr_A_v42 $RR/v43_paired.txt

# --- 2-3. v4.4, both consensus arms
for a in $ARMS44; do
  RR=ablations/v4.4/$a/data
  arm dycon44 tr_A_v44_$a dycon44/config/v44_$a.yaml $RR v44_$a "tr_A_v42 tr_A_v43 +v4A_std" "tr_A_v42" && {
    paired tr_A_v44_$a tr_A_v42 $RR/v44_${a}_paired.txt
    paired tr_A_v44_$a tr_A_v43 $RR/v44_${a}_vs_v43_paired.txt; }
done

# --- 4-10. v4.2 learning-layer ablations
for a in $ARMS; do
  RR=ablations/v4.2/$a/data
  arm dycon42 tr_A_v42_$a dycon42/config/v42_$a.yaml $RR v42_$a "tr_A_v42 +v4A_std" "tr_A_v42" && \
    paired tr_A_v42_$a tr_A_v42 $RR/v42_${a}_paired.txt
done

# --- summary (tier list of every arm, same 6 seeds) and the end marker
TAGS="tr_A_v42 tr_A_v43"
for a in $ARMS44; do TAGS="$TAGS tr_A_v44_$a"; done
for a in $ARMS; do TAGS="$TAGS tr_A_v42_$a"; done
if [[ $DRY == 1 ]]; then echo "DRY: summary ($TAGS +v4A_std) > results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt + .ablations_20261217_done"
else
  # shellcheck disable=SC2086
  { echo "### Ablations 2026-12-17: every arm, all seeds, same 6 seeds ($SEEDS), Welch vs tr_A_v42"
    python3 -B -m dycon4.compare --tags $TAGS +v4A_std --ref tr_A_v42 --all-seeds --seeds $SEEDS
    echo; echo "### Paired tests vs tr_A_v42 (same seeds)"
    f=ablations/v4.3/_reference/data/v43_paired.txt
    [[ -f $f ]] && echo "v43: $(grep -h 'paired difference' $f)"
    for a in $ARMS44; do
      f=ablations/v4.4/$a/data/v44_${a}_paired.txt
      [[ -f $f ]] && echo "v44_$a: $(grep -h 'paired difference' $f)"
    done
    for a in $ARMS; do
      f=ablations/v4.2/$a/data/v42_${a}_paired.txt
      [[ -f $f ]] && echo "v42_$a: $(grep -h 'paired difference' $f)"
    done
  } > results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt 2>&1
  date > results/.ablations_20261217_done
fi
echo "=== all done chain_ablations_20261217 $(date)"
