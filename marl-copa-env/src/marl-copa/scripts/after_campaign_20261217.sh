#!/usr/bin/env bash
# HOST waiter after the campaign 2026-12-17 (user 2026-12-17: reorganize the results, then train v4.3 and the v4.2
# ablations). Unattended, one step after the other; any failure writes "FAILED: ..." and stops: NO training is started.
#   1. waits for results_v42/.campaign_20261217_done (chain_20261217.sh) and for the campaign commit + push of
#      scripts/host_commit_20261217.sh (its log has "PUSHED"; failure = "COMMIT FAILED", or host_commit ended without
#      "PUSHED": a "PUSH FAILED" try is waited out, host_commit retries hourly); refuses to start while the live
#      host_commit_20261217.sh differs from this branch's copy (the deploy-key push line must be patched in place first);
#   2. git merge reorg-v43 into results-v4 in /home/msmarl3/docker_env (reorg-v43 must be fully committed; a conflict
#      is aborted);
#   3. stops the host RAM guard (its folder r_evals/ram_20261214 is moved), runs scripts/oneoff/reorganize_20261217.py
#      --apply in the container (the result folders belong to root there), restarts the guard at its new place;
#   4. unit tests in the container, CPU (tests/, dycon42/tests, dycon43/tests; unittest: there is no pytest there);
#   5. starts scripts/chain_ablations_20261217.sh in the container the way the campaign chain was (docker exec -d).
# Steps 1-3 are skipped when archive/.reorg_20261217_done exists (reorganized), so a restart goes on from the tests.
# Log: /tmp/after_campaign_20261217.log until the reorganization, then results/after_campaign_20261217.log (the /tmp
# part is copied in first). Before the chain: a short GPU probe of v4.4 ("PROBE OK" / "PROBE FAILED", never stops it).
# Events: "STEP", "FAILED", "CHAIN STARTED".
# Start (host, from the reorg-v43 worktree: the live tree has this file only after the merge):
#   nohup setsid bash /home/msmarl3/docker_env_reorg/marl-copa-env/src/marl-copa/scripts/after_campaign_20261217.sh > /dev/null 2>&1 &
# AFTER_DRY=1: prints the steps and the checks to stdout; waits for nothing and changes nothing.
set -u
GIT_TOP=/home/msmarl3/docker_env
LIVE=$GIT_TOP/marl-copa-env/src/marl-copa
WT=$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BRANCH=reorg-v43
TARGET=results-v4
C=copa_lab_rtx50
M=/root/marl-copa                     # the live tree inside the container
DRY=${AFTER_DRY:-0}
LOG=/tmp/after_campaign_20261217.log
NEWLOG=$LIVE/results/after_campaign_20261217.log
GUARD_OLD=$LIVE/r_evals/ram_20261214
GUARD_LOG=$LIVE/results/2026-12-14_ram/data/guard.log
CLOG=$LIVE/results_v42/commit_20261217.log
[[ $DRY == 1 ]] || exec >> $LOG 2>&1
step() { echo "STEP $* $(date)"; }
fail() {   # dry: report and go on, to show every step
  if [[ $DRY == 1 ]]; then echo "DRY: would stop here: FAILED: $*"; return 0; fi
  echo "FAILED: $* (no training started) $(date)"; exit 1
}
run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }
guard_alive() { pgrep -f "^bash scripts/host_ram_guard[.]sh" > /dev/null; }      # anchored: not a shell that names it
commit_alive() { pgrep -f "^bash scripts/host_commit_20261217[.]sh" > /dev/null; }
to_newlog() {   # from now on log in results/ (the /tmp part copied first)
  [[ $DRY == 1 ]] && return
  cat $LOG >> "$NEWLOG"
  exec >> "$NEWLOG" 2>&1
  echo "(lines above: $LOG, before the reorganization)"
}
main() {   # parsed whole before it runs: edits of this file in the worktree cannot reach a running waiter
echo "=== start after_campaign_20261217 (worktree $WT) $(date)"

if [[ -f $LIVE/archive/.reorg_20261217_done ]]; then
  echo "skip steps 1-3: $LIVE/archive/.reorg_20261217_done exists (already reorganized)"
  to_newlog
else
  # the campaign commit adds the live copy: any difference from this branch's copy is a merge conflict at step 2
  cmp -s "$LIVE/scripts/host_commit_20261217.sh" "$WT/scripts/host_commit_20261217.sh" || \
    fail "live scripts/host_commit_20261217.sh differs from $WT's (patch its push line in place first)"
  step "1 wait for the campaign end and its commit + push"
  if [[ $DRY == 1 ]]; then echo "DRY: wait for $LIVE/results_v42/.campaign_20261217_done, then PUSHED in $CLOG"
  else
    until [[ -f $LIVE/results_v42/.campaign_20261217_done ]]; do sleep 300; done
    until grep -qa "^PUSHED\|^COMMIT FAILED" "$CLOG" 2> /dev/null || ! commit_alive; do sleep 60; done
    grep -qa "^PUSHED" "$CLOG" || fail "campaign commit / push: $(grep -a 'FAILED' "$CLOG" | tail -1) (host_commit ended)"
    while commit_alive; do sleep 10; done
    echo "campaign committed and pushed: $(git -C $GIT_TOP log --oneline -1)"
  fi

  step "2 merge $BRANCH into $TARGET"
  dirty=$(git -C "$WT" status --porcelain)
  [[ -z $dirty ]] || fail "$BRANCH has uncommitted changes in $WT (the merge would leave them out): $(echo "$dirty" | head -3 | tr '\n' ' ')"
  head=$(git -C $GIT_TOP rev-parse --abbrev-ref HEAD)
  [[ $head == "$TARGET" ]] || fail "$GIT_TOP is on $head, not $TARGET"
  if ! run git -C $GIT_TOP merge --no-edit -m "Merge $BRANCH into $TARGET: results layout, v4.3, v4.2 ablation arms

Co-Authored-By: Claude Code <noreply@anthropic.com>" $BRANCH; then
    git -C $GIT_TOP merge --abort 2> /dev/null
    fail "git merge $BRANCH (conflict or local changes in the way): merge aborted, tree as before"
  fi
  [[ $DRY == 1 ]] || git -C $GIT_TOP log --oneline -1

  step "3 reorganize the results (RAM guard stopped meanwhile)"
  if guard_alive; then
    run touch $GUARD_OLD/guard.stop
    if [[ $DRY != 1 ]]; then for _ in $(seq 12); do guard_alive || break; sleep 5; done; fi
    [[ $DRY == 1 ]] || ! guard_alive || fail "the RAM guard did not stop"
  fi
  run docker exec $C python3 -B $M/scripts/oneoff/reorganize_20261217.py --root $M --apply || \
    fail "reorganization (output above; old roots may be half moved, see archive/MOVES.tsv; RAM guard is STOPPED)"
  # results/ belongs to root: the host log and the guard folder are handed to this user
  run docker exec $C bash -c "touch $M/results/after_campaign_20261217.log &&
    chown $(id -u):$(id -g) $M/results/after_campaign_20261217.log $M/results/2026-12-14_ram/data" || \
    fail "chown of the host log / guard folder (RAM guard is STOPPED)"
  to_newlog
  if [[ $DRY == 1 ]]; then echo "DRY: (cd $LIVE && nohup setsid bash scripts/host_ram_guard.sh &)"
  else ( cd $LIVE && nohup setsid bash scripts/host_ram_guard.sh > /dev/null 2>&1 & ); sleep 10
  fi
  last=$(grep -a "guard start\|guard stop\|TRIGGERED" "$GUARD_LOG" 2> /dev/null | tail -1)
  [[ $last == "guard start"* ]] || fail "RAM guard not restarted ($GUARD_LOG: ${last:-no log})"
fi

step "4 unit tests (container, CPU)"
for d in "tests" "dycon42/tests -t ." "dycon43/tests -t ." "dycon44/tests -t ."; do   # tests/ is no package: its own top level
  run docker exec $C bash -c "cd $M && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3 -B -m unittest discover -s $d 2>&1 | tail -n 40; exit \${PIPESTATUS[0]}" || \
    fail "unit tests in ${d%% *}"
done

# v4.4 has never run on the GPU (compiled): 40k steps of each arm while nothing trains. A failure does not stop v4.3.
step "4b GPU probe of the v4.4 arms (dycon44)"
run docker exec $C bash -c "cd $M && for a in rule learned; do
  rm -rf /tmp/v44_probe_\$a
  timeout 900 python3 -B -u -m dycon44.train --tag v44_probe_\$a --seed 1001 --total_steps 40000 --checkpoint-every 20000 \
    --train-only --config dycon44/config/v44_\$a.yaml --output /tmp/v44_probe_\$a > /tmp/v44_probe_\$a.log 2>&1 \
    && echo \"PROBE OK v44_\$a: \$(grep '^it ' /tmp/v44_probe_\$a.log | tail -1)\" \
    || echo \"PROBE FAILED v44_\$a (container: /tmp/v44_probe_\$a.log): \$(tail -2 /tmp/v44_probe_\$a.log)\"
done"

step "5 start the ablation chain"
if docker exec $C pgrep -f "chain_ablations_20261217[.]sh" > /dev/null; then fail "chain_ablations_20261217.sh already running"; fi
run docker exec -d $C bash -c "cd $M && exec bash scripts/chain_ablations_20261217.sh"
if [[ $DRY != 1 ]]; then
  sleep 60
  CH=$LIVE/results/chain_ablations_20261217.log
  grep -qa "=== start chain_ablations_20261217" "$CH" 2> /dev/null || fail "the chain wrote no start line in $CH"
  ! grep -qa "^FAILED" "$CH" || fail "the chain stopped: $(grep -a '^FAILED' "$CH" | tail -1)"
fi
echo "CHAIN STARTED chain_ablations_20261217 (log results/chain_ablations_20261217.log) $(date)"
echo "=== all done after_campaign_20261217 $(date)"
}
main "$@"; exit
