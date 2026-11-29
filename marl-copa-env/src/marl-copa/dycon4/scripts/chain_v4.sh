#!/usr/bin/env bash
# DyCon v4 campaign (user, 2026-11-26): is the gain now due to CONSENSUS or still to COMMUNICATION?
# Unattended, one step after the other (never more than 5 trainings at once). Everything under results_v4/.
#   0. GPU smoke run of v4 (1 seed, 20,000 steps): stops the chain on failure; logs the throughput; deleted after
#   1. tr_A_v4       mode A, full v4                        train -> final eval S5 -> knockouts -> packet loss
#   2. tr_A_v4_eps0  mode A, no consensus (eps 0, no L_acc) train -> final eval S5       (dycon4/config/v4_eps0.yaml)
#   3. tr_A_v4_K0    mode A, no messages (K = 0)            train -> final eval S5
#   4. tr_Bego_v4    mode B + ego, full v4                  train -> final eval S5 -> knockouts -> packet loss
#   After every step: results_v4/consensus_vs_comm_S5.txt (dycon4.attribution, with the VERDICT line),
#                     results_v4/compare_S5.txt (dycon4.compare), results_v4/robustness_S5.txt (dycon4.robustness)
# Knockouts (same trained policy, S5): eps0 (no averaging), nomap (received maps not merged), eps0_nomap, K0 (no messages)
#   -> results_v4/<run>/robust/seed<S>_<test>/summary.json      Packet loss 0.3 / 0.6 / 0.9 -> same folder.
# Resumable: a run whose 5 seeds have best_val is not retrained; an existing evaluation is not redone;
#            a run folder that exists but is incomplete is reported and left alone (look at it, then remove or finish it).
# Start (host):   docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_v4.sh
# Log:            results_v4/chain_v4.log            Verdict: results_v4/consensus_vs_comm_S5.txt
# Stop:           pkill -f "[c]hain_v4.sh"   then   pkill -INT -f "[d]ycon4.run_seeds"   (inside the container)
# Dry run:        CHAIN_DRY=1 bash dycon4/scripts/chain_v4.sh   (prints the commands to stdout, runs nothing)
# Memory (2026-11-27): a v4 training holds ~10 GB of RAM (replay windows carry the 46-number map in psi / messages).
#   5 at once ran this 62 GB host out of memory (20 h of swapping, then a reboot), so at most CHAIN_MAX_PARALLEL
#   (default 3) trainings run at once: 5 seeds = 3 + 2. Runs are independent, so results do not depend on it.
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
R=results_v4
DRY=${CHAIN_DRY:-0}
MAXPAR=${CHAIN_MAX_PARALLEL:-3}
SEEDS=(1001 1003 1005 1007 1009)   # the seeds of dycon/config/dycon.yaml (as in v2)
if [[ $DRY != 1 ]]; then
  [[ -f /.dockerenv ]] || { echo "run inside the container: docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_v4.sh"; exit 1; }
  mkdir -p $R
  exec >> $R/chain_v4.log 2>&1
fi
echo "=== start $(date)"
if [[ $DRY != 1 ]] && pgrep -f "[d]ycon4?[.]run_seeds" > /dev/null; then echo "another training is running: refused"; exit 1; fi

run() { if [[ $DRY == 1 ]]; then echo "DRY: $*"; return 0; fi; "$@"; }

# complete TAG: every seed has a best_val checkpoint
complete() { local s; for s in "${SEEDS[@]}"; do [[ -d $R/$1/dycon/seed$s/best_val ]] || return 1; done; }
# evaluated TAG: every seed has an S5 best_val final evaluation
evaluated() { local s; for s in "${SEEDS[@]}"; do compgen -G "$R/$1/dycon/seed$s/evals/S5_best_*/eval.json" > /dev/null || return 1; done; }

# train TAG [run_seeds flags...]
train() {
  local tag=$1; shift
  if complete $tag; then echo "skip training $tag: 5 seeds with best_val"; return 0; fi
  if [[ -d $R/$tag ]]; then echo "INCOMPLETE $R/$tag exists without 5 best_val: left alone, step skipped"; return 1; fi
  [[ $DRY == 1 ]] || free -g | sed 's/^/[memory] /'
  run python3 -B -u -m dycon4.run_seeds --tag $tag --max_parallel $MAXPAR "$@" || { echo "TRAINING FAILED: $tag"; return 1; }
}
# final TAG: final evaluation on S5 (best_val, 1,000 episodes per seed, no GIF)
final() {
  if evaluated $1; then echo "skip final eval $1: done"; return 0; fi
  run python3 -B -u -m dycon4.final_eval --run $1 --set S5 || { echo "FINAL EVAL FAILED: $1"; return 1; }
}
# ev RUN SEED NAME [dycon4.evaluate flags...]   (skipped when the summary already exists)
ev() {
  local run=$1 seed=$2 name=$3; shift 3
  local out=$R/$run/robust/seed${seed}_$name ck=$R/$run/dycon/seed$seed/best_val
  [[ -f $out/summary.json ]] && return 0
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.evaluate --checkpoint $ck --scenario_set S5 --output $out $*"; return 0; fi
  [[ -d $ck ]] || { echo "MISSING checkpoint $ck"; return 0; }
  mkdir -p $R/$run/robust
  rm -rf "$out"
  python3 -B -m dycon4.evaluate --checkpoint "$ck" --scenario_set S5 --output "$out" "$@" > /dev/null 2>"$out.err" \
    && rm -f "$out.err" && echo "ok $run seed$seed $name" || echo "EVAL FAILED $run seed$seed $name (see $out.err)"
}
# tests RUN: knockouts first (the consensus question), then packet loss
tests() {
  local run=$1 s
  for s in "${SEEDS[@]}"; do
    ev $run $s eps0 --eps 0
    ev $run $s nomap --no_map_share
    ev $run $s eps0_nomap --eps 0 --no_map_share
    ev $run $s K0 --K 0
  done
  for s in "${SEEDS[@]}"; do
    ev $run $s p0.3 --p_loss 0.3
    ev $run $s p0.6 --p_loss 0.6
    ev $run $s p0.9 --p_loss 0.9
  done
}
# tables: rewrite the three reports and print the verdict into the log
tables() {
  if [[ $DRY == 1 ]]; then echo "DRY: python3 -B -m dycon4.attribution > $R/consensus_vs_comm_S5.txt (+ compare, robustness)"; return 0; fi
  python3 -B -m dycon4.attribution > $R/consensus_vs_comm_S5.txt 2>&1
  python3 -B -m dycon4.compare --tags tr_A_v4 tr_A_v4_eps0 tr_A_v4_K0 tr_Bego_v4 tr_A_abl_noplan tr_Bego3 tr_A2 \
    tr_AQMIX1 tr_COPA1 --ref tr_AQMIX1 > $R/compare_S5.txt 2>&1
  python3 -B -m dycon4.robustness --tags tr_A_v4 tr_Bego_v4 tr_A_abl_noplan tr_Bego3 tr_A2 tr_AQMIX1 \
    > $R/robustness_S5.txt 2>&1
  grep -h "VERDICT" $R/consensus_vs_comm_S5.txt
}

echo "=== 0. GPU smoke run $(date)"
if complete tr_A_v4; then echo "skip: tr_A_v4 already trained"
else
  run rm -rf "${R:?}/v4_gpu_smoke"
  if run python3 -B -u -m dycon4.run_seeds --tag v4_gpu_smoke --seeds 1001 --total_steps 20000; then
    [[ $DRY == 1 ]] || grep -ho "[0-9]* st/s" $R/v4_gpu_smoke/logs/*.log 2>/dev/null | tail -1 | sed 's/^/smoke throughput: /'
    run rm -rf "${R:?}/v4_gpu_smoke"
  else
    echo "SMOKE RUN FAILED: chain stopped (kept for inspection: $R/v4_gpu_smoke)"; exit 1
  fi
fi

echo "=== 1. tr_A_v4: mode A, full v4 $(date)"
train tr_A_v4 && final tr_A_v4 && tests tr_A_v4
tables

echo "=== 2. tr_A_v4_eps0: mode A, no consensus $(date)"
train tr_A_v4_eps0 --config dycon4/config/v4_eps0.yaml && final tr_A_v4_eps0
tables

echo "=== 3. tr_A_v4_K0: mode A, no messages $(date)"
train tr_A_v4_K0 --K 0 && final tr_A_v4_K0
tables

echo "=== 4. tr_Bego_v4: mode B + ego, full v4 $(date)"
train tr_Bego_v4 --obs-mode B --ego && final tr_Bego_v4 && tests tr_Bego_v4
tables
echo "=== all done $(date)"
