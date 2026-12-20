#!/usr/bin/env bash
# 2026-12-17 04:25: seed 1005 of tr_A_mag3 failed at start (MPS: "User did not send valid credentials").
# It is retrained here WITHOUT MPS (GPU in Default compute mode); when seeds 1001 and 1005 are done and the old
# run_seeds has exited, chain_20261217.sh is started again (it skips the finished training and goes on).
set -u
cd /root/marl-copa || exit 1
export PYTHONPATH=$PWD
R=results_mag3/tr_A_mag3
LOG=results_v42/chain_20261217.log
echo "=== RESUME: seed1005 retrained without MPS $(date)" >> $LOG
env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -B -u -m dycon_mag3.train --config dycon_mag3/config/mag3.yaml --method dycon --seed 1005 \
  --tag tr_A_mag3 --output /root/marl-copa/$R/dycon/seed1005 > $R/logs/dycon-seed1005.log 2>&1
code=$?
if [[ ! -f $R/dycon/seed1005/completed.json ]]; then echo "FAILED: seed1005 retrain (exit $code) $(date)" >> $LOG; exit 1; fi
echo "SEED END tr_A_mag3 seed1005 $(date)" >> $LOG
while pgrep -f "[-]m dycon_mag3.run_seeds --tag tr_A_mag3" > /dev/null || [[ ! -f $R/dycon/seed1001/completed.json ]]; do sleep 60; done
echo "=== RESUME: restarting chain_20261217 $(date)" >> $LOG
exec bash scripts/chain_20261217.sh
