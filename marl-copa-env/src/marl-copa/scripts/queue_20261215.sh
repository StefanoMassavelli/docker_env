#!/usr/bin/env bash
# Queue (user 2026-12-15): after the v4.2 obs-0.2 training, 6 more v4.2 seeds (dycon42/scripts/chain_v42_12.sh),
# THEN the Mag2 intent-loss probe (VARIANTS=noint). chain_v42_12.sh waits for the training lock itself; the probe
# starts only after that chain has finished (training + S5 evaluations + tables).
cd /root/marl-copa || exit 1
export PYTHONPATH=$PWD
echo "queue_20261215 start $(date)" >> r_evals/mag2_field_20261214/diag/probes.log
CHAIN_MAX_PARALLEL=3 bash dycon42/scripts/chain_v42_12.sh   # user 2026-12-15: 3 at once (RAM guard 55 GiB)
echo "v42_12 finished, noint probe waiting for the lock $(date)" >> r_evals/mag2_field_20261214/diag/probes.log
VARIANTS=noint flock results_v4/.train.lock bash r_evals/mag2_field_20261214/diag/run_probes.sh
