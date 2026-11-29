"""The "How to run" commands, printed at the end of ``--help`` of every DyCon entry point.

Same text as docs/COMMANDS.md (section "Quick reference"). Every command was run when it was
written (see the CHANGELOG entry "COMMANDS.md").
"""

HOW_TO_RUN = r"""
How to run (inside the container, from /root/marl-copa; the scripts/*.sh wrappers also work from the host).
Placeholders are in <angle brackets>.

 1. Training, mode A (all seeds in parallel on the GPU):
      bash scripts/dycon_train.sh --tag <TAG> [--methods dycon copa aqmix ...] [--seeds <SEED> ...] [--total_steps <N>] [--obs-radius <FRAC|inf>] [--strategy_matrix]
      e.g. bash scripts/dycon_train.sh --tag A_run1 --seeds 1001 1003 1005 --strategy_matrix
      e.g. bash scripts/dycon_train.sh --tag T_rho050 --obs-radius 0.5            (radius 0.5 L; inf = no masking)
 2. Training, mode B (egocentric cone; length = equal area with the 0.1 L disc unless --cone-range is given):
      bash scripts/dycon_train.sh --tag <TAG> --obs-mode B [--fov-deg <DEG>] [--cone-range <M>] [--seeds <SEED> ...] [--total_steps <N>]
      e.g. bash scripts/dycon_train.sh --tag B_run1 --obs-mode B --fov-deg 120 --fov-range-m 1.5 --seeds 1001 --total_steps 1000000
 3. Training, mode B + global coordinates (--ego):
      bash scripts/dycon_train.sh --tag <TAG> --obs-mode B --ego [--fov-deg <DEG>] [--fov-range-m <M>] [--seeds <SEED> ...] [--total_steps <N>]
      e.g. bash scripts/dycon_train.sh --tag Bego_run1 --obs-mode B --ego --fov-deg 120 --fov-range-m 1.5 --seeds 1001 --total_steps 1000000
 4. Training dashboard + TensorBoard (one command):
      bash scripts/dashboard.sh [--run <TAG>]
      e.g. bash scripts/dashboard.sh --run A_run1        (http://localhost:8088 and http://localhost:6006)
 5. Final evaluation (all seeds of a run at once, 1000 stored scenarios x 145 steps):
      bash scripts/final_eval.sh --list-runs
      bash scripts/final_eval.sh --run <TAG> [--ckpt best|last|<STEP>] [--set S5|S3|S4|D3to5|D5to3|Dvar]
      bash scripts/final_eval.sh --run <TAG>/dycon/seed<SEED>          (one seed)
      bash scripts/final_eval.sh --run <TAG1> <TAG2>                   (several runs, one after the other)
      (also writes results/<TAG>/dashboard/<method>_seed<N>/best_policy.gif and final_eval_<set>_<ckpt>_<time>.png; --no_gif skips the GIF)
      e.g. bash scripts/final_eval.sh --run A_run1 --ckpt best --set S5
 6. Final dashboard (evaluation metrics only):
      bash scripts/eval_dashboard.sh [--run <TAG> ...] [--port <PORT>]
      e.g. bash scripts/eval_dashboard.sh                  (http://localhost:8090)
      e.g. bash scripts/eval_dashboard.sh --run T_run3     (only that run's evaluations)
 7. Aggregation over seeds (every method with finished, evaluated runs):
      bash scripts/aggregate_final_eval.sh [--set <SET>] [--ckpt best|last|step<STEP>] [--tags <TAG> ...]
      e.g. bash scripts/aggregate_final_eval.sh --set S5 --ckpt best
 8. Periodic evaluation (plateau test; final-eval procedure on the first 200 S5 scenarios):
      during training:  --eval-every <N> [--freeze-schedules-at <S>] [--checkpoint-every <N>]
      afterwards:       bash scripts/periodic_eval.sh --run <TAG>[/<method>/seed<SEED>] [--every <N>]
      e.g. bash scripts/periodic_eval.sh --run T_run3 --every 500000      (box plots in the training dashboard)
 9. Train-only (speed: no Val process, no live snapshots, no GIFs; CPU usage shown in the terminal):
      bash scripts/dycon_train.sh --tag <TAG> --train-only [any training flag]
      bash scripts/dashboard.sh --train-only           (every train-only launch: stacked reward charts, /train_only)
      bash scripts/final_eval.sh --run <TAG> --ckpt last      (no best_val without Val)
      e.g. bash scripts/dycon_train.sh --tag T_fast1 --train-only --seeds 1001 1003 1005
10. Policy GIF of a run, also mid-training (best checkpoint so far; latest for train-only runs):
      bash scripts/policy_gif.sh --run <TAG>[/<method>/seed<SEED>] [--ckpt best|last|<STEP>] [--set S5 --index 0 --count 1]
      e.g. bash scripts/policy_gif.sh --run T_run_10M      (results/T_run_10M/dashboard/dycon_seed1003/policy_best_*.gif)
11. Plan losses (DyCon): calibration drift of a run (also mid-training) / plan diagnostic of checkpoints:
      bash scripts/plan_ratios.sh --run <TAG>[/dycon/seed<SEED>] [--at 1000000 last]
      bash scripts/diagnose_plan.sh --runs <TAG> [--steps 5000000 last] [--episodes 64]
Full guide: docs/COMMANDS.md
"""


def epilog():
    """Text appended to ``--help`` (argparse epilog; use RawDescriptionHelpFormatter)."""
    return HOW_TO_RUN
