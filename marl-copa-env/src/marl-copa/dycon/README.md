# DyCon — Dynamic Consensus for role assignment

## In short

This package holds DyCon v1, v1.5 and v2 and the parts that every later version reuses. v3 was planned but never written: v4 replaced it ([../docs/V2_STATUS.md](../docs/V2_STATUS.md), "Versions"). The reused parts are the trainer, learner, env wrappers, radio, evaluation and dashboards: `dycon4/`, `dycon42/` and `dycon43/` import `dycon.config`, `dycon.env.*`, `dycon.rollout`, `dycon.learner`, `dycon.modules.*`, `dycon.methods` and `dycon.eval_metrics`. The A-QMIX and COPA baselines are trained here too (`dycon.train --method aqmix|copa`, [baselines.py](baselines.py)).

### What it does
- **Plan.** Each agent keeps its own copy of the whole agent × role logit matrix L, with m = 3 roles ([config/dycon.yaml:78](config/dycon.yaml)). On every step it runs K = 3 message rounds with the neighbours within r_c = 0.4 L ([config/dycon.yaml:28](config/dycon.yaml), [:101](config/dycon.yaml)) and averages the copies with step ε = 0.5. Its role is its own row, z_i = softmax(L_i[i] / T_r), and the Q-head reads that role. **Why:** this replaces COPA's coach, which sees everything, with an agreement that only needs local radio links.
- **Training (CTDE).** The A-QMIX mixer sees the global state during training. At execution the policy accepts only local keys ([modules/agent.py:46](modules/agent.py)); `tests/test_dycon_leak.py` enforces this.
- **Shared parts.** Env with joins and leaves ([env/dynamic_env.py](env/dynamic_env.py), [env/scenario.py](env/scenario.py)); lossy, delayed radio ([comm.py](comm.py)); mode-B cone sensing ([env/sensing.py](env/sensing.py)); trainer ([train.py](train.py), [run_seeds.py](run_seeds.py)); final evaluation on stored, hashed scenario sets ([evaluate.py](evaluate.py), [final_eval.py](final_eval.py)).

### What it needs (inputs)
- **Observations, local only** ([modules/agent.py:46-49](modules/agent.py)):
  - Mode A: `o`, `e`, `m`, `c` (own features, entities, visibility mask within ρ_o = 0.1 L ([config/dycon.yaml:27](config/dycon.yaml)), own attributes).
  - Mode B: `ob_self`, `ob_tok`, `ob_mask` (120° cone with noise; [env/sensing.py](env/sensing.py)).
  - Both modes: `alive`, plus `links` and `delay` (the radio's output), plus `rc` (only for `--reconnect obs`).
- **Messages, every round** ([modules/consensus.py:278-280](modules/consensus.py)):
  - Content: the sender's plan copy L with `known` and `age` per row, its attributes c, and ψ = W_ψ e (d_ψ = 8, [config/dycon.yaml:306](config/dycon.yaml)).
  - Channel: loss p ~ U(0, 0.3) and delay {0, 1, 2} steps, drawn per episode ([config/dycon.yaml:46-47](config/dycon.yaml)).
- **Training only:** the global state and the global mask M*, read by the mixer ([learner.py:279](learner.py) `_mix`).
- **Config:** [config/dycon.yaml](config/dycon.yaml). It holds every hyperparameter; the flagged choices are under `assumptions:`.
- **Data:** the stored sets in `scenarios/*.json`, hashed in `scenarios/MANIFEST.json`. `val35` is used for checkpoint selection; S3 / S4 / S5 / D3to5 / D5to3 / Dvar / S5_inv2 / S5_inv3 are used for testing. These sets are never regenerated.

### Where the learning is
One RMSprop optimiser trains every module below ([learner.py:251](learner.py)). The total loss is summed at [learner.py:406-417](learner.py). Gradients flow through all K rounds.

| Learned module | file:line | Trained by |
|---|---|---|
| Local encoder (entity MHA + MLP) | [modules/encoder.py:71](modules/encoder.py) | every policy loss |
| Consensus: W_ψ, g_θ (row proposal), f_loc (own-row evidence), φ_w (joiner's hidden state), query / key attention | [modules/consensus.py:95-100](modules/consensus.py) | every policy loss |
| GRU cell; Q-head | [modules/agent.py:90](modules/agent.py); [:91](modules/agent.py) | L_TD |
| ψ reader + `q_ctx` (v1.5 / v2, `q_read_psi`) | [modules/agent.py:102-103](modules/agent.py), [modules/inbox_read.py:31](modules/inbox_read.py) | L_TD |
| Mixer: COPA's A-QMIX hypernetwork ([../copa/modules/mixer.py:55](../copa/modules/mixer.py)); the `vdn` option has no weights ([learner.py:70](learner.py)) | [learner.py:76-80](learner.py) | L_TD |
| Role posterior | [modules/losses.py:214](modules/losses.py) | L_MI |
| Colour target head (diagnostic; detached inputs) | [modules/losses.py:304](modules/losses.py) | L_target only |

| Loss | Definition | Used at | Weight (default) |
|---|---|---|---|
| L_TD | MSE(Q_tot, r + γ · target max Q_tot) | [learner.py:378-389](learner.py) | 1 |
| L_acc | JS divergence between neighbours' copies | [modules/losses.py:88](modules/losses.py), [learner.py:347](learner.py) | λ_a 0.01 |
| L_MI | role predictable from own trajectory | [modules/losses.py:259](modules/losses.py), [learner.py:394](learner.py) | λ_m 0.001 |
| L_coh | role stability; off for 4 steps after an event | [modules/losses.py:200](modules/losses.py), [learner.py:349](learner.py) | λ_c 0.01 |
| L_bal | −H(team mean role) | [modules/losses.py:283](modules/losses.py), [learner.py:399](learner.py) | 0.01 ([config/dycon.yaml:336](config/dycon.yaml)) |
| L_div, L_cap | role diversity / capacity (v1.5 only) | [modules/losses.py:113](modules/losses.py), [:139](modules/losses.py), [learner.py:364-365](learner.py) | 0, off ([config/dycon.yaml:140](config/dycon.yaml), [:146](config/dycon.yaml)) |
| L_target | colour cross-entropy (diagnostic head only) | [modules/losses.py:325](modules/losses.py), [learner.py:495](learner.py) | λ_t 0.01 |

The baselines use COPA's unmodified `QLearner`: L_TD at [../copa/modules/q_learner.py:191](../copa/modules/q_learner.py), the imaginary TD at :221, and the VI term at :233-236.

### What it achieves
S5 test set, best_val checkpoint, 1,000 episodes per seed; reward mean ± std over seeds. Source: `archive/pre-v4/data/aggregate_final_eval_S5_best.csv` (was `results/aggregate_final_eval_S5_best.csv`). p-values: Welch's t-test against A-QMIX; those marked † appear in [../docs/V2_STATUS.md](../docs/V2_STATUS.md) §3, the others were computed with the same test from that file's n / mean / std columns.

| Rank | Run (version) | Seeds | Reward | vs A-QMIX | p |
|---|---|---|---|---|---|
| 1 | COPA (`tr_COPA1`) | 3 | 168.2 ± 16.9 | +54.4 | 0.016 |
| 2 | A-QMIX-full (`tr_AQF1`, sees M*) | 3 | 154.4 ± 18.0 | +40.7 | 0.042 |
| 3 | v1.5 A (`tr_A2`) | 3 | 126.9 ± 4.3 | +13.1 | 0.027 † |
| 4 | v2 A (`tr_A_abl_noplan`) | 5 | 126.2 ± 10.1 | +12.5 | 0.075 † |
| 5 | v1.5 B + ego (`tr_Bego2`) | 3 | 124.3 ± 1.5 | +10.5 | 0.043 † |
| 6 | v2 B + ego (`tr_Bego3`) | 5 | 124.2 ± 4.0 | +10.4 | 0.051 † |
| 7 | v1 A (`tr_A_old1`) | 3 | 117.7 ± 5.3 | +3.9 | 0.49 |
| 8 | v1.5 trained with K = 0 (`tr_A_abl_K0`) | 3 | 116.5 ± 3.4 | +2.7 | 0.59 † |
| 9 | A-QMIX (`tr_AQMIX1`) | 10 | 113.8 ± 14.0 | — | — |
| 10 | v1.5 without the ψ read (`tr_A_abl_noread`) | 3 | 111.3 ± 2.3 | −2.5 | 0.60 |

- **Why DyCon beats A-QMIX.** The gain comes from the messages. Trained with K = 0, DyCon is no better than A-QMIX (rank 8). In v2, switching off only the plan averaging (ε = 0) costs 3–4 points, while K = 0 costs 36–39 ([../docs/V2_STATUS.md](../docs/V2_STATUS.md) §3–4).
- **Baselines at 12 seeds** (same trainer, outlier rule applied): COPA 169.4 ± 10.7 and A-QMIX 108.3 ± 7.0, with n = 10 each. Source: `results/2026-12-06_seeds12/data/12seeds_S5/tier_list.txt` (was `r_evals/seeds12/12seeds_S5/tier_list.txt`). The gap to COPA, mostly invaders that nobody saw, motivated v4 ([../dycon4/README.md](../dycon4/README.md)).

## Details

Implementation of `01_DyCon_method.md`. Roles (collect / defend / deliver) are agreed by
**decentralised consensus on the agent × role logit matrix**: every agent keeps its own copy
of the whole matrix and only exchanges messages with neighbours within `r_c`. This replaces
COPA's omniscient coach. Training is CTDE: the A-QMIX mixer sees the global state. Execution
is fully decentralised.

`copa/` (author code) and `support/` (toolkit) are **not modified**. DyCon imports COPA's
`MHA`, `Mixer`, `ReplayBuffer`, `Agent`, `Coach` and `QLearner` and adds everything else in
this package. The existing toolkit, its methods and tests run as before.

All commands run inside the container (`bash docker/run.sh`), from `/root/marl-copa`. The `scripts/*.sh` wrappers below also work from the host.

## How to run
Exact, verified commands with placeholders and examples: **[docs/COMMANDS.md](../docs/COMMANDS.md)**. The same list is printed at the end of every entry point's `--help`.

| # | What | Command (example) |
|---|---|---|
| 1 | Training, mode A | `bash scripts/dycon_train.sh --tag <TAG> [--seeds <SEED> ...] [--total_steps <N>] [--obs-radius <FRAC\|inf>]`, e.g. `bash scripts/dycon_train.sh --tag A_run1 --seeds 1001 1003 1005 --strategy_matrix` |
| 2 | Training, mode B (egocentric) | `bash scripts/dycon_train.sh --tag <TAG> --obs-mode B [--fov-deg <DEG>] [--cone-range <M>] [--seeds ...] [--total_steps ...]` (default length: equal area with the 0.1 L disc), e.g. `bash scripts/dycon_train.sh --tag B_run1 --obs-mode B --fov-deg 120 --fov-range-m 1.5 --seeds 1001 --total_steps 1000000` |
| 3 | Training, mode B + global coordinates | the same with `--ego`, e.g. `bash scripts/dycon_train.sh --tag Bego_run1 --obs-mode B --ego --fov-deg 120 --fov-range-m 1.5 --seeds 1001 --total_steps 1000000` |
| 4 | Training dashboard + TensorBoard | `bash scripts/dashboard.sh [--run <TAG>]`, e.g. `bash scripts/dashboard.sh --run A_run1` |
| 5 | Final evaluation | `bash scripts/final_eval.sh --list-runs`; `bash scripts/final_eval.sh --run <TAG>[/dycon/seed<SEED>] [<TAG2> ...] [--ckpt best\|last\|<STEP>] [--set S5\|S3\|S4\|D3to5\|D5to3\|Dvar]`, e.g. `bash scripts/final_eval.sh --run A_run1 --set S5` |
| 6 | Final dashboard (evaluation metrics only) | `bash scripts/eval_dashboard.sh [--run <TAG> ...] [--port <PORT>]`, e.g. `bash scripts/eval_dashboard.sh --run T_run3` → http://localhost:8090 |
| 7 | Aggregation over seeds | `bash scripts/aggregate_final_eval.sh [--set <SET>] [--ckpt best] [--tags <TAG> ...]` |
| 8 | Periodic evaluation (plateau test) | during training `--eval-every <N> [--freeze-schedules-at <S>] [--checkpoint-every <N>]`; afterwards `bash scripts/periodic_eval.sh --run <TAG> [--every <N>]` (box plots in the training dashboard) |
| 10 | Train-only runs (no Val, no GIFs; CPU in the terminal) | `bash scripts/dycon_train.sh --tag <TAG> --train-only`; all of them on one page: `bash scripts/dashboard.sh --train-only` (stacked reward charts); evaluate with `--ckpt last` ([docs/COMMANDS.md §10](../docs/COMMANDS.md)) |
| 11 | Policy GIF of a run, also mid-training | `bash scripts/policy_gif.sh --run <TAG>[/<method>/seed<SEED>] [--ckpt best\|last\|<STEP>]`, e.g. `bash scripts/policy_gif.sh --run T_run_10M` |
| 12 | Old DyCon training (no plan losses, gradient ratios, role statistics or psi read; 7.5M, 1.13 m cone) | `bash scripts/dycon_train_old.sh --tag <TAG> [--obs-mode B --ego] [--strategy_matrix]` ([docs/COMMANDS.md §12](../docs/COMMANDS.md)) |
| 13 | Old training + invader report (seen, position, age) in ψ, relayed round by round and read by the Q-head | `bash scripts/dycon_train_OPM.sh --tag <TAG> [--obs-mode B --ego] [--strategy_matrix]`; the flag alone: `--invader-psi` ([docs/COMMANDS.md §13](../docs/COMMANDS.md)) |
| - | Save buttons: training dashboard (reward mean ± std, strategy matrices, first / best policy GIFs per seed) and eval board (box plots, table) | files under `results/<TAG>/exports/` and `results/exports/` ([docs/COMMANDS.md §4 / §6](../docs/COMMANDS.md)) |
| 9 | Role complementarity (DyCon; plan losses v2: sharp L_div + L_cap, calibrated per mode on the first 100k steps, gated on the invader; ON 2026-11-21..24, OFF by default since 2026-11-25; coherence reset on; L_ent off) | `--div-form sharp\|hinge`, `--lambda-div` / `--lambda-cap` (0 = off, the default; calibrated A 0.087 / 0.024), `--lambda-ent` (0), `--div-tau`, `--div-temp`, `--cap-max-frac`, `--div-gate none\|invader`, `--div-warmup-frac`, `--no-coh-reset-on-events`, `--acc-margin`, `--agent-id-embed`, `--no-q-read-psi` (the Q-head reads the received ψ; on by default); drift `bash scripts/plan_ratios.sh --run <TAG>`; checkpoint diagnostic `bash scripts/diagnose_plan.sh --runs <TAG>` ([docs/COMMANDS.md §9](../docs/COMMANDS.md)) |

The mode-B diagnostic ladder ((a) 360°/0.65 m, (b) 360°/1.5 m, (c) 120°/1.5 m, each with and without `--ego`) is in [docs/COMMANDS.md](../docs/COMMANDS.md#diagnostic-ladder-mode-b-commands-only).

## Workflow

| Step | Command |
|---|---|
| 1. Reproduce COPA / A-QMIX (original env, existing toolkit) | `bash scripts/train.sh --config configs/reproduce_copa.yaml --output results/reproduce_copa` then `bash scripts/evaluate.sh --experiment results/reproduce_copa` |
| 2. Scenario sets (**already generated**; never regenerate) | `python3 -B -m dycon.generate_scenarios` |
| 3. Coefficient grid (12 combos, 1 seed, 1M steps, Val) | `python3 -B -m dycon.grid_search --tag grid1 --parallel 4` |
| 4. Train all seeds in parallel on the GPU | `bash scripts/dycon_train.sh --tag TAG` (seeds 1001 1003 1005 1007 1009, 5 at a time; `--methods dycon aqmix copa` for the baselines) |
| 4b. One single run | `python3 -B -m dycon.train --tag TAG --method dycon --seed 1001` |
| 4c. Watch live | `bash scripts/dashboard.sh` → dashboard http://localhost:8088 + TensorBoard http://localhost:6006 (every value explained in [README-Values.md](README-Values.md)) |
| 4d. Train in observation mode B (cone sensor) | `bash scripts/dycon_train.sh --tag TAG_B --obs-mode B` |
| 5. Final results (all seeds of a launch at once, 1000 × 145-step S5 scenarios, best-on-Val checkpoint) | `python3 -B -m dycon.evaluate --run TAG` (`--set S3/S4/D3->5/D5->3/Dvar`, `--ckpt best/last/STEP`, `--list-runs`); over seeds and methods: `python3 -B -m dycon.aggregate_final_eval` |
| 5b. Final-results dashboard | `bash scripts/eval_dashboard.sh` → http://localhost:8090 |
| 5c. One checkpoint, several sets, stress tests | `python3 -B -m dycon.evaluate --checkpoint results/TAG/dycon/seed1001/best_val --scenario_set S3 S4 S5 D3to5 D5to3 Dvar` (stress: `--p_loss P`, `--delay D`, `--K 0` = no messages, `--eps 0` = messages but no plan averaging) |
| Unit tests | `python3 -B -m unittest discover -s tests -v` |

### Parallel seeds and live dashboard

**Commands**

```bash
# Host terminal 1: enter the running container
cd ~/docker_env/marl-copa-env && bash docker/start.sh
# inside the container (/root/marl-copa): 5 seeds of DyCon in parallel on the GPU
bash scripts/dycon_train.sh --tag TAG          # TAG is required and must be new: results go to results/TAG/
#   add --methods dycon aqmix copa for the baselines; any dycon.train flag is forwarded

# Host terminal 2: dashboard + TensorBoard with ONE command (opens both in the browser; Ctrl+C stops both)
cd ~/docker_env/marl-copa-env/src/marl-copa && bash scripts/dashboard.sh
#   -> http://localhost:8088 and http://localhost:6006 (next free ports if busy; the URLs are printed)
#   options: --tag TAG, --logdir DIR, --fps 6, --fixed_length, --no_browser
```

**Results of one launch: `src/marl-copa/results/<TAG>/`**

```
results/<TAG>/
    launch.json                  commands, PIDs, states (read by the dashboard)
    logs/<method>-seed<N>.log    full output of every run
    <method>/seed<N>/            one run: progress.json, live/, metrics.csv, val_history.csv,
                                 checkpoints/step_*/, best_val/, completed.json, tensorboard/, ...
    dashboard/<run>/             episode GIFs + status.json written by the dashboard
```

- `--tag` is required by `dycon_train.sh` / `dycon.run_seeds`, `dycon.train` and `dycon.grid_search`.
- An existing `results/<TAG>` is refused, so every launch gets a new folder and the toolkit's own `results/*` experiments are never touched.
- Tags may contain letters, digits, `_`, `.` and `-`.

**Training episodes (user choice).** Every training episode has a **fixed team** whose size is drawn at random from **3, 4 or 5** agents, with no joins or leaves. This differs from the brief, where n_t ∈ [2, 4] and composition events happen in 50 % of the episodes.
- Checkpoints are selected on the matching Val set **`val35`** (200 stored scenarios, fixed team 3–5).
- The brief's original `val` file is kept unchanged but no longer used for selection.
- Joins and leaves are still used by the evaluation sets D3→5, D5→3 and Dvar, and by the dashboard's dynamic view.

**How the parallel launch works (`dycon.run_seeds`)**
- One `dycon.train` process per (method, seed), all on the GPU at once. A single run uses ~1.6 GB and leaves the GPU mostly idle, because its update is bound by Python and kernel-launch overhead.
- The processes run under NVIDIA MPS, which the launcher starts and stops itself (`--no_mps` turns it off). Without MPS, processes from different CUDA contexts only time-slice the GPU.
- Measured with 3 DyCon seeds on the RTX 5090:

  | Setup | Throughput vs one run |
  |---|---|
  | 3 parallel, no MPS | ≈1.8× |
  | 3 parallel, with MPS | ≈2.5× |

  Results were identical with and without MPS. On CPU, a seed trained in parallel gives exactly the same Val scores and losses as the same seed trained alone. The dashboard's rendering does not change this throughput (measured: ≈480 steps/s per run with and without it).
- **Terminal:** one loading bar per run, `[████░░░░] steps done / total (%)`, plus reward, best Val, speed, ETA and phase, and a TOTAL bar.
  - Redrawn in place every 2 s (`--refresh`).
  - When the output is redirected to a file, a plain block is printed every 30 s.
  - The values come from each run's `progress.json`, rewritten after every iteration (≈2–3 s).
- Other options:
  - `--seeds`, `--methods`;
  - `--max_parallel N` (default: `assumptions.max_parallel_runs` = 5);
  - `--gpus 0 1` (round-robin over GPUs);
  - `--dry_run`.
- Ctrl+C stops every run cleanly; there is no mid-run resume.

**Dashboard (`dycon.dashboard`)**
- **Only the current launch is shown.** Without a TAG, the dashboard follows the newest launch and switches automatically when a new one starts; the previous runs disappear. `bash scripts/dycon_dashboard.sh TAG` pins one launch instead.
- **Runs table:**
  - state / phase (training, validating, completed, ...);
  - a steps bar (done / total);
  - reward, best and last Val M1, speed, ETA, last checkpoint, updates, observation mode and K.
- **Training curves:** any logged metric, optionally as mean ± std over the seeds of a method.
- **Val chart:** Val M1 at each checkpoint.
- **Three continuously refreshed episode videos:** "Training-like (3–5, fixed)", "Large team (6–8)" and "Dynamic team (3–5)".
  - Each video is a **new random episode** played greedily by the run's newest policy.
  - Training saves its policy to `<run>/live/` every 15 s.
  - When a video ends the next one starts at once (measured: a new GIF every ≈8–9 s for 12.2 s videos); if none is ready yet, the current one replays.
  - The videos are rendered by 2 separate low-priority (nice 10), single-thread CPU processes, so they never block or slow training.
  - The run selected in the page is rendered first.
  - The episodes are drawn from `dashboard.render_seed`, never from the stored test sets.
  - The "large" view uses an 8-slot world; the networks do not depend on the number of agents.
- **Meaning of every value:** [README-Values.md](README-Values.md).
- **Settings:** `dashboard:` in `config/dycon.yaml`.

### `dycon.train` flags
`--tag TAG (required) --method {dycon,aqmix,aqmix_full,copa,copa_without_vi} --seed --K --r_c (fraction of L) --obs-mode {A,B}`
`--ego --fov-deg --fov-range-m --pose-sigma --heading-sigma --p-d --sigma (m) --perception-delay --fov-noise` (mode B only; see "Observation mode B" below)
`--lambda_a --lambda_m --lambda_c --no_acc --no_mi --no_coh --no_target --no_role_balance --no_fast --reconnect {off,obs,shaping,rule} --total_steps --n_envs --device --config --output`.

- `--no_role_balance`: removes the team role balance `L_bal` (on by default; see "Roles spread across the team" below).
- `--no_fast`: exact math, no TF32 and no `torch.compile` (fast math is on by default, training process only).
- Val is evaluated in a background process (`dycon/val_worker.py`). Training never waits for it, and Val
  episodes no longer consume the training process's random numbers.
- `--train-only`: no Val process, no `val_history.csv` / `best_val/`, no `live/` snapshots (so no dashboard GIFs);
  checkpoints are still saved and the training numbers are those of a normal run of the same seed.
Baselines train on the same dynamic environment with the unmodified COPA learner. Mode B is
DyCon-only, because the baselines keep COPA's encoder.

Output: `results/<TAG>/<method>/seed<seed>/` containing
- `assumptions.txt`, `effective_config.yaml`;
- `metrics.csv` + `tensorboard/` (reward, q_loss, acc/mi/coh losses, grad norm, T_r, val_M1);
- `val_history.csv`, `checkpoints/step_*/` (every 100k steps; DyCon ones also hold `role_names.json`), `best_val/`, `completed.json`;
- `progress.json` (live progress, every iteration) and `live/` (current policy, every 15 s).

### Observation mode B (`--obs-mode B`; default A, unchanged)
- **Cone:** aperture `obs.fov_deg = 120`. The length `obs.fov_range_m: null` means a constant sensed area equal to mode A's disc of radius 0.1 L: A = 1.327 m², length √(2A/θ) (120° → 1.126 m, 90° → 1.300, 60° → 1.592, 30° → 2.252). It is converted with the map side
  (`length / env.L_metres · L_sim`, 0.346 sim units at 120°). No occlusion. `--cone-range` sets an explicit length (until 2026-11-19 the default was a fixed 1.13 m).
- **Heading (flagged assumption):** the velocity direction, held while the speed is at most
  `assumptions.modeB_heading_min_speed` (0.05 sim units/s ≈ 0.16 m/s).
- **Features:** `[R(−θ_i)(p_j − p_i); type; q; age]`, with the mask M_i from the cone.
- **Noise always on:** p_d, σ and the perception delay are the per-episode draws stored in each scenario.
  - `--p-d`, `--sigma` (metres) and `--perception-delay` replace the draws with fixed values.
  - `--fov-noise` is a documented stub (only 0 is accepted).
- **Unchanged:** communication (G_t, radius r_c), the messages, and the mixer's global state and M*.
- **Checkpoints:** every checkpoint stores its mode (`checkpoint_meta.json`). Loading it in the other mode
  fails, and so does `dycon.evaluate --run` with a different `--obs-mode`.
- **Rendering:** GIFs draw each agent's cone, with thin lines to what it perceives.
- **Cone overrides:** `--fov-deg` (default 120) and `--cone-range` / `--fov-range-m` (default: equal area).
- **`--ego`:** the same detections, but positions are expressed in the common global frame using the agent's own pose. The own input also gets its position, heading and the home position.
  - **This assumes a pose known in a common frame.**
  - `--pose-sigma` and `--heading-sigma` are noise stubs.
  - In mode A the flag does nothing.
  - Details: [docs/agent_perception.md §4b](../docs/agent_perception.md).
- **Diagnostic:** `heading_flip_rate`, the share of steps where the heading turns by more than 90°, in training and evaluation.
- **DyCon only for now:** B2/B3 must be trained with the same flags for any mode-B comparison (ablation A6).

### Final evaluation (`dycon.evaluate --run TAG`)
- **What runs:** every seed of `results/TAG` at the same time, one process each.
  - Each seed plays the 1000 stored scenarios of the set (default S5), 145 steps each.
  - Greedy, no updates, no rendering.
  - The default checkpoint is `best_val` (chosen on Val only).
- **Output per seed:** `evals/<set>_<ckpt>_<time>/` with `eval.json`, `episodes.csv`,
  `final_eval_hist.png/.pdf` and `final_eval_metrics.png/.pdf`.
- **Output per launch:** `results/TAG/evals/<set>_<ckpt>_<time>.json`.
- **Also in `results/TAG/dashboard/`:** `<method>_seed<N>/best_policy.gif` (the evaluated policy on the fixed episode S5 #0, rendered after the 1000 scenarios; `--no_gif` skips it) and `final_eval_<set>_<ckpt>_<time>.png` (only the metric tables).
- **Metrics:** reward; defenses succeeded / failed; defense success rate; resources collected; deliveries; and the failed-defence split (`def_fail_unseen`, `def_fail_seen_unchased`, `def_fail_seen_chased`, `defense_success_rate_seen`).
  - Each has mean, std, variance, standard error, median, min, max and the 95 % bootstrap CI.
  - Definitions: [docs/eval_metrics.md](../docs/eval_metrics.md).
- **Shortcuts:**
  - `--list-runs` lists the runs.
  - No `--run` = the last training launch.
  - `--run TAG/dycon/seed1001` evaluates one seed.

### `dycon.evaluate --checkpoint` flags
`--checkpoint DIR --scenario_set NAME... [--episodes N] [--p_loss P --delay D] [--K K --r_c R] [--traces]`.
`--p_loss` / `--delay` give channel stress tests: fixed loss and delay for every scenario.
`--K` / `--r_c` change the rounds or radius at test time.

Output:
- `episodes.csv` (M1–M7 and the `D_*` readout diagnostics per scenario) and `summary.json`:
  mean / std / n per set, plus `roles`, the latent roles matched to behaviour with their purity;
- `events.jsonl` (full event log per episode);
- optionally `traces.jsonl` (per-step reward, roles and disagreement).

### Reconnection of isolated agents (`--reconnect`, default `rule`)

[reconnect.py](reconnect.py). **On by default (user choice); `--reconnect off` gives the brief's nominal
DyCon.**
- **Isolated:** the agent has received no message for more than `tau_iso` = 3 steps. It knows this from
  its own `links` input; no global state is used.

| Option | What it does | Changes |
|---|---|---|
| `rule` (default) | While isolated, Q-values are tilted towards the move that heads to the **home** (static rally point), until a message arrives: `q_a += blend·(max q − min q)·cos(move_a, home − p_i)`, blend 0.5. Same code in training and evaluation (`DyConPolicy.act`). Inactive in mode B (no absolute position) and with K = 0. | execution only |
| `obs` | Extra local input: a ghost-teammate token (last teammate the agent saw, relative position, age, decay 0.9^age, senders heard, silent steps). | network input (needs its own training) |
| `shaping` | Training-only potential-based shaping of the replay reward, `w(γΦ' − Φ)` with Φ = −mean nearest-teammate distance, w = 0.1. Logged reward, Val and M1 use the env reward. | TD target only |
| `off` | Nominal DyCon of the brief. | — |

- **Values:** `assumptions:` → `tau_iso`, `reconnect_blend`, `reconnect_rally_point`,
  `reconnect_ghost_decay`, `reconnect_shaping_weight`.
- **Metrics:** `D_rally_frac` (share of agent-steps steered home) and `D_isolated_frac`, in every evaluation.
- **Test-time switch:** `dycon.evaluate --reconnect off|rule`.

**Comparability:**
- **Old runs:** runs saved before this feature (e.g. T_run1) are replayed with `reconnect = off`, as they
  were trained.
- **New runs:** new runs train with `rule`, so they are a different method from older runs.
- **Baselines:** B2/B3 (and the other COPA baselines) have **no** reconnection. Every DyCon-vs-baseline
  comparison must state the reconnect mode; use `--reconnect off` for the brief's protocol.
- **Evidence:** the isolation diagnosis did *not* show that isolated agents do worse
  ([../docs/diagnosis_isolation.md](../docs/diagnosis_isolation.md)).

### Reading what the agents do: roles and colour targets

DyCon keeps **m = 3 latent roles**: the brief means them as collect, defend and deliver. The colour of
the resource a collector goes for is decided implicitly by the Q-head. Two **read-only** readouts make
both visible ([readout.py](readout.py)). Neither changes the policy, the reward, M1 or the consensus messages.

1. **Target head (learned, diagnostic).**
   - What it is: `g_target(stopgrad([h_i; z_i; c_i]))` → {red, green, blue, none} ([modules/losses.py](modules/losses.py) `TargetHead`).
   - Training: `L_target` = cross-entropy, weight `loss.lambda_t = 0.01` (flagged).
   - Label: built from the replay window, using the colour collected, or most closely approached, in the next 4 steps.
     It is "none" when the agent is delivering or defending.
   - Isolation from the policy:
     - its inputs are detached;
     - its gradients are clipped separately;
     - its weights are initialised with a forked RNG.

     So the gradients and the initialisation of every policy parameter are exactly what they would be
     without it. This is checked in `tests/test_dycon_readout.py`.
   - Messages: it is not sent in messages.
   - Old checkpoints without it still load; their colour readout is then off.
2. **Behavioural readout (rules, positions only).**
   - Committed colour: the colour of the closest free resource within ρ_o that the agent heads towards (cos > 0.5).
   - Behavioural role:
     - deliver = carrying;
     - defend = heading to the invader;
     - collect = has a committed colour.
3. **Role names.**
   - The latent roles have no fixed meaning.
   - They are matched to the behavioural roles by the best permutation (`name_roles`):
     - on Val at every checkpoint (`role_names.json`);
     - over recent training steps for the live GIFs.
   - The match purity is reported (`role_purity` curve).
   - A weak match is shown as `role k (~name)`.
4. **Diagnostics** (every evaluation, never in the reward):
   - `D_target_acc`: head vs behaviour;
   - `D_colour_conflicts` / `_rate`: more collectors on a colour than free resources of it;
   - `D_colour_switch_rate`: head-colour changes, the analogue of M4.
5. **Videos.** `bash scripts/dycon_render.sh --checkpoint DIR --scenario_set val35|S5|Dvar [--index I --count N] [--format gif|mp4]`
   renders stored scenarios with the dashboard drawing.
   - Agents: orange dots.
   - Ring: target colour, dashed when the head disagrees with the behaviour.
   - Line: to the target resource.
   - Tag: the role.
   - Invader: black rhombus.

6. **Roles spread across the team (`L_bal`, default on, `--no_role_balance`).**
   - Problem seen in T_run1: every agent gave itself the same latent role 65–95 % of the time.
     - Nothing in the brief's loss rewards a team for using different roles.
     - `L_MI` alone (−H(role | trajectory)) is minimised by a constant role.
   - Fix: `L_bal = −H(mean_i z_i)` over the active agents of each replay window, weight
     `assumptions.role_balance_lambda = 0.01` ([modules/losses.py](modules/losses.py) `balance_loss`).
     - With `L_MI` it forms the mutual information H(role) − H(role | trajectory).
     - It is soft, so the team can still skew its mix when that pays.
   - Curves: `team_role_entropy`, `balance_loss`, `val_D_role_spread` (0 = collapse, ln 3 ≈ 1.10 = even).
   - Runs saved before it existed load with it off (`load_run_config`).

**Limits.**
- The readouts *explain* behaviour; they do not cause it.
- The colour is **not** part of the consensus: the plan P agrees only on collect / defend / deliver,
  so two collectors can chase the same colour and the plan does not prevent it.
- Colour conflicts are reported as they are.

Offline re-weighting of the reward:

```python
import json
from dycon.metrics import recompute_reward
for line in open('events.jsonl'):
    ep = json.loads(line)
    recompute_reward(ep['events'], {'collect': 10, 'deliver': 2, 'catch': 4, 'breach': -8})
```

## Brief → code

| Brief | Where |
|---|---|
| Env: COPA task, ICCO geometry, reward unchanged | `env/dynamic_env.py` (`DynamicScenario` subclasses `copa/environment/mpe84.Scenario`; `reward()` inherited) |
| Joins / leaves, event every 8–12 steps (training now: fixed team 3–5, user choice; events used in evaluation) | `env/scenario.py` (`sample_scenario`, `_schedule`), applied in `DynamicScenario.post_step` |
| Train vs test characteristics | `env/scenario.py: sample_chars` |
| Graph G_t (r_c), message loss U(0, 0.3), delay {0,1,2} | `comm.py: Channel` (per round, per link); delay in `PlanConsensus.select_inbox` |
| Step 1 Encode (MHA, mask M_i), GRU(h, [e; a_prev; z_prev]) | `modules/encoder.py`, `modules/agent.py` |
| Step 2 `L⁽⁰⁾ = α L^(K,prev) + (1−α) g_θ(e_i, c_j, ψ_j)` | `PlanConsensus.initial_plan` |
| Step 3 K rounds, attention masked by G_t and renormalised over neighbours knowing row j, `ε_loc 1[j=i] f_loc(e_i)` | `PlanConsensus.round` |
| Step 4 `P_i = softmax_row(L/T_r)`, `z_i = P_i[i,:]`; T_r 1.0 → 0.3 | `PlanConsensus.plan`, `config.anneal_T_r` |
| Step 5 `Q = MLP([h; z; c])` | `DyConAgent.q_head` |
| Step 6 monotonic mixing with s_t and M*, training only | `learner.py: DyConLearner._mix` (COPA `Mixer`) |
| ψ_j = W_ψ e_j, in the message (id, c, ψ, L) | `PlanConsensus.W_psi`, `PlanConsensus.message` |
| Join: null row, `h⁰ = φ_w(Σ w_l ψ_l)`; leave: expiry after τ_exp = 3 | `PlanConsensus.round` / `join_hidden` / `expire` |
| L_TD (target net for t+1), L_acc (JS), L_MI (ST-Gumbel, T = 4, η_H = 0.1), L_coh (off W = 4 steps after an event) | `learner.py`, `modules/losses.py` |
| Gradient through all K rounds | everything differentiable; checked in `tests/test_dycon_consensus.py` |
| Observation mode B (FOV 120°, p_d, σ, delay, age) | `env/sensing.py` + mode-B input layers in `modules/encoder.py` |
| M1–M7, event log | `metrics.py`, `evaluate.py` |
| Val / S3 / S4 / S5 / D3→5 / D5→3 / Dvar, stored and hashed | `scenarios/*.json`, `scenarios/MANIFEST.json` |
| Config with every hyperparameter, flagged assumptions | `config/dycon.yaml`, `config.py` |
| Global state must not leak (test) | `modules/agent.py: LOCAL_KEYS`, `tests/test_dycon_leak.py` |

## Assumptions (not fixed by the brief)

All are in `config/dycon.yaml → assumptions:`, each with a one-line comment. They are printed
at the start of every run and saved to `assumptions.txt`. Tune them on Val only. The main ones:

- **Geometry.** `L_sim = 2` (mpe84 arena [-1, 1]²), so ρ_o = 0.2 (COPA's value) and r_c = 0.8 sim units = 2.6 m.
- **Consensus constants.** `eps_loc = 0.5`, `d_psi = 8`, T_r schedule `linear`.
- **Mode B.**
  - Cone 120° × 1.126 m (equal area with mode A's 0.1 L disc, `assumptions.modeB_equal_area_radius_frac`); heading = velocity direction, held at or below 0.05 sim units/s.
  - p_d ∈ [0.7, 1] and σ ∈ [0, 0.05 L], resampled per episode (always on); set these from real-sensor measurements.
  - Tracks live 5 steps.
  - `q` = carrying flag for perceived agents, 1 otherwise.
- **Composition events.**
  - Dvar and the Train/Val distribution pick add or remove 50/50 (forced at the bounds).
  - The leaver is chosen uniformly.
  - A joiner gets the least-recently-freed slot and a uniform position.
- **Row expiry (`relay_age`).** Rows carry an age, relays forward age + 1, and a row is dropped when its age exceeds τ_exp.
  - Without this, rows of departed agents would circulate between relays forever.
  - It costs 1 byte per row, reported as `M7_age_bytes_per_step`. `M7_bytes_per_step` is exactly the formula `4·K·Σ_i(1 + d_c + d_ψ + m·|S_i|)`.
- **Adopted rows.** A row first heard through a relay starts at the weighted average of the received copies. A newcomer's own row at its neighbours starts at null logits, as in the brief.
- **Q-head and L_MI.**
  - The Q-head uses the soft `z_i`.
  - L_MI uses a straight-through Gumbel sample of row i at the window start.
  - The posterior is an MHA encoder + GRU over steps t+1..t+4 of the agent's own observations and actions.
- **Metric definitions.**
  - M3 = connected copies disagreeing on the argmax of a shared row.
  - M6 = steps until the 10-step rolling reward rate returns to its pre-event level; post-event steps only.
- **COPA baselines.**
  - They keep COPA's batch rule (×8/centralized_every).
  - Their M7 is the coach downlink.
- **Inherited from COPA (`inherited_from_copa:`).** update_every = 100, mixer sizes 128, start circle 0.12, centralized_every = 4.

## Implementation notes and limitations

- **Replay windows.** Windows have T + 1 = 5 steps, as in COPA.
  - Each window stores the carried state at its first step (plan copies, ages, caches, h, z_prev, a_prev) and the messages of the 2 previous steps.
  - The learner re-runs all K rounds with gradients inside the window. Gradients do not flow into the stored, detached state before the window.
  - A DyCon window is ~20 kB, so a full buffer (1e5) is ~2 GB in mode A and more in mode B.
- **COPA's GRU state.** Upstream COPA's `Agent.q()` returns the attention features instead of the GRU state, so the baselines' GRU state is not carried between steps. The baselines run unchanged; DyCon carries `h` as the brief specifies.
- **Not implemented here.** ICCO (baseline from the baselines brief) is not in this repository. The baselines and ablation briefs were not available.
- **Speed.** Measured speed on the RTX 5090 container is ~2.5 h for a 5M-step DyCon run, plus ~25 s per Val evaluation (50 checkpoints); the default 7.5M-step run therefore takes about 3.75 h (75 checkpoints).
