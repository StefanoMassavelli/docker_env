# DyCon: commands

Every command below was run as written when this page was made (2026-11-18). Training commands were checked with `--dry_run`, plus one short real run. Evaluation, dashboard and aggregation commands were checked on a scratch run.

**Where to run.**
- **Inside the container** (`copa_lab_rtx50`): from `/root/marl-copa`.
- **From the host:** from `src/marl-copa`. Every `scripts/*.sh` wrapper below then runs the command inside the container for you.

**Placeholders** are in `<angle brackets>`. Each command has one concrete example.

**Since the 2026-12-17 reorganisation** results are no longer in `results/<TAG>/`: see "Layout and commands after the 2026-12-17 reorganisation" near the end of this page.

The same list is printed at the end of `--help` of every entry point (`python3 -B -m dycon.train --help`, `dycon.run_seeds`, `dycon.evaluate`, `dycon.final_eval`, `dycon.eval_dashboard`, `dycon.aggregate_final_eval`, `dycon.launch_dashboards`, `dycon.dashboard`).

| # | What | Wrapper | Entry point |
|---|---|---|---|
| 1–3 | Training (all seeds in parallel) | `scripts/dycon_train.sh` | `python3 -B -m dycon.run_seeds` (one run: `dycon.train`) |
| 12 | Old DyCon training (no plan losses / ratios / psi read) | `scripts/dycon_train_old.sh` | `dycon.run_seeds ... --legacy` |
| 13 | Old training + invader report in ψ, read by the Q-head | `scripts/dycon_train_OPM.sh` | `dycon.run_seeds ... --legacy --invader-psi` |
| 4 | Training dashboard + TensorBoard | `scripts/dashboard.sh` | `python3 -B -m dycon.launch_dashboards` |
| 5 | Final evaluation | `scripts/final_eval.sh` | `python3 -B -m dycon.evaluate` (`--run`) = `dycon.final_eval` |
| 6 | Final dashboard (evaluation metrics only) | `scripts/eval_dashboard.sh` | `python3 -B -m dycon.eval_dashboard` |
| 7 | Aggregation over seeds | `scripts/aggregate_final_eval.sh` | `python3 -B -m dycon.aggregate_final_eval` |
| 8 | Periodic evaluation (plateau test) | `scripts/periodic_eval.sh` | `python3 -B -m dycon.periodic_eval` (during training: `--eval-every`) |
| 10 | Train-only runs (no Val, no GIFs) | `scripts/dycon_train.sh --train-only`, `scripts/dashboard.sh --train-only` | `dycon.run_seeds` / `dycon.launch_dashboards` |
| 11 | Policy GIF of a run (also mid-training) | `scripts/policy_gif.sh` | `python3 -B -m dycon.render --run` |
| 9 | Plan losses: drift of a run / diagnostic of checkpoints | `scripts/plan_ratios.sh`, `scripts/diagnose_plan.sh` | `python3 -B -m dycon.plan_ratios`, `python3 -B -m dycon.diagnose_plan` |

---

## 1. Training, mode A
```bash
bash scripts/dycon_train.sh --tag <TAG> [--seeds <SEED> ...] [--total_steps <N>] [--strategy_matrix]
# example: the default 5 seeds (1001 1003 1005 1007 1009, all at once), 7.5M steps, strategy matrix recorded at every checkpoint
bash scripts/dycon_train.sh --tag A_run1 --strategy_matrix
```
- `--tag` is required and must be new; results go to `results/<TAG>/`.
- Seeds default to the config's (1001 1003 1005 1007 1009 since 2026-11-25), at most `assumptions.max_parallel_runs` (5) at a time (`--max_parallel N`). Steps default to 7,500,000 (`--total_steps` or `--total-steps`; the brief's value was 5,000,000). Epsilon / T_r end at the last step unless `--freeze-schedules-at` is given.
- `--dry_run` prints the commands without training.
- **Observation radius** `--obs-radius <FRAC|inf>`: a fraction of L (default 0.1 = 0.65 m); `inf` = no masking, every entity visible. It applies to every method (`--methods dycon copa aqmix`). `aqmix_full` always sees everything, so the radius has no effect on it. The training log, `assumptions.txt`, the dashboards and the frames show the setting (`A rho=0.5L (3.25 m)`, `A rho=inf (no masking)`).
- **Note:** a radius of 1.0 L does not cover the arena corners (the diagonal is about 1.41 L).

## 2. Training, mode B (egocentric cone)
```bash
bash scripts/dycon_train.sh --tag <TAG> --obs-mode B [--fov-deg <DEG>] [--fov-range-m <M>] [--seeds <SEED> ...] [--total_steps <N>]
# example: 120 deg cone, 1.5 m long, one seed, 1M steps
bash scripts/dycon_train.sh --tag B_run1 --obs-mode B --fov-deg 120 --fov-range-m 1.5 --seeds 1001 --total_steps 1000000
```
- **Defaults:**
  - `--fov-deg 120`.
  - The cone length follows from a **constant sensed area**: the area of the mode A disc of radius 0.1 L, A = π·0.65² = 1.327 m².
    - The length is computed as √(2A/θ): 120° → 1.126 m, 90° → 1.300 m, 60° → 1.592 m, 30° → 2.252 m.
    - It is logged at the start of the run.
  - `--cone-range <M>` (alias `--fov-range-m`) sets the length explicitly.
- Until 2026-11-19 the default length was a fixed 1.13 m. Existing runs keep their saved length.
- The sensor noise (p_d, σ, perception delay) is always on in mode B.

## 3. Training, mode B + global coordinates (`--ego`)
```bash
bash scripts/dycon_train.sh --tag <TAG> --obs-mode B --ego [--fov-deg <DEG>] [--fov-range-m <M>] [--seeds <SEED> ...] [--total_steps <N>]
# example
bash scripts/dycon_train.sh --tag Bego_run1 --obs-mode B --ego --fov-deg 120 --fov-range-m 1.5 --seeds 1001 --total_steps 1000000
```
- `--ego` assumes each robot knows its own pose in a common frame (see `docs/agent_perception.md` §4b).
- Optional pose-noise stubs: `--pose-sigma <M>` and `--heading-sigma <DEG>`.
- In mode A, `--ego` does nothing.
- **Baselines B2/B3** must use the same mode-B flags for any comparison. Mode B is not implemented for them yet, and the command refuses it.

## 4. Training dashboard + TensorBoard (one command)
```bash
bash scripts/dashboard.sh [--run <TAG>] [--port <PORT>] [--tb_port <PORT>]
# example: http://localhost:8088 (dashboard, strategy page at /strategy) and http://localhost:6006 (TensorBoard)
bash scripts/dashboard.sh --run A_run1
```
`--run` takes a launch tag (`TAG/<method>/seed<N>` shows that run's launch). Without `--run`, it follows the newest launch, ended or not, skipping `--train-only` launches (they have their own page, see §10). Ctrl+C stops both.
- **Save… button** (header): a panel to pick seeds (checkboxes, All / None) and strategy-matrix steps (multi-select, All / None), then Save. Files go to `results/<TAG>/exports/<date_time>/`, nothing is downloaded; the page shows the folder when done (a few seconds per GIF, in a separate low-priority process):
  - `reward_mean_std.csv` / `.png`: training reward, mean ± std over all seeds of the launch (one curve per method);
  - per selected seed: `policy_first_<method>_seed<N>_step<S>.gif` (earliest checkpoint) and `policy_best_..._step<S>.gif` (best_val; `policy_last` for a train-only run), dashboard style, on the strategy test scene (val35 #`assumptions.strategy_scenario`);
  - per selected seed and step: `strategy_<method>_seed<N>_step<S>.png` (role over time, D_t, letter matrix at 6 steps) and `.csv` (every held plan entry);
  - `manifest.json` (selection, files, skipped items such as a step not recorded for a seed).
- **GIFs of COPA / A-QMIX / A-QMIX-full** show no radio links (they do not use the radio); DyCon GIFs still do.

## 5. Final evaluation of a chosen run
Each seed plays 1000 stored scenarios of 145 steps. All seeds of a run are evaluated at the same time.

```bash
# list the runs that can be evaluated (id, method, seed, mode, steps, start, status, best Val)
bash scripts/final_eval.sh --list-runs

# one run (= one training launch, all its seeds), choosing checkpoint and set
bash scripts/final_eval.sh --run <TAG> [--ckpt best|last|<STEP>] [--set S5|S3|S4|D3to5|D5to3|Dvar]
bash scripts/final_eval.sh --run A_run1 --ckpt best --set S5

# one seed of a run (id from --list-runs)
bash scripts/final_eval.sh --run <TAG>/dycon/seed<SEED>
bash scripts/final_eval.sh --run A_run1/dycon/seed1001

# several runs, one after the other
bash scripts/final_eval.sh --run <TAG1> <TAG2> ...
bash scripts/final_eval.sh --run A_run1 B_run1 Bego_run1
```
- **Checkpoint:** `best` (the default) is the Val-selected checkpoint. Use `last` for the newest, or give a step number.
- **Set:** the default is `S5`. Write the event sets as `D3to5` / `D5to3`. Their aliases `"D3->5"` / `"D5->3"` must be **quoted** in a shell, because an unquoted `>` redirects the output.
- **No `--run`:** evaluates the last training.
- **Output:** `results/<TAG>/<method>/seed<N>/evals/<set>_<ckpt>_<time>/` (`eval.json`, `episodes.csv`, histograms), plus `results/<TAG>/evals/<set>_<ckpt>_<time>.json`.
- **Also in `results/<TAG>/dashboard/`** (only written by the final evaluation):
  - `<method>_seed<N>/best_policy.gif`: the evaluated policy (best_val), greedy, on the fixed episode S5 #0 (145 steps). It is the same episode for every seed and run, and it is replaced at each evaluation. Other checkpoints write `policy_last.gif` / `policy_step<N>.gif`. `--no_gif` skips it (a few seconds per seed).
  - `final_eval_<set>_<ckpt>_<time>.png`: one image with only the metric tables. Per seed mean ± std plus the over-seeds row, then the per-seed 95 % CI.
- **Metric definitions:** `docs/eval_metrics.md`.

## 6. Final dashboard (evaluation metrics only)
```bash
bash scripts/eval_dashboard.sh [--run <TAG> ...] [--port <PORT>] [--logdir <DIR>]
# example: every evaluation, http://localhost:8090 (next free port if busy)
bash scripts/eval_dashboard.sh
# example: only one run (or several; a seed id like T_run3/dycon/seed1001 also works)
bash scripts/eval_dashboard.sh --run T_run3
```
- `--run` takes the ids from `bash scripts/final_eval.sh --list-runs`. All shown evaluations are pre-selected. A run with no final evaluation is refused, and the evaluated runs are listed.
- **Comparison chart:** box plots of the chosen metric, per run (all scenarios of its seeds pooled) or per seed (`Box plots` selector). Mean ± std over seeds is in the bold rows of the table. Each evaluation card shows a box plot of every metric over the scenarios, in place of the old histograms (the PNG histograms are still written next to `eval.json`).
- **Box plots (Tukey):** the box spans Q1 to Q3, the white line is the median and ◆ is the mean. Whiskers reach the furthest value within 1.5 IQR of the box; dots are values beyond. The success rate skips scenarios without invaders.
It reads the `eval.json` files only, starts no TensorBoard and needs no training run.
- **Save button** (next to `Box plots`): writes the current selection to `results/exports/eval_<date_time>/`: `boxplot_<metric>.png` for every metric (same Tukey boxes, per run or per seed as selected), `table.csv` + `table.png` (the comparison table) and `manifest.json`. The page shows the folder.

## 7. Aggregation over seeds
```bash
bash scripts/aggregate_final_eval.sh [--set <SET>] [--ckpt best|last|step<STEP>] [--tags <TAG> ...] [--mode A|B]
# example
bash scripts/aggregate_final_eval.sh --set S5 --ckpt best
```
- **One row per launch and method:** mean ± std over its seeds of the per-seed means, for each metric.
- **Output:** `results/aggregate_final_eval_<set>_<ckpt>.json` / `.csv`.

## 8. Periodic evaluation (plateau test)
```bash
# during training: every N steps, final-eval procedure on the first 200 S5 scenarios (same ones every time)
bash scripts/dycon_train.sh --tag <TAG> --seeds <SEED> --total-steps <N> --freeze-schedules-at <S> --eval-every <N> --checkpoint-every <N>
# example: 10M steps, schedules frozen at 5M, an evaluation every 250k, a checkpoint every 500k
bash scripts/dycon_train.sh --tag T_10M_s1003 --seeds 1003 --total-steps 10000000 --freeze-schedules-at 5000000 --eval-every 250000 --checkpoint-every 500000

# afterwards, on the saved checkpoints of any run (all seeds at the same time)
bash scripts/periodic_eval.sh --run <TAG>[/<method>/seed<SEED>] [--every <N>] [--episodes 200] [--set S5] [--redo]
bash scripts/periodic_eval.sh --run T_run3 --every 500000
```
- **What is evaluated:**
  - The same procedure as `final_eval.sh` (greedy, stored scenarios, same metrics), with mean, std, standard error and 95 % CI.
  - Only the first 200 scenarios of S5 are used (`assumptions.periodic_eval_set` / `periodic_eval_n`).
  - It is monitoring only and never selects a checkpoint: best_val still comes from Val.
- **`--freeze-schedules-at S`:**
  - Epsilon, T_r and the loss warm-up reach their final values at S and then stay frozen, so the run up to S is the same as an S-step run.
  - There is no learning-rate schedule (RMSprop with a constant 3e-4).
- **Output:**
  - `results/<TAG>/<method>/seed<N>/periodic_eval/step_XXXXXXXXX/eval.json`, plus `periodic_eval.csv` (mean / se per step and metric).
  - TensorBoard / `metrics.csv` tags `periodic_<metric>` and `periodic_<metric>_se`.
- **Training dashboard:** a "Periodic evaluation" card appears only for runs that have these results.
  - One panel per metric, with a box plot over the 200 scenarios at each evaluation point and a dashed line at the freeze step.
  - Each panel also shows the slope of the means after the freeze per 1M steps ± its SE, which tells you whether the metric is still rising.

## 9. Role complementarity options (DyCon only; plan losses v2: ON by default 2026-11-21 to 11-24, OFF by default since 2026-11-25)
```bash
bash scripts/dycon_train.sh --tag <TAG> [--acc-margin <D>] [--div-form sharp|hinge] [--lambda-div <L> --div-tau <T> --div-temp <T>] \
    [--lambda-cap <L> --cap-max-frac <F>] [--lambda-ent <L>] [--div-gate none|invader] [--div-warmup-frac <F>] \
    [--coh-reset-on-events | --no-coh-reset-on-events] [--agent-id-embed] [--no-q-read-psi]
# defaults since 2026-11-25 (v2): L_div / L_cap OFF (the ablation's best arm, tr_A_abl_noplan)
bash scripts/dycon_train.sh --tag T_v2
# preset div+cap (the 2026-11-21..24 default): sharp L_div + L_cap with the calibrated weights of mode A (mode B: 0.10 / 0.029)
bash scripts/dycon_train.sh --tag T_divcap --lambda-div 0.087 --lambda-cap 0.024
# preset div: L_div only
bash scripts/dycon_train.sh --tag T_div --lambda-div 0.087
# preset off: the plain brief losses (Q-head psi read still on; add --no-q-read-psi for the exact pre-2026-11-21 DyCon)
bash scripts/dycon_train.sh --tag T_off --lambda-div 0 --lambda-cap 0 --lambda-ent 0 --div-gate none --no-coh-reset-on-events
```
| Flag | Default | Effect |
|---|---|---|
| `--acc-margin δ` | 0 | L_acc = mean max(0, JS(P_i[j] ‖ P_k[j]) − δ): copies mostly equal, not identical |
| `--div-form sharp\|hinge` | sharp | sharp: L_div / L_cap on straight-through one-hot rows R (argmax in the forward pass, softmax gradient in the backward pass), so a flat row cannot evade them. hinge = v1 (R = P, soft rows; uniform rows are free at τ = 1/m) |
| `--lambda-div λ` / `--div-tau τ` | 0 (off since 2026-11-25; calibrated A 0.087, B 0.10) / 0 (sharp), 1/m (hinge) | L_div = mean over own copy, rows j ≠ l, of max(0, ⟨R[j], R[l]⟩ − τ): different agents, different roles. `0` = off |
| `--div-temp T` | none (= T_r) | sharp only: the backward pass goes through softmax(L / T) instead of softmax(L / T_r) (same forward value) |
| `--lambda-cap λ` / `--cap-max-frac f` | 0 (off since 2026-11-25; calibrated A 0.024, B 0.029) / 0.5 | L_cap = Σ_r max(0, s_r − ⌈f·n⌉)², s_r = Σ_j R[j, r]: no latent role may hold more than ⌈f·n⌉ agents (same bound for every role; no minimum). `0` = off |
| `--lambda-ent λ` | 0 (off) | L_ent = mean row entropy H(P[j]) / ln m of the held rows (gated, warmed up): against uniform plans |
| `--div-gate none\|invader` | invader | invader = L_div / L_cap / L_ent only at steps with an active invader (global state, loss only); none = every step |
| `--div-warmup-frac f` | 0.25 | the weights ramp up from 0 over the first f of the TOTAL steps (default run: until 1.875M) |
| `--coh-reset-on-events` / `--no-coh-reset-on-events` | on | L_coh = 0 for an agent at the step it picks up or delivers a resource |
| `--agent-id-embed` | off | learned slot-id embedding added to the proposal head (g_theta, f_loc) |
| `--q-read-psi` / `--no-q-read-psi` | on | the Q-head also reads the (c, ψ) of the messages received this step: attention from h_i over the heard senders (any round, radio loss and delay applied), added to the Q-head's first layer. Without it a teammate's ψ reaches actions only through the plan. Nothing new is sent (M7 unchanged); no memory (not fed to the GRU); context size `assumptions.q_read_dim` (32). `--no-q-read-psi` = the brief Q-head exactly; runs saved before 2026-11-21 are reloaded without it |
- **Default weights ("auto"):** one per observation mode, calibrated on the first 100k steps (before any collapse): λ_div·L_div ≈ 7.5 % of |L_TD|, λ_cap·L_cap ≈ half of that, λ_ent·L_ent ≈ 4 % (used with `lambda_ent: null`).
  - Mode B uses the B values with or without `--ego`. An explicit flag overrides them.
  - Values and measured magnitudes: `assumptions.lambda_div_A` / `_B`, `lambda_cap_A` / `_B`, `lambda_ent_A` / `_B` in `dycon/config/dycon.yaml`, and the CHANGELOG.
- **Always logged:**
  - `div_loss`, `cap_loss`, `ent_loss` (gated like the loss) and `plan_entropy_frac` (mean row entropy / ln m, ungated);
  - `div_frac_td`, `cap_frac_td`, `ent_frac_td` (λ_eff·L / |L_TD|) and, every `assumptions.grad_frac_every` updates, `*_grad_frac_td` (gradient-norm ratio to L_TD on the plan head; measured on the update's batch with one extra forward pass per term, about 3 % extra training time, no effect on the training numbers). For a term that is off, the would-be ratio at its calibrated weight;
  - `M3_conflict_rate`, `same_role_frac`, `role_overlap`, `role_mass_r0..r2` and the effective `lambda_div` / `lambda_cap` / `lambda_ent` (warm-up included). Also `acc_js` (raw JS) when a margin is set.
- **Where:** `metrics.csv` / TensorBoard and the training dashboard's metric selector. The run log (`results/<TAG>/logs/<method>-seed<N>.log`) also shows the losses every 10 iterations.
- **Plan guard** (warnings only, no effect on training):
  - a warning when `plan_entropy_frac` stays above 0.9 for more than 100k steps after the end of the warm-up, the case for `--lambda-ent` (plans start uniform: with no plan loss they stay above 0.9 until ~1M steps in mode A, ~2M in B+ego, so earlier steps are not counted);
  - after the warm-up, `div_above_1pct` is logged, with a warning when λ_div·L_div falls below 1 % of |L_TD|;
  - a drift table (value and gradient ratios, `DRIFT` outside 1–30 % of |L_TD|) printed at 1M steps and at the end.
- **Drift of any run, also mid-training:** `bash scripts/plan_ratios.sh --run TAG[/dycon/seedN] [--at 1000000 last]`.
- **Plan diagnostic of trained checkpoints:** `bash scripts/diagnose_plan.sh --runs TAG [--steps 5000000 last] [--episodes 64]`. It reports plan-row entropy, same dominant role, failed-defence split and L_MI; no training.
- **Baselines:** they never use these losses; a flag given explicitly on the command line prints a notice.

## 10. Train-only runs (speed: no Val, no GIFs)
```bash
bash scripts/dycon_train.sh --tag <TAG> --train-only [any other training flag]
# example: three seeds, nothing but training
bash scripts/dycon_train.sh --tag T_fast1 --train-only --seeds 1001 1003 1005

# every train-only launch on one page: one reward chart per launch, stacked (no TensorBoard, no GIF rendering)
bash scripts/dashboard.sh --train-only            # http://localhost:8088/train_only

# evaluate: there is no best_val (no Val), so use the latest checkpoint
bash scripts/final_eval.sh --run T_fast1 --ckpt last
```
- **What is switched off:**
  - the background Val process (200 val35 episodes at every checkpoint), with `val_history.csv`, `best_val/` and the strategy matrix;
  - the `live/` policy snapshots, so the dashboard renders no GIFs for these runs.
- **What stays:**
  - checkpoints every `--checkpoint-every` steps (default 100k);
  - `metrics.csv`, TensorBoard and the progress bars;
  - `--eval-every`, if given (its worker then runs the periodic jobs only).
  - The training itself is identical to a normal run of the same seed (Val never touched its random numbers).
- **Terminal:** every run's bar shows its CPU use (trainer + 8 environment workers, in % of one core), and a `CPU` line shows the machine use and the cores this launch takes.
- **Dashboard:**
  - the main page does not follow train-only launches and links to the `/train_only` page instead ("Train-only runs (N)");
  - that page lists every train-only launch of `results/`, running ones first.
- **Speed:** Val never paused training, so a single run gains little. The gain comes when several runs share the CPU.

## 11. Policy GIF of a run (also while it trains)
```bash
bash scripts/policy_gif.sh --run <TAG>[/<method>/seed<SEED>] [--ckpt best|last|<STEP>] [--set S5] [--index 0] [--count 1] [--format gif|mp4]
# example: the best policy of every seed of a launch, on the final-eval GIF episode (S5 #0)
bash scripts/policy_gif.sh --run T_run_10M
```
- **`--ckpt best` (default):** the checkpoint chosen on Val so far. Its `checkpoints/step_<N>/` copy is used, so it is safe while training replaces `best_val/`.
  - A run without a best checkpoint uses its latest checkpoint and says so. That is a `--train-only` run, or a run before its first Val result.
- **Other `--ckpt` values:** `last` = the latest complete checkpoint; a step number = that checkpoint.
- **Output:** `results/<TAG>/dashboard/<method>_seed<N>/policy_<best|last|stepN>_step<N>_<set>_<id>.gif` (+ `render.json`).
- It runs on the CPU at low priority, so running trainings are not slowed down. It is visual only and never selects anything.

## 12. Old DyCon training (`scripts/dycon_train_old.sh`)
```bash
bash scripts/dycon_train_old.sh --tag <TAG> [any dycon_train.sh flag except the plan options]
# examples: mode A and mode B + ego, three seeds, 7.5M steps (default), strategy matrix
bash scripts/dycon_train_old.sh --tag A_old --strategy_matrix
bash scripts/dycon_train_old.sh --tag Bego_old --obs-mode B --ego --strategy_matrix
```
- It is `dycon_train.sh` + `--legacy` (`training.legacy`): no plan losses (L_div / L_cap / L_ent), no invader gate, no coherence reset, no psi read; and none of their computations (plan terms, role statistics, gradient ratios, plan guard / drift tables are skipped, not weighted 0). The trained weights equal a current run with all those options off (tested).
- Kept from the current defaults: 7,500,000 steps and the 1.13 m mode-B cone; `--obs-radius`, `--fov-range-m`, `--total_steps` etc. work as usual.
- A plan option given with it (`--lambda-div 0.1`, `--div-gate invader`, `--q-read-psi`, `--coh-reset-on-events`, `--acc-margin`, `--agent-id-embed`) is refused.
- Measured 2026-11-22 (mode A, 3 seeds, train-only, iterations 10-50): 2.01 s/iteration vs 2.16 with the current code (-7 %), first iteration after 21 s vs 63 s, about 6.1 GB vs 7.0 GB of RAM (PSS), same CPU (~3.6 cores) and GPU memory (~5 GB).

## 13. Old training + invader in ψ (`scripts/dycon_train_OPM.sh`)
```bash
bash scripts/dycon_train_OPM.sh --tag <TAG> [any dycon_train_old.sh flag]
# examples: mode A and mode B + ego (mode B needs --ego), three seeds, 7.5M steps, strategy matrix
bash scripts/dycon_train_OPM.sh --tag A_OPM --strategy_matrix
bash scripts/dycon_train_OPM.sh --tag Bego_OPM --obs-mode B --ego --strategy_matrix
```
- It is `dycon_train_old.sh` (`--legacy`) + `--invader-psi` (`model.invader_psi`, any DyCon training can use the flag).
- **What is sent:** ψ_i = [W_psi e_i (8 numbers); invader report (seen, x, y, age / `assumptions.invader_age_scale`)].
  - The report is the agent's own sighting (mode A: its mask and the invader entry, global sim units; mode B + ego: its invader track, global p / L, with the track age).
  - Otherwise it is the freshest report received directly in this step's rounds. It is relayed round by round, so it crosses up to K hops, and its age grows with the message delay.
  - There is no memory across steps: each step starts again from the own sighting.
- **Who reads it:**
  - the Q-head, through a bias-free term W_inv [seen; invader position − own position; age], so an agent without a report has the old Q-head input;
  - the plan consensus, because ψ enters g_theta, the attention keys and phi_w.
- M7 counts the 4 extra numbers. Mode B without `--ego` is refused (no common frame). `--no-invader-psi` gives exactly `dycon_train_old.sh`.
- **Logged:** `inv_report_frac`, the share of active agents holding a report in the replayed windows (metrics.csv / TensorBoard; `inv` in the log line).
- Saved runs without the key reload with it off.

---

## Diagnostic ladder (mode B, commands only)
Same seed and 1M steps for each rung, each also with `--ego`. Evaluate every rung on S5, then compare reward, deliveries, invaders caught (defenses succeeded) and invaders reaching the centre (defenses failed).

```bash
# (a) 360 deg, 0.65 m  (omnidirectional, about COPA's radius)
bash scripts/dycon_train.sh --tag ladder_a     --obs-mode B --fov-deg 360 --fov-range-m 0.65 --seeds 1001 --total_steps 1000000 --strategy_matrix
bash scripts/dycon_train.sh --tag ladder_a_ego --obs-mode B --fov-deg 360 --fov-range-m 0.65 --seeds 1001 --total_steps 1000000 --strategy_matrix --ego
# (b) 360 deg, 1.5 m
bash scripts/dycon_train.sh --tag ladder_b     --obs-mode B --fov-deg 360 --fov-range-m 1.5  --seeds 1001 --total_steps 1000000 --strategy_matrix
bash scripts/dycon_train.sh --tag ladder_b_ego --obs-mode B --fov-deg 360 --fov-range-m 1.5  --seeds 1001 --total_steps 1000000 --strategy_matrix --ego
# (c) 120 deg, 1.5 m  (written explicitly: the mode-B default length is the equal-area 1.126 m)
bash scripts/dycon_train.sh --tag ladder_c     --obs-mode B --fov-deg 120 --fov-range-m 1.5  --seeds 1001 --total_steps 1000000 --strategy_matrix
bash scripts/dycon_train.sh --tag ladder_c_ego --obs-mode B --fov-deg 120 --fov-range-m 1.5  --seeds 1001 --total_steps 1000000 --strategy_matrix --ego

# evaluate all six on S5 (one after the other)
bash scripts/final_eval.sh --run ladder_a ladder_a_ego ladder_b ladder_b_ego ladder_c ladder_c_ego --set S5

# compare: one row per rung ...
bash scripts/aggregate_final_eval.sh --set S5 --tags ladder_a ladder_a_ego ladder_b ladder_b_ego ladder_c ladder_c_ego
# ... or side by side, with box plots
bash scripts/eval_dashboard.sh --run ladder_a ladder_a_ego ladder_b ladder_b_ego ladder_c ladder_c_ego
```
- The six trainings can also run at the same time: start each in its own terminal. Each launch uses all the GPU it gets, so they slow each other down.
- Mode-B checkpoints remember their cone. Each rung is evaluated with its own `--fov-deg` / `--fov-range-m` / `--ego` automatically, and loading a checkpoint with different settings is refused.

## Campaign 2026-12-11: auxQ, DyCon_Mag1, DyCon_Umbra1, final comparison folder
*DyCon_Umbra1 failed and its package was deleted on 2026-12-16 (`docs/UMBRA_IMPLEMENTATION.md` §17); its commands are removed below.*
Each chain trains one 6-seed arm under the shared training lock `results_v4/.train.lock`: one launch trains at a time, 3 seeds in parallel. It then evaluates on S5, removes 1 outlier and writes tier lists. `CHAIN_DRY=1` prints the commands. Generic runner: `scripts/chain_arm.sh`.
*Its chain scripts were removed on 2026-12-18 (user: only the running campaign's chains are kept; see the git history).*
*The lines below are kept as the record; every line tagged "(historical" names a file that no longer exists.*
```bash
docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_auxq.sh          # results_v4/auxq_compare_S5.txt (historical; script removed 2026-12-18)
docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon_mag1/scripts/chain_mag1.sh       # results_mag1/mag1_compare_S5.txt (historical; script removed 2026-12-18)
docker exec -d -w /root/marl-copa copa_lab_rtx50 bash scripts/chain_final.sh                 # waits for the three, then the folder below (historical; script removed 2026-12-18)
```
- **One Mag1 seed by hand:** (archived/removed 2026-12-17)
  - `python3 -B -m dycon_mag1.train --tag T --seed 1001` (archived/removed 2026-12-17)
  - `final_eval`, `evaluate` and `periodic_eval` work as for `dycon5`. (archived/removed 2026-12-17)
- **Final comparison folder:** `python3 -B -m dycon4.final_report [--out r_evals/NAME] [--no-new]` writes `r_evals/final_compare_<date>/`: box plots, tables, `FINDINGS.txt` (sorted by p-value) and the workflow PNGs.
- **Workflow diagrams (host):** `python3 docs/figures/make_workflows.py` writes `docs/figures/workflow_{dycon4,dycon5,mag1,umbra1}.png` (headless Chrome).
- **Tests:**
  - `python3 -B -m unittest discover -s dycon_mag1/tests -t .` (archived/removed 2026-12-17)

## DyCon v4.2 latent (2026-12-12): tests, chain with the 3-seed gate, strategy matrix (archived/removed 2026-12-17)
*v4.2 latent is archived with v5 (`archive/v5/`); `v42.jobs: latent` is refused (`dycon42/agent.py:435-436`). The lines below are the record.*

Inside the container, from `/root/marl-copa`:

```bash
python3 -B -m unittest discover -s dycon42/tests -t .                       # 16 tests (fusion, rounds, matrix, smoke)
CHAIN_DRY=1 bash dycon42/scripts/chain_v42_latent.sh                                # print the chain's commands (historical; script moved to archive/v5/ 2026-12-18)
python3 -B -m dycon42.homogeneity --root results_v42 --tag tr_A_v42_latent --seeds 1001 1003 1005 --gate 0.25   # the gate alone (archived/removed 2026-12-17)
python3 -B -m dycon42.homogeneity --root results_v42 --tag tr_A_v42_latent --compare --out results_v42/v42_latent_homogeneity.txt   # (archived/removed 2026-12-17)
```

- **Chain:** started on the host with `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon42/scripts/chain_v42_latent.sh`. (historical; script moved to archive/v5/ 2026-12-18)
- **Chain:** `archive/v5/chain_v42_latent.sh` (archived 2026-12-18 with v5).
  - It waits for the end of the 2026-12-11 campaign (`results_v4/.final_ready`), then trains `tr_A_v42_latent`: 12 seeds, 3 at a time.
  - When seeds 1001, 1003 and 1005 have finished it measures problem 3. If their mean same-target pairs are above 0.25 it
    kills the training ("GATE FAILED", "TRAINING KILLED"); otherwise it goes on ("GATE PASSED").
  - Log: `results_v42/chain_v42_latent.log`. Tables: `results_v42/v42_latent_compare_S5.txt`, `results_v42/v42_latent_homogeneity.txt`,
    `results_v42/gate_3seeds.txt`. It fills section 8 of `docs/DYCON42_FEASIBILITY.md`.
- **Commit 3:** on the host, `scripts/host_v42_latent_commit.sh` waits for `results_v42/.v42_latent_ready`, then commits and pushes. (historical; script removed 2026-12-18)
  Log: `results_v42/v42_latent_commit.log`.
- **Strategy matrix:** recorded at every checkpoint. Use the dashboard page `/strategy`, then "Matrix (DyCon v4.2 latent)":
  after the rounds / round 0 / both. GIF: "Export GIF", or `dycon.strategy.export_gif` on a `strategy/step_*.npz`.
- **Fixed rounds instead of dynamic:** `--config` a copy of `dycon42/config/v42_latent.yaml` with `v42: {fixed_rounds: true}` and (historical; the line as written before 2026-12-17, continued below)
- **Fixed rounds instead of dynamic** (archived/removed 2026-12-17): `--config` a copy of `dycon42/config/v42_latent.yaml` (now `archive/v5/v42_latent.yaml`) with `v42: {fixed_rounds: true}` and
  `consensus: {K: 3}`.

## DyCon v4.2 and Mag1 12 seeds (2026-12-14)
Inside the container, from `/root/marl-copa`. Both chains train under the shared lock `results_v4/.train.lock` (one
launch at a time, 3 seeds in parallel); start them from the host with `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash ...`.

| Command | What it does |
|---|---|
| `bash dycon_mag1/scripts/chain_mag1_12.sh` (historical; script removed 2026-12-18) | Mag1 seeds 1013-1023 -> `+mag1A` (12 seeds), evals, 2 outliers, `results_mag1/mag1_12_compare_S5.txt` |
| `bash dycon42/scripts/chain_v42_K6.sh` (historical; script removed 2026-12-18) | historical: v4.2 with dynamic rounds (cap 6); aborted by the RAM incident (`results_v42/_aborted_tr_A_v42_K6_20261214`). Use the commands of "DyCon v4.2 (2026-12-15)" below |
| `python3 -B -m unittest dycon42.tests.test_v42` | v4.2 tests |
| `python3 -B r_evals/v5fl_plan_vs_behaviour_20261214/plan_follow.py` | does the agent go where its plan points (v4 vs v5 FL) | (historical; the row as written before 2026-12-17)
| `python3 -B r_evals/v5fl_plan_vs_behaviour_20261214/pairs.py PKG LABEL RUN_DIR` | same-target pairs split by target kind | (historical; the row as written before 2026-12-17)
| `python3 -B r_evals/mag1_plan_20261214/mag1_plan.py` | Mag1's plan diversification | (historical; the row as written before 2026-12-17)
| `python3 -B r_evals/v5fl_plan_vs_behaviour_20261214/plan_follow.py` (archived/removed 2026-12-17; after the reorganisation `archive/v5/data/v5fl_plan_vs_behaviour_20261214/plan_follow.py`) | does the agent go where its plan points (v4 vs v5 FL) |
| `python3 -B r_evals/v5fl_plan_vs_behaviour_20261214/pairs.py PKG LABEL RUN_DIR` (archived/removed 2026-12-17; after the reorganisation `archive/v5/data/v5fl_plan_vs_behaviour_20261214/pairs.py`) | same-target pairs split by target kind |
| `python3 -B r_evals/mag1_plan_20261214/mag1_plan.py` (archived/removed 2026-12-17; after the reorganisation `archive/mag/data/mag1_plan_20261214/mag1_plan.py`) | Mag1's plan diversification |

## Magnet2, v4.2 latent memory fix, RAM guard (2026-12-14)
```
# host: RAM guard (kills everything above 55 GiB since 2026-12-15, was 50; stop with: touch r_evals/ram_20261214/guard.stop)
nohup setsid bash scripts/host_ram_guard.sh > /dev/null 2>&1 &
# host: RAM / speed probe of one training (10 min)   (historical; script removed 2026-12-18)
bash scripts/ram_probe.sh dycon_mag2 dycon_mag2/config/mag2.yaml 600 mag2   # (historical; script removed 2026-12-18)
# container: tests
python3 -B -m unittest discover -s dycon_mag2/tests -t .   # (archived/removed 2026-12-17)
python3 -B -m unittest discover -s dycon42/tests -t .
# container: the sequence (Magnet2 -> report; v42 3 rounds -> paired decision)   (historical; script removed 2026-12-18)
PAR_MAG2=3 PAR_V42=3 nohup bash scripts/chain_20261214.sh > /dev/null 2>&1 &   # (historical; script removed 2026-12-18)
# container: paired decision by hand
python3 -B -m dycon42.paired --tag tr_A_v42
```

## DyCon v4.2 (2026-12-15): the current DyCon
Inside the container, from `/root/marl-copa`. Config `dycon42/config/v42.yaml` (explicit jobs, 3 fixed rounds); results
`results_v42/`. Trainings take the shared lock `results_v4/.train.lock`. Up to 3 v4.2 trainings at once (about 11.3 GB of
host RAM each); keep the host RAM guard running.

```bash
# one seed / several seeds
python3 -B -m dycon42.train --config dycon42/config/v42.yaml --tag TAG --seed 1001
python3 -B -m dycon42.run_seeds --config dycon42/config/v42.yaml --tag TAG --seeds 1001 1003 1005 --max_parallel 3
# S5 final evaluation of one seed (best_val; what chain_arm.sh runs)
OMP_NUM_THREADS=2 python3 -B -u -m dycon42.final_eval --run TAG/dycon/seed1001 --set S5 --no_gif
# paired S5 test against v4 (or another tag) on the same seeds; prints DECISION NOT_WORSE|WORSE
python3 -B -m dycon42.paired --tag tr_A_v42 [--ref +v4A_obs02]
# tier-list table (all, trimmed, same seeds)
python3 -B -m dycon4.compare --tags tr_A_v42 +COPA_std +AQMIX_memComm --ref +v4A_std [--all-seeds] [--seeds 1001 1003 1005 1007 1009 1011]
# complementary or homogeneous: same-job / same-target pairs, and same-target pairs by target kind
python3 -B -m dycon42.homogeneity --root results_v42 --tag tr_A_v42 --compare --label v42_jobs --out results_v42/v42_homogeneity.txt
python3 -B r_evals/v5fl_plan_vs_behaviour_20261214/pairs.py dycon42 v42_jobs results_v42/tr_A_v42   # (archived/removed 2026-12-17; then archive/v5/data/v5fl_plan_vs_behaviour_20261214/pairs.py)
# tests
python3 -B -m unittest discover -s dycon42/tests -t .
```

*The chains of this section (2026-12-14 sequence, v4.2 obs 0.2, v4.2 12 seeds, queue of 2026-12-15) were removed on
2026-12-18; the campaign of 2026-12-17 was `archive/scripts/chain_20261217.sh`, finished 2026-12-23.* The table as it was (historical; scripts removed 2026-12-18):

| Chain (start from the host: `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash ...`) | What it does |
|---|---|
| `scripts/chain_20261214.sh` (done) (historical; script removed 2026-12-18) | Magnet2 3 seeds, then v4.2 6 seeds (`tr_A_v42`) and the paired decision → renamed v6x → v4.2 |
| `dycon42/scripts/chain_v42_obs02.sh` (historical; script removed 2026-12-18) | `tr_A_v42_obs02` (radius 0.2 L, `config/v42_obs02.yaml`), 6 seeds, 2 at once → `results_v42/v42_obs02_compare_S5.txt`, paired vs `+v4A_obs02` and `tr_A_v42` → `v42_obs02_paired.txt`; log `results_v42/chain_v42_obs02.log` |
| `CHAIN_MAX_PARALLEL=3 bash dycon42/scripts/chain_v42_12.sh` (historical; script removed 2026-12-18) | `+v42A` = `tr_A_v42` + seeds 1013-1023, 2 outliers → `results_v42/v42_12_compare_S5.txt`, paired vs `+v4A_std` on 12 seeds → `v42_12_vs_v4_paired.txt`; log `results_v42/chain_v42_12.log` |
| `scripts/queue_20261215.sh` (historical; script removed 2026-12-18) | `chain_v42_12.sh` (3 at once), then the Magnet2 intent-loss-off probe (`VARIANTS=noint r_evals/mag2_field_20261214/diag/run_probes.sh`) |

- `scripts/chain_arm.sh` options: `CHAIN_SEEDS` (default 1001-1011), `CHAIN_K_OUT` (outliers removed, default 1),
  `CHAIN_MAX_PARALLEL`, `CHAIN_DRY=1` (print only).
- **Rename helper (done once):** `scripts/oneoff/rename_v6_to_v42.py`. Old configs with a `v6:` section still load.
- **Best-policy GIF:** dashboard "Export GIF", or the stored `results_v42/tr_A_v42/dashboard/dycon_seed1009/best_policy.gif`.
- The ablation plan for v4.2 (the v4 tests repeated) is `docs/TECHNICAL_REPORT.md` Research log §23.7 (status now in Part 6.14).

## Layout and commands after the 2026-12-17 reorganisation
*Added 2026-12-18. The new layout is applied once, after the 2026-12-17 campaign, by `archive/scripts/after_campaign_20261217.sh`
(below); until then the live tree still has `results/`, `results_v4/`, `results_v42/`, `results_v5/`, `results_mag*/`
and `r_evals/`. Paths in older sections of this page are the pre-reorganisation ones; their new places are listed in
`scripts/oneoff/reorganize_20261217_dryrun.txt` (and, after the move, in `archive/MOVES.tsv`).*

**Where results live** (`dycon/paths.py`; `results/README.md`):

| Folder | What it holds |
|---|---|
| `results/<YYYY-MM-DD>_<label>/data/` | runs (`<TAG>/`) and tables of a campaign or analysis; new runs land here by default |
| `results/<YYYY-MM-DD>_<label>/media/` | figures, GIFs, PDFs, HTML of the same analysis (dashboard "Save", `dycon4.final_report`, `dycon4.report_figures`) |
| `ablations/<method>/<ablation>/{data,media}/` | one ablation arm (`<method>`: v4, v4.2, v4.3, A-QMIX, COPA); `_reference` = the 6-seed base run, `_tables` = shared tables |
| `archive/{v5,mag,pre-v4}/{data,media}/` | archived runs and records (v5, Mag1-3, runs before v4) |
| `archive/MOVES.tsv` | `old<TAB>new|DELETED<TAB>bytes`, one line per moved or deleted item |

- **Where new runs go** (`dycon.paths.results_root`, `dycon/paths.py:51-58`): `$DYCON_RESULTS_ROOT` if set (absolute, or
  relative to `/root/marl-copa`), else `results/<today>_<label>/data` (`<label>`: `dycon`, `v4`, `v4.2`, `v4.3`).
  ```bash
  # one v4.2 arm into its ablation folder (what scripts/chain_arm.sh does with its RESULTS_ROOT argument)
  DYCON_RESULTS_ROOT=ablations/v4.2/noGRU/data python3 -B -m dycon42.run_seeds --config dycon42/config/v42_noGRU.yaml --tag tr_A_v42_noGRU --seeds 1001 1003 1005 --max_parallel 3
  ```
- **Where a run is** (`dycon.paths.find_run`, `dycon/paths.py:66-72`): the first of `results/*/data/<TAG>`,
  `ablations/*/*/data/<TAG>`, `archive/*/data/<TAG>` (each group sorted). `final_eval`, `dycon4.compare`,
  `dycon4.robustness` and the reports look tags up this way, so a tag no longer needs its old root.
  ```bash
  python3 -B -m dycon.paths tr_A_v42 NONE        # prints the data folder holding tr_A_v42, else NONE (used by the chains)
  ```
- **Where an old path went** (`dycon.paths.moved`, `dycon/paths.py:75-97`, reads `archive/MOVES.tsv`):
  ```bash
  python3 -B -c "from dycon import paths; print(paths.moved('r_evals/seeds12/12seeds_S5'))"   # every folder its files went to
  ```
- **Saved dashboard figures:** the "Save" button of `bash scripts/eval_dashboard.sh` writes to
  `results/<today>_<name>/media/` (`dycon/eval_dashboard.py:148-162`; an existing folder is refused; was `r_evals/<name>/`).

**The ablation chain 2026-12-17** (v4.3, then the seven v4.2 arms noGRU, noMapMem, noMem, noPred, flatCert, noCtxQ, vdn;
6 seeds each, 3 in parallel, S5, paired vs `tr_A_v42`; `scripts/chain_ablations_20261217.sh`):
```bash
# container, from /root/marl-copa (normally started by the waiter below, not by hand)
CHAIN_DRY=1 bash scripts/chain_ablations_20261217.sh          # print every command
docker exec -d copa_lab_rtx50 bash -c "cd /root/marl-copa && exec bash scripts/chain_ablations_20261217.sh"   # host: start it
python3 scripts/progress_ablations_20261217.py                # one line: "Ablations 18 % · now v4.2 noMapMem, 62 %"
```
- Log `results/2026-12-23_ablation-chain/data/chain_ablations_20261217.log`; summary `results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt`; end marker
  `results/.ablations_20261217_done`. Per arm: `ablations/v4.3/_reference/data/` or `ablations/v4.2/<arm>/data/`
  (`chain_<name>.log`, `<name>_compare_S5.txt`, `<name>_paired.txt`).
- It needs the host RAM guard (`scripts/host_ram_guard.sh`, its log `results/2026-12-14_ram/data/guard.log`) and takes
  the shared training lock `results/.train.lock` in `scripts/chain_arm.sh`.

**The waiter** (host; finished 2026-12-23, kept in `archive/scripts/`, not to be started again: `archive/scripts/after_campaign_20261217.sh`): it waited for the campaign (`archive/scripts/chain_20261217.sh`) and its
commit + push, merges branch `reorg-v43` into `results-v4`, stops the RAM guard, reorganises the results, restarts the
guard, runs the unit tests and starts the ablation chain. Any failure writes `FAILED: ...` and starts no training.
```bash
nohup setsid bash /home/msmarl3/docker_env_reorg/marl-copa-env/src/marl-copa/scripts/after_campaign_20261217.sh > /dev/null 2>&1 &   # (historical)
AFTER_DRY=1 bash /home/msmarl3/docker_env_reorg/marl-copa-env/src/marl-copa/scripts/after_campaign_20261217.sh   # (historical) print the steps, change nothing
```
Log: `/tmp/after_campaign_20261217.log`, then `results/2026-12-23_ablation-chain/data/after_campaign_20261217.log`.

**The reorganisation script** (`scripts/oneoff/reorganize_20261217.py`; run once, as root in the container):
```bash
docker exec copa_lab_rtx50 python3 /root/marl-copa/scripts/oneoff/reorganize_20261217.py --root /root/marl-copa            # dry run -> reorganize_20261217_dryrun.txt
docker exec copa_lab_rtx50 python3 /root/marl-copa/scripts/oneoff/reorganize_20261217.py --root /root/marl-copa --apply    # refuses while a training runs
python3 scripts/oneoff/reorganize_20261217.py --selftest
```

**Unit tests** (container, CPU, unittest: there is no pytest; the same three runs the waiter does):
```bash
cd /root/marl-copa
CUDA_VISIBLE_DEVICES= python3 -B -m unittest discover -s tests                     # tests/ (no package: its own top level)
CUDA_VISIBLE_DEVICES= python3 -B -m unittest discover -s dycon42/tests -t .
CUDA_VISIBLE_DEVICES= python3 -B -m unittest discover -s dycon43/tests -t .
CUDA_VISIBLE_DEVICES= python3 -B -m unittest discover -s dycon44/tests -t .
CUDA_VISIBLE_DEVICES= python3 -B -m unittest tests.test_results_layout tests.test_commands   # layout and this page only
```

**DyCon v4.3** (`dycon43/`, `docs/ALGORITHMS.md` §15): `python3 -B -m dycon43.train --tag TAG --seed 1001`,
`python3 -B -m dycon43.run_seeds --tag TAG --seeds 1001 1003`, `python3 -B -m dycon43.final_eval --run TAG --set S5 --no_gif`
(`--config dycon43/config/v43.yaml` by default; `dycon43/README.md`).

**DyCon v4.4** (`dycon44/`, user 2026-12-23): the same commands with `dycon44` (`--config dycon44/config/v44_rule.yaml` by
default, or `dycon44/config/v44_learned.yaml`; `dycon44/README.md`). Quality of the agents' maps against the simulator,
for any v4 / v4.2 / v4.3 / v4.4 run:
`CUDA_VISIBLE_DEVICES= python3 -B -m dycon44.map_quality --tags tr_A_v42 tr_A_v43 tr_A_v44_rule tr_A_v44_learned`.

**DyCon v4.5 and v4.6** (`dycon45/`, `dycon46/`, user 2027-01-01): the same commands with `dycon45` or `dycon46`
(`--config dycon45/config/v45.yaml` or `dycon46/config/v46.yaml` by default; other arms in the two READMEs). Tests:
`CUDA_VISIBLE_DEVICES= python3 -B -m unittest discover -s dycon45/tests -t .`, and the same with `dycon46`.

**Ladder steps 2 to 4** (A-QMIX with radio, memory, own map): `python3 -B -m dycon4.run_seeds --tag TAG --config
dycon4/config/ladder2_radio.yaml` (`ladder3_gru.yaml`, `ladder4_map.yaml`).

**Archived or removed on 2026-12-17:** `dycon5/` (now `archive/v5/dycon5/`), v4.2 latent (`archive/v5/`), `dycon_mag1/`,
`dycon_mag2/`, `dycon_mag3/` (git history; design `archive/mag/MAGNET_IMPLEMENTATION.md`), and the finished chain scripts.
Their command lines above are kept as a record and marked "(archived/removed 2026-12-17)".

## Other commands
- **Mode B / ego heading flips:** `heading_flip_rate` in the training dashboard's metric selector and in `eval.json`.
- **Re-record the strategy matrix of an existing run, with the animation** (needed for recordings made before 2026-11-18):
  `python3 -B -m dycon.strategy --run results/<TAG>/dycon/seed<SEED> --rerecord`
- **One checkpoint on several sets, plus stress tests:**
  `python3 -B -m dycon.evaluate --checkpoint results/<TAG>/dycon/seed<SEED>/best_val --scenario_set S3 S4 S5 D3to5 D5to3 Dvar [--p_loss 0.2 --delay 1]`
- **Unit tests** (inside the container): `python3 -B -m unittest discover -s tests -p "test_*.py"`
