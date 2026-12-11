# DyCon v4 changelog

## 4.7.0: auxQ arm, final comparison report (2026-12-11)
**Requested by the user** (problem 1, and the final comparison folder).
- `agent_auxq.py: V4AuxQAgent` (`v4.aux_q: true` with `plan_to_q: false`; defaults `aux_q: false` and `lambda_aux_td: 1.0`, so v4 is unchanged). It acts exactly like noplanQ and adds:
  - `q_aux = MLP([h; z; tau])` with its own COPA mixer (part of the agent, so its target copy, optimiser and checkpoint come with it), trained by TD and never used for acting;
  - v4's `L_job` on `q_aux`.
- `install.py`: factory branch; `loss_terms` adds `L_TD(q_aux)` and `L_job` for such an agent.
- `agent_noplan.py`: `aux['tau']` is returned, and `lambda_job > 0` is allowed when `aux_q` is set.
- `config/v4_auxq.yaml`; `scripts/chain_auxq.sh` (6 seeds) using the generic `scripts/chain_arm.sh` with the shared training lock.
- `compare.py`: also searches `results_mag1/` and `results_umbra1/`.
- `final_report.py` (new): the folder `r_evals/final_compare_<date>/` with box plots, tables, copies of the earlier figures, `FINDINGS.txt` sorted by p-value, and the workflow PNGs.
- Tests: `tests/test_v4.py: TestAuxQ`; all 57 dycon4 tests pass.

## 4.6.0: noplanQ arm, the plan without a path to the action (2026-12-10)
**Requested by the user** ("Do it"). Question: is the plan useful to v4 as an input when it acts, or mainly as a training
signal for the shared encoder / GRU? Test-time knockouts of tau and z cost a trained v4 only ~5 %
(`r_evals/plan_knockout_20261210/`).

- `agent_noplan.py: V4NoPlanQAgent`, selected by `v4.plan_to_q: false` (default true: v4 unchanged):
  - `Q = MLP(h)` and GRU input `[e; a_prev]`;
  - the own map as 8 encoder tokens (`MapTokenEncoder`, which reuses LocalEncoder's modules plus `map_encode`), before this step's radio merge;
  - `c` in the encoder;
  - `L_job` off;
  - map, consensus, messages, plan and the other plan losses as v4.
- `config/v4_noplanq.yaml`; `assumptions.grad_frac_every: 0` there, because the TD loss has no path to the plan head.
- Mode A only; `check_config` refuses mode B and `lambda_job > 0`.
- `scripts/chain_noplanq.sh`: `tr_A_v4_noplanQ`, 6 seeds, 1 outlier removed, tables in `results_v4/noplanq_compare_S5.txt`.
- Tests: `tests/test_v4.py: TestNoPlanQ`. They check:
  - Q does not change with the plan;
  - the own map reaches only its owner's encoder;
  - plan-loss gradients reach the shared encoder;
  - refusals;
  - a CPU smoke training.

## 4.5.0: consensus timing, deployment-memory configs, `chain_v4abl.sh`, strategy matrix for v4 (2026-12-07)
**Requested by the user.**

**Consensus timing** (`dycon4/agent.py`; defaults leave v4 unchanged, tested bit-equal):
- `v4.replan_every` (default 1) and `v4.replan_on_events` (default false); `V4Agent.replan_mask` decides per agent.
- Replanning agents run the normal step; the others send nothing, keep their plan logits, update their own map and re-decode their target.
- An event is a new or re-appeared landmark in the own view, a remembered one seen gone, or a held teammate joining / leaving; hearers of a trigger over a round-0 link join (one hop).
- `aux['replan']` reports who replanned.
- Configs `config/v4_c4.yaml` (every 4 steps) and `config/v4_cevent.yaml` (only on events).

**Deployment memory:** configs `config/v4_gru73.yaml` and `config/v4_gru37.yaml` (GRU reset every 73 / 37 steps; 60 s = 600 steps > 100). The map is not reset.

**`scripts/chain_v4abl.sh`:** `+v4B_std` (12-seed mode B + ego: `tr_Bego_v4`'s 5 seeds copied + 1011–1023, 2 outliers removed), then the 4 ablation arms on 6 seeds (1001–1011, 1 outlier removed), then `results_v4/v4abl_compare_S5.txt`.

**`compare.py --all-seeds`:** the tier list including the seeds of `excluded_seeds.yaml`.

**Strategy matrix and GIFs for v4** (`dycon/strategy.py`, `dycon/export.py`, `dycon/dashboard.py`; v1 / v2 output unchanged):
- the roles are the 5 jobs, letters R G B I S, colours red / green / blue / black / white;
- each matrix cell shows the argmax letter and its probability underneath; the fill is the role colour blended toward grey by 1 − p ("role temperature"); white S cells get a grey border;
- `dycon.strategy.job_names(cfg)` gives the names to every reader (recording, page, export, policy-GIF labels);
- `dycon4.final_eval` draws the policy GIF again by default.

**Tests:** `tests/test_v4.py: TestConsensusTiming`; `tests/test_strategy_v4.py`.

## 4.4.6: report figures `report_figures.py` (2026-12-04)
**Requested by the user.** `python3 -B -m dycon4.report_figures [--out …] [--only N …]` writes `r_evals/figures_<YYYYMMDD>/`.
- Every file is named `<YYYYMMDD>_<name>.png` / `.pdf`.
- An existing folder is refused, and the files are owned by the user.

| # | File (without the date prefix) | Content |
|---|---|---|
| 1 | `methods_box_S5` / `_S4` / `_S3` / `_S5_S4_S3` | A-QMIX, A-QMIX-full, COPA, DyCon v4 mode A |
| 2 | `methods_training_curves` | Val reward, mean ± std, mean best marked |
| 3 | `methods_tasks_S5` (+ `.csv`) | task table, tier list |
| 4 | `methods_box_S5_inv2` / `_inv3` | the 4 methods with 2 / 3 invaders |
| 5 | `obsA_box_S5` | mode-A radius, with a trend curve (mean ± std of the seed means) |
| 6 | `obsB_angle_box_S5` | mode-B aperture at equal area |
| 7 | `obsB_range_box_S5` | mode-B length at 120° |
| 8 | `modes_box_S5` | mode A / B, standard and best |
| 9 | `modes_box_S5_inv3` | mode A with 3 invaders (mode B is not supported) |

**How the boxes are drawn:**
- all seeds pooled;
- the mean shown as a diamond;
- the x label gives n seeds and mean ± std of the seed means.

**Colours:** the dataviz reference palette, one fixed hue per entity.

**`dycon4/scripts/figure_evals.sh`** runs the missing final evaluations, one launch at a time with 3 seeds in parallel, and waits whenever less than 8 GB of RAM is available:
- `tr_AQF2` on S4 / S3;
- S5_inv2 / S5_inv3 for `tr_AQMIX1`, `tr_A_v4`, `tr_AQF2`, `tr_COPA2`.

**Tests:** `dycon4/tests/test_report_figures.py`.

## 4.4.5: the repro check of `chain_seeds12.sh` tests "same code", not bit-for-bit (2026-12-04)
**What happened:** the first run stopped at the check.
- `tr_A_v4` seed 1001, retrained, matched the original for 30 metric rows.
- Then q_loss differed in the 7th digit: 1.2046454 against 1.2046455.
- By 100k steps the run had diverged about 8 %.

**Why:** **the DyCon4 learner is not bitwise deterministic on the GPU.** The stock COPA / A-QMIX code is: COPA1 = COPA2 and AQMIX1 = AQMIX2 on their shared seeds.

**The change (user decision):** the check now passes when the rows are identical, **or** when every value of the **first 3 logged update steps** matches within **1e-4 relative**.
- The first version required ≥ 10 identical rows; it also stopped the chain, because the float noise appears already in the first update (row 2, relative 8.5e-8).
- **Tested on real data:** the retrained seed passes (worst 1e-6 over 65 values); a different seed fails (factor 13).

**Unchanged:** any other difference still stops the chain. The old seeds are copied as planned; they are valid samples of the same code.

## 4.4.4: 12-seed campaign `chain_seeds12.sh` and the outlier rule `outliers.py` (2026-12-02)
**Requested by the user.** The key runs get 12 seeds under new names, then the 2 outlier seeds of each run are removed, leaving 10.

**`dycon4/outliers.py`:** `--tags … [--k 2] [--write]`.
- Per run: the `k` seeds farthest from the median S5 reward, ties going to the lower seed. That can be two high, two low, or one of each.
- `--write` appends them to `config/excluded_seeds.yaml`. Text is appended, comments are kept, and existing entries are never rewritten. The data stay on disk.

**`dycon4/scripts/chain_seeds12.sh`:** waits for `chain_obs` and `chain_evals`.
- **Old seeds are copied, not retrained.** Training is deterministic per seed. The run label of the *copied* `eval.json` files is renamed.
- **New seeds** are trained with the original flags.

| New run | Original | Learner | Copied | New |
|---|---|---|---|---|
| `+v4A_std` | `tr_A_v4` | DyCon4 | 5 | 1011–1023 (7) |
| `+v4A_noCons` | `tr_A_v4_eps0` | DyCon4 | 5 | 7 |
| `+v4A_obs02` | `tr_A_v4_obs02` | DyCon4 | 3 | 1003, 1009 + 7 |
| `+AQMIX_memComm` | `tr_AQ_comm` | DyCon4 | 5 | 7 |
| `+COPA_std` | `tr_COPA2` | stock COPA `QLearner` | 5 | 7 |
| `+AQMIX_std` | `tr_AQMIX1` | stock COPA `QLearner` | 10 | 1021, 1023 |

**Order of the chain:**
- **Step 0:** seed 1001 of v4 and of COPA is retrained up to 100k steps. Every `metrics.csv` row must equal the original's; on a mismatch the chain stops before mixing old and new seeds.
- **Then:** final evaluation on S5 of the new seeds, copy of the old ones, the outlier rule.
- **Outputs:** `results_v4/seeds12_compare_S5.txt` (tier list and key pairs) and `r_evals/seeds12/12seeds_S5`.
- **Estimate:** about 59 h.

**Tests:** `dycon4/tests/test_outliers.py`.

## 4.4.3: saved comparisons `eval_groups` and the evaluation chain `chain_evals.sh` (2026-12-02)
**`dycon4/eval_groups.py`:** one comparison becomes one folder in `r_evals/`.
- **Contents:**
  - the dashboard's Save output: box plots, table, training graph;
  - `tier_list.txt` (`dycon4.compare`);
  - `README.txt`.
- **Selection:** the newest best-checkpoint evaluation per seed folder; excluded seeds are left out.
- **`--order input`:** keeps the `--tags` order.
- **`--most-similar TAG --k 5`:** the seeds whose S5 reward is closest to the run's mean.

**`dycon4/scripts/chain_evals.sh`:** waits for `chain_obs.sh`.
- **A.** S4 / S3 final evaluations of `tr_A_v4`, `tr_Bego_v4`, `tr_COPA2` and `tr_AQMIX1`.
  - `tr_AQMIX1`: all 10 seeds at once. A watchdog (15 min without progress, or less than 4 GB of RAM available) falls back to the 5 most similar seeds.
- **B.** S5_inv3 final evaluation of `tr_A_v4_obs02`.
- **C.** `tr_COPA_obs02` and `tr_AQMIX_obs02`.
  - The agents' radius is 0.2 L; COPA's coach keeps its global view.
  - Seeds 1001 / 1005 / 1007, stock code, trained in `results/`.
  - Final evaluations on S5 and S5_inv3, then a checked copy into `results_v4/`.
- **D.** Seven comparisons in `r_evals/evals_20261203/`:

| Folder | Runs |
|---|---|
| `1_standard_S5` / `_S4` / `_S3` | v4 A, v4 B, AQMIX1, COPA2 |
| `2a_dycon_ablations_S5` | v4, eps0, K0, gru5, mapS, gru5_mapS |
| `2b_v4_vs_aqmix_comm_S5` | v4, eps0, AQ_comm, AQF_comm |
| `3_obs_ablation_S5` | v4, obs02, obs05, obsinf, in growing-radius order |
| `4_obs02_vs_baselines_S5_inv3` | v4 obs02, COPA obs02, A-QMIX obs02 |

**Checks:**
- a CPU final evaluation of `tr_COPA2` seed 1001 on S5_inv3 (20 episodes: reward 182.7, against 186.0 on the full set);
- CPU smoke trainings of COPA and A-QMIX at 0.2 L;
- a sample comparison folder (box plots in radius order, files owned by the user);
- `CHAIN_DRY=1`.

**Tests:** `dycon4/tests/test_eval_groups.py`.

## 4.4.2: observation-size ablation campaign `chain_obs.sh` (2026-12-01)
**`dycon4/scripts/chain_obs.sh`** (user's final spec). It waits for `chain_mem.sh`, then trains 8 arms on 3 seeds (1001 / 1005 / 1007), 3 at a time.

| Mode | Arm | Observation |
|---|---|---|
| A | `tr_A_v4_obs02` | radius 0.2 L (1.30 m) |
| A | `tr_A_v4_obs05` | radius 0.5 L (3.25 m) |
| A | `tr_A_v4_obsinf` | full view (`--obs-radius inf`) |
| B + ego, set x | `tr_Bego_v4_c30` | 30° / 2.252 m |
| B + ego, set x | `tr_Bego_v4_c60` | 60° / 1.592 m |
| B + ego, set x | `tr_Bego_v4_c90` | 90° / 1.300 m |
| B + ego, set y | `tr_Bego_v4_c120r2` | 120° / 2.0 m |
| B + ego, set y | `tr_Bego_v4_c120r325` | 120° / 3.25 m |

- **Set x** keeps the area of the mode-A standard disc (1.327 m²).
- **After each arm:**
  - the final evaluation on S5;
  - the mode-A arms are also evaluated on S5_inv2 / S5_inv3;
  - the tables are rewritten: `results_v4/obs_compare_S5.txt` (vs `tr_A_v4` and `tr_Bego_v4`) and `results_v4/obs_invaders_S5.txt`.
- **Checked before queueing:** a CPU smoke training of `--obs-radius inf` and of the 30° cone.

**Code:** no change.

## 4.4.1: training-curve figures across both result folders (2026-12-01)
**`dycon4/curves.py`** (`python3 -B -m dycon4.curves [--tags …] [--out …]`). Default tags: the user's important runs.

It reads every seed's `val_history.csv` and `best_val.json` from `results_v4/` or `results/` (excluded seeds left out) and writes:
- `curves_mean.png`: mean ± std over seeds per run; the legend shows the final S5 reward;
- `curves_seeds.png`: one panel per run, one line per seed, a circle at each best policy;
- `curves.csv`.

First output: `results_v4/exports/important_runs_20261201/`.

## 4.4.0: memory ablations, schedule-freeze arms, multi-invader report (2026-11-30)
**Memory switches.**
- **`v4.gru_reset_every`** (default 0 = never). It zeroes the GRU state every k steps, giving a memory window of 1..k. A step counter `tstep` is carried in the state, so the learner replays the resets.
- **Map lifetimes** `ttl_resource` / `ttl_invader` / `ttl_absent`, set by the new overlays:

| Overlay | Settings |
|---|---|
| `config/v4_gru5.yaml` | reset every 5 steps |
| `config/v4_mapshort.yaml` | lifetimes 10 / 15 / 5 (user choice) |
| `config/v4_gru5_mapshort.yaml` | both |

**Multiple invaders** (environment: `docs/CHANGELOG.md`, 2026-11-30).
- The map keeps one invader slot. With several invaders it tracks the **nearest seen** one (`tasks.local_inputs`); with one invader nothing changes.
- **`dycon4/invaders.py`:** tier lists of reward, caught, breaches and success rate with 1, 2 and 3 invaders, plus the change vs 1 invader.

**`dycon4/compare.py`:** new `--seeds` filter, to compare arms on the same seeds.

**Campaign `scripts/chain_mem.sh`** (waits for `chain_fair.sh`).
1. Creates the sets.
2. Runs the multi-invader evaluations of `tr_A_v4`, `tr_COPA2`, `tr_AQMIX2` and `tr_AQF2` (5 evaluations at a time).
3. Trains `tr_A_v4_gru5`, `tr_A_v4_mapS`, `tr_A_v4_gru5_mapS`, `tr_A_v4_frz5` and `tr_Bego_v4_frz5`: seeds 1001 / 1005 / 1007, 3 at a time, each followed by its evaluations.
4. Writes the reports `results_v4/mem_compare_S5.txt` and `invaders_S5.txt`.

**Tests:** the GRU reset (memory dropped at step 5, kept at step 4, the counter advances) and the nearest-invader slot.

## 4.3.1: seeds excluded from the statistics (2026-11-30)
- **New file `dycon4/config/excluded_seeds.yaml`** (TAG: {SEED: reason}). Those seeds are left out of every mean, std and Welch test of `dycon4.compare`, and so also of `robustness` and `attribution`. Their runs and evaluations stay on disk, and the tables list them as `EXCLUDED`.
- **First entry (user decision):** `tr_AQF_mem` seed 1003, a collapsed run with S5 = 29.6 against 168–185 for the other 4 seeds.

## 4.3.0: fair baselines, A-QMIX with memory and v4's communication (2026-11-27)
**Question (user):** does v4's gain over A-QMIX come from its plan and consensus, or from the memory and the shared information v4 has and A-QMIX lacks?

**Why a different learner.** Stock A-QMIX cannot train a carried memory:
- `Agent.q` returns e_t as the next hidden, so it effectively has 1 step of memory;
- `QLearner.update` starts every window from h = 0.

So the A-QMIX network is trained in the DyCon learner (option B, user decision), which stores the state at the window start. The paradigm is kept: independent Q, COPA's A-QMIX mixer, TD only; no plan, no consensus, no jobs.

**`dycon4/aqmix_comm.py: AQAgent`** (built by the factory when `v4.baseline: aq`).
- **Base:** A-QMIX's encoder (the same 14 tokens, masked MHA, `personal`), plus a **carried GRU** (128 → 128), plus Q = MLP(128 → 128 → 5).
- **Options:**
  - `aq_map`: the own v4 map as 8 tokens [x, y, type, present, age/10] (Linear 9 → 128);
  - `aq_comm`: v4's radio (K = 3, range, loss, delay). It sends (id, c, ψ = position, held colour, map; no plan rows), merges the received maps freshest-wins, and adds one token per heard teammate [position, held colour, c] (Linear 10 → 128);
  - `full_mask`: the global mask M* (A-QMIX-full).
- **Learner settings:** every DyCon loss off (`training.legacy`, `use_*: false`), `reconnect.mode: off`; dummy plan outputs (m = 2) for the learner's logging.
- **Parameters (diagnostic head excluded):** 366 469 for `aq_gru`, which equals stock A-QMIX without its unused `fc1`; 369 157 for `aq_comm` / `aqf_comm`.
- **Radio cost:** M7 = 4 · K · Σ(1 + 4 + 46) = 3 060 B/step for 5 agents.

**Arms** (`dycon4/config/aq_gru.yaml`, `aq_mem`, `aq_comm`, `aqf_mem`, `aqf_comm`): `tr_AQ_gru`, `tr_AQ_mem`, `tr_AQ_comm`, `tr_AQF_mem`, `tr_AQF_comm`.

**Campaign `dycon4/scripts/chain_fair.sh`.**
- It waits for `chain_v4.sh`.
- **Phase 1:** the 5 arms, 3 at a time; final evaluation on S5; for the comm arms, K0 and packet loss 0.3 / 0.6 / 0.9.
- **Phase 2:** stock COPA, A-QMIX and A-QMIX-full retrained with 5 seeds (`tr_COPA2`, `tr_AQMIX2`, `tr_AQF2`, in `results/`).
- **Reports:** `results_v4/fair_compare_S5.txt` and `fair_robustness_S5.txt`.

**Patch layer.**
- The factory branch.
- `ms` reaches only an A-QMIX-full agent: while its policy acts, and in the learner's `_step_obs`.
- New `v4` keys `baseline`, `aq_map`, `aq_comm`, `full_mask`.

**Tests:** 28 (+4):
- the 5 variants (shapes, messages, carried memory replayed);
- own vs shared map;
- full vs local visibility, and `ms` refused by a local agent;
- a CPU training plus evaluation of `aq_comm` with K0 (M7 > 0 vs 0).

## 4.2.2: live dashboard for v4 runs (2026-11-27)
`scripts/dashboard.sh` reads only `results/`, rejects the `v4:` config key and builds the plain agent. New entry points, in the same pattern as the other `dycon4` wrappers (no file in `dycon/` or `scripts/` edited):
- **`dycon4/dashboard.py`:** `dycon.dashboard` on `results_v4/`, with the v4 patches. Episode GIFs are off unless `--gifs`, because the renderer assumes 3 latent roles.
- **`dycon4/launch_dashboards.py`:** the launcher with TensorBoard on `results_v4/<TAG>`; it starts `-m dycon4.dashboard`.
- **`dycon4/scripts/dashboard_v4.sh`:** the host/container wrapper; it opens the browser.

The final-evaluation dashboard already works for v4, with `bash scripts/eval_dashboard.sh --logdir results_v4/`.

**Tests:** 24 (+1).

## 4.2.1: campaign runs at most 3 trainings at once (2026-11-27)
Infrastructure only; the method is unchanged.

**What happened.** A v4 training holds about 10 GB of RAM (the replay windows carry the 46-number map in ψ and in the messages). Five at once ran the 62 GB host out of memory in step 2 of the campaign, about 30 min in, on 2026-11-27 at 02:35:
- about 20 h of swapping;
- an out-of-memory kill of seed 1009;
- a reboot at 22:26.

Step 1 (`tr_A_v4`) had already finished and is kept. The partial step-2 run is kept as `results_v4/tr_A_v4_eps0_oom`.

**Change.** `scripts/chain_v4.sh` passes `--max_parallel ${CHAIN_MAX_PARALLEL:-3}` to every training and logs `free -g` before each training step. Five seeds now run as 3 + 2. Runs are independent, so the results do not depend on this setting.

## 4.2.0: job exploration and a value-guided job loss (2026-11-26)
**Why.** The first v4 campaign (`results_v4/*_fail`, log `chain_v4_fail.log`) showed that **the plan collapsed to "scout" for every agent, all the time**.
- **What the knockouts showed:**
  - ε = 0 changed nothing;
  - map sharing off changed 0 of 1,000 episodes;
  - the gain over A-QMIX (138.2 vs 113.8, p = 0.014) came from spreading scouts on the ring.
- **Causes:**
  - the job choice was a non-differentiable argmax that nothing optimised (TD trains the movement actions; g_θ learned only as a Q-head feature);
  - scout is the only job that is always available;
  - jobs were never explored.

The campaign was stopped on 2026-11-26 at 17:48, renamed with `_fail` (user request) and restarted with this version.

**Job exploration** (`v4.job_explore: true`).
- When acting with exploration ε (the action schedule, 1 → 0.05), each agent's own job is, with probability ε, drawn uniformly among its available jobs. Evaluation uses ε = 0, i.e. argmax.
- The noise comes from a hash of a seed carried in the state (`jseed`, plus `jeps` = the ε used). The learner, re-running each window from its stored start state, therefore replays exactly the jobs taken.
- The policy writes ε into the state through the patch layer.

**Value-guided job loss** (`v4.lambda_job: 0.1`, flagged as not calibrated; `v4.job_value_temp` β = 1):

$$\mathcal L_{job} = -\sum_t \mathrm{sg}\big(q_i(t)\big)\log P_i[i,t],\qquad q_i = \mathrm{softmax}_{\text{avail}}\big(V_i/\beta\big),\qquad V_i(t) = \max_a Q_i([h; z; \tau_t])$$

- $\tau_t$ is the target that job t would give (`tasks.candidate_taus`; each candidate is decoded on its own, nothing is averaged).
- The critic is detached. So the gradient trains the plan (scorer, attention, f_loc and the encoder feeding them), not the Q-head.
- It is added to the learner's loss by the patch layer and logged as `job_loss`.

**Code.**
- `agent.py`: state keys `jseed`, `jeps`; `job_loss`.
- `tasks.py`: `decode_targets(..., own_job=)`, `candidate_taus`, `explore_jobs`, the hash.
- `install.py`: wraps `DyConPolicy.act` and `DyConLearner.loss_terms`.
- `config/defaults.yaml`: the two new keys.

**First pilot, then the corrected form.** The first form explored by Gumbel sampling from the plan row and used the loss $-\sum_t P\,\mathrm{sg}(V - \bar V)$. A 300k-step pilot still gave 100 % scout, with harvest available 17–80 % of the time and P(scout) = 1.000. Two reasons:
- a saturated row only ever samples itself;
- that loss's gradient is proportional to P, so it vanishes once the plan is saturated.

Hence uniform exploration among the available jobs, and the cross-entropy form above (gradient P − q).

**Tests:** 23 (+2):
- ε = 0 → the argmax job;
- ε = 1 → varied jobs, and the same stored state replays the same jobs;
- the candidate target of the own job equals the decoded target;
- L_job is finite, trains the plan and not the Q-head;
- `job_loss` is logged in the end-to-end training.

## 4.1.0: campaign "consensus or communication?" (2026-11-26)
Requested by the user after the v2 results (`docs/V2_STATUS.md`). Details: README, section "Campaign".

**New files**
- **`scripts/chain_v4.sh`:** an unattended campaign; resumable; `CHAIN_DRY=1` prints the commands instead of running them.
  - Steps:
    0. GPU smoke run;
    1. `tr_A_v4`;
    2. `tr_A_v4_eps0`;
    3. `tr_A_v4_K0`;
    4. `tr_Bego_v4`.
  - Each run gets a final evaluation on S5. The full runs also get the knockouts (eps0, nomap, eps0_nomap, K0) and packet loss 0.3 / 0.6 / 0.9.
  - After every step it writes the three reports to `results_v4/`.
- **`config/v4_eps0.yaml`:** the "no consensus" arm, with ε = 0 and L_acc off. Messages, ψ and the map merge are kept.
- **`attribution.py`:** the training effects (consensus = full − ε = 0; communication = ε = 0 − K = 0; Welch), the knockout table with the consensus share and v2 next to it, and a one-line VERDICT from fixed rules.
- **`robustness.py`:** a reward-change table for the test-time stresses across `results_v4/` and `results/`. It reproduces the V2_STATUS numbers.

**Changes to v4 files**
- **`v4.share_map`** (default true, in `config/defaults.yaml`): false = received maps are not merged. Messages, ψ and the averaging are kept. `agent.py` merges only when the switch is true.
- **`evaluate.py`:** `--no_map_share` sets that switch at test time, and records `v4_share_map` in `summary.json`.
- **Behaviour of the default v4:** unchanged.

**Tests:** 21 (+4):
- the map-sharing switch (map = own sightings, the same rows held, messages still sent);
- the campaign configs and the flag parsing;
- `nomap` in the end-to-end evaluation;
- the reports and the verdict rules on a fake results tree.

## 4.0.0: first version (2026-11-25)
Design by the user, 2026-11-25. Details: `dycon4/README.md`.

**What it is**
- A new package `dycon4/`. No existing file was modified: `dycon/`, `copa/`, `support/`, `docs/`, `scripts/` and `tests/` are untouched.
- **Plan over 5 interchangeable job types:** harvest red / green / blue, intercept, scout.
- **Explicit ψ of 46 numbers:** own position, held colour, an 8-landmark map with ages.
  - The map is shared freshest-wins in every consensus round.
  - It includes the invader prediction, TTL expiry and the mode-A seen-empty rule.
- **Per-job proposal scorer:** characteristics c enter here and in the attention keys only. The encoder gets zeros as c.
- **Masked plan** over the available jobs. A carrying agent can still be agreed on intercept.
- **Deterministic decoding** into one target: greedy nearest matching within a colour, home while carrying, the predicted invader, sentry points on a ring. Positions are never averaged.
- **Q-head = MLP([h; z; τ]).** No message read. A joiner starts at h = 0.

**Plumbing**
- **Patch layer `dycon4/install.py`:** config section, `results_v4/` root, agent factory (the replay windows carry the map), child commands rewritten to `-m dycon4.*`.
- **Entry modules:** `dycon4.train`, `run_seeds`, `evaluate`, `final_eval` (no GIF unless `--gif`) and `periodic_eval`.
- **`dycon4.compare`:** S5 table with Welch tests across `results_v4/` and `results/`.
- **Scripts:** `dycon4/scripts/train_v4.sh` and `final_eval_v4.sh`.

**Deviation from the approved plan:** ψ has 46 numbers instead of 43. "Carrying" (1 number) became the held-colour one-hot (4), because the proposal feature "j carries colour t" needs the colour.

**Tests:** `dycon4/tests/test_v4.py`, 17 tests:
- map operations;
- decoding (two reds / two agents, carrying → home or invader, distinct scouts, no averaged targets);
- the agent in mode A and in mode B + ego, with K = 3 and K = 0;
- the refusals;
- c reaching the action only through the plan;
- the joiner starting at h = 0;
- the patch layer;
- a CPU training plus `--eps 0` / `--K 0` evaluation.

The existing suite `tests/` still passes. Nothing was trained on the GPU: v4 trainings wait until `scripts/chain_v2.sh` has finished.
