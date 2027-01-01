# DyCon changelog

Newest first. Frozen in every entry:
- the reward and M1;
- the approved scenario sets (val, val35, S3, S4, S5, D3to5, D5to3, Dvar) and their seeds;
- the 145-step test protocol.

## 2027-01-01: DyCon v4.5 and v4.6 (code, not trained), ladder steps 2 to 4
- New packages `dycon45/` (shared learned values, exact solver) and `dycon46/` (learned negotiation), each with a twin without exchange.
- Ladder configs `dycon4/config/ladder2_radio.yaml`, `ladder3_gru.yaml`, `ladder4_map.yaml`; switches `v4.aq_share_map`, `v4.aq_gru`.
- `episodes.csv` of plan methods has a new column `same_target` (share of pairs with the same target), v4.5 / v4.6 also
  `cons_disagree`. Older columns are unchanged.
- `scripts/oneoff/ceiling_test.py`: what a central planner would add.
- **Observation mode B for every method** (code only, no training): v4.2, v4.3, v4.4 (need `--ego`), v4.5, v4.6, all ladder steps, stock
  A-QMIX and COPA (`dycon/baselines.py` `AgentB`; COPA's files are unchanged, its coach still sees everything). Only A-QMIX-full
  is refused. Mode A outputs are unchanged. Smoke tests: `dycon46/tests/test_mode_b.py`.

## 2027-01-01: harder test maps, solid robots, invader slots (defaults unchanged)
- New test sets `S5_scarce`, `S5_scarce_inv2`, `S5_scarce_inv3`: 4 resources (one per colour and one of a random colour), back 15
  steps after the pick-up (`dycon/scenarios_scarce.py`, `dycon/env/multi_invader.py`). Test only.
- `env.solid_agents` / `dycon.evaluate --solid`: agents cannot overlap. Off by default, test only.
- Mode B environment accepts several invaders. The step dict gains `touch [N]`, the landmark used in the step (a label).
- The A-QMIX agents with a map keep one slot per invader, with the same weights. Their older results on `S5_inv2` / `S5_inv3`
  used one slot and are measured again. v4 to v4.4 keep one slot, the nearest invader.
- Checked: stored S5 episodes of 7 runs replay identically.

## 2027-01-01: report corrected after the reviews of 2026-12-27
- 45 passages of `docs/TECHNICAL_REPORT.md`, Parts 1 to 7: intent-loss labels, training team sizes (3 to 5), conflict rates, own
  skills, v4.2 against A-QMIX with memory and radio (+19.3), status of finished runs, pairing, decisions of 2027-01-01.
- The replaced text is kept word for word in the new Appendix A2. No result file changed.

## 2027-01-01: files tidied before the v4.5 / v4.6 campaign
- Finished campaign scripts moved from `scripts/` to `archive/scripts/`; the ablation chain's logs and summary to
  `results/2026-12-23_ablation-chain/data/`; the campaign summary from `docs/` to `results/2026-12-17_campaign/data/`.
  Every move is in `archive/MOVES.tsv`; nothing was deleted.
- `README.md` starts with a project map: folders, DyCon versions, rewards.

## 2026-12-27: results of the ablation chain
- 10 arms finished (v4.3, v4.4 rule and learned, seven v4.2 arms); report Part 6.15, `results/ablations_20261217_summary.txt`.
- New: `scripts/oneoff/v43_agreement_by_delay.py` (how often v4.3's agreement holds), open problems 31 and 32 in report Part 7.2.

## 2026-12-23: DyCon v4.4
- New package `dycon44/` (user): agents send only their own observation, receivers write it into their own maps, and the
  map is encoded together with the observation; arms `rule` and `learned`. See `docs/DYCON44_PLAN.md`, `dycon44/README.md`.
- `scripts/chain_ablations_20261217.sh`: both v4.4 arms train right after v4.3, 6 seeds each.

## Reorganisation, DyCon v4.3 and the v4.2 ablation switches (2026-12-17/18, branch `reorg-v43`)
**Requested by the user** (2026-12-17): archive v5, remove the Mag packages, try a consensus with a proof (v4.3), repeat
the v4 learning-layer ablations on v4.2, and move the results into one dated layout after the 2026-12-17 campaign.
Nothing here changes a trained run: every default keeps the earlier behaviour and the seeded initial weights.
- **v5 archived, parts absorbed by v4.2.** `dycon5/` moved to `archive/v5/dycon5/` (not runnable there). v4.2 keeps only
  what it builds on: `dycon42/v5_agent.py` (the constructor of v5's agent, same module order, so the same seeded weights
  and checkpoint keys) and `dycon42/jobs.py` (map-slot presence, target features, job exploration, the latent decoder's
  parameters); the `v5:` config section now lives in `dycon42/config/defaults.yaml`. A v5-only config is refused
  (`dycon42/install.py:158`).
- **v4.2 latent archived with v5:** `archive/v5/v42_latent.yaml`, `archive/v5/test_v42_latent.py`,
  `archive/v5/chain_v42_latent.sh`; `v42.jobs: latent` is refused (`dycon42/agent.py:435-436`). `V42LatentAgent` stays as
  the base class of v4.2.
- **Mag removed, one part absorbed:** `dycon_mag1/`, `dycon_mag2/`, `dycon_mag3/` deleted (git history). Mag1's intent
  recorder (the `L_int` labels) is now in `dycon42/install.py` (`IntentRecorder`, lines 12-14 and 179). Design record
  `docs/MAGNET_IMPLEMENTATION.md` moved to `archive/mag/MAGNET_IMPLEMENTATION.md` (links in `docs/ALGORITHMS.md` §11,
  `docs/TECHNICAL_REPORT.md`, `docs/UMBRA_IMPLEMENTATION.md`, `docs/figures/make_workflows.py` updated).
- **New package `dycon43/` (DyCon v4.3):** v4.2 minus the learned response `Delta_self`; rounds 1-3 are a fixed max
  under the total order `(-age, p, claimant priority, claimant index, job)` (freshness first, user decision 2026-12-18),
  with the agreement theorem for a component of diameter <= 3 (`dycon43/consensus.py`; `docs/ALGORITHMS.md` §15).
  Counters `cons_disagree`, `diam_gt_K` in the training metrics. Tests `dycon43/tests/test_v43.py` (14). Not trained yet.
- **Seven v4.2 ablation arms** (`dycon42/config/v42_<arm>.yaml`, report §23.7), each a switch whose default is v4.2:
  - noGRU: `v4.gru_reset_every: 1` (also cuts `h_prev` in `pi_self` / `Delta_self`, `dycon42/agent.py:210-213`);
  - noMapMem: `v4.ttl_resource / ttl_invader / ttl_absent: 0` (this step's sightings and messages only);
  - noMem: both of the above;
  - noPred: `v42.predict_teammates: false` (no round-0 predictions of teammates, `L_pred` has no pairs);
  - flatCert: `v42.certainty: flat` (every claim p = 1);
  - noCtxQ: `v42.q_reads_ctx: false` (the Q-head reads zeros instead of the consensus context);
  - vdn: `model.mixer: vdn` (`dycon/learner.py:76-80`, sum of the agents' Q instead of the A-QMIX mixer).

  Tests `dycon42/tests/test_v42_ablations.py` (13). Chain `scripts/chain_ablations_20261217.sh` (v4.3, then the seven
  arms; 6 seeds each, paired vs `tr_A_v42`), progress line `scripts/progress_ablations_20261217.py`, test
  `tests/test_ablation_chain.py`.
- **Results layout** (applied after the campaign by `scripts/after_campaign_20261217.sh` through
  `scripts/oneoff/reorganize_20261217.py`; plan in `scripts/oneoff/reorganize_20261217_dryrun.txt`):
  `results/<YYYY-MM-DD>_<label>/{media,data}`, `ablations/<method>/<ablation>/{media,data}`,
  `archive/{v5,mag,pre-v4}/{media,data}`, `archive/MOVES.tsv`. Code: `dycon/paths.py` (`results_root` with
  `$DYCON_RESULTS_ROOT`, `find_run`, `moved`, `media_dir`); the dashboards save to `results/<date>_<name>/media/`
  (`dycon/eval_dashboard.py: save_folder`); `scripts/chain_arm.sh` takes the data folder as RESULTS_ROOT. Tests
  `tests/test_results_layout.py` (4), `dycon42/tests/test_v42_paths.py` (2). Layout notes: `results/README.md`.
- **Scripts removed** (git history; only the running campaign's chains are kept): `dycon4/scripts/chain_{auxq,evals,fair,
  mem,noplanq,obs,seeds12,v4,v4abl}.sh`, `dycon4/scripts/figure_evals.sh`, `dycon42/scripts/chain_v42_{12,K6,obs02}.sh`,
  `scripts/{chain_20261214,chain_final,chain_v2,host_final_commit,host_v42_latent_commit,queue_20261215,ram_probe}.sh`.
  References to them in the READMEs and docstrings are marked "(historical; script removed 2026-12-17)".
- **Docs:** `docs/ALGORITHMS.md` (status note, §15 v4.3), `docs/COMMANDS.md` (section "Layout and commands after the
  2026-12-17 reorganisation"; Mag / v5 lines marked "(archived/removed 2026-12-17)"; the lines naming removed chain
  scripts are kept and tagged "(historical; script removed 2026-12-18)", and `tests/test_commands.py` skips lines
  tagged "(historical"), `dycon42/CHANGELOG.md`,
  `dycon43/CHANGELOG.md`, `results/README.md`.
- **Technical report rearranged** (user decision: rearranged and extended, never shortened). `docs/TECHNICAL_REPORT.md`
  is now a preface ("How to read this report"), Parts 1-7 (motivation, design-choice taxonomy, environment, methods,
  results, ablations, open problems) and Appendix B (file map of the new layout), with a table of contents. The previous
  report is Appendix A, "Research log", word for word with its headings demoted by one level; it is cited as "Research
  log §N". `scripts/oneoff/check_report_coverage.py` checks that every line of the old report (git `HEAD`) is still
  there and that the log block is verbatim. References to old report sections in `docs/ALGORITHMS.md`,
  `docs/COMMANDS.md`, `docs/DYCON42_FEASIBILITY.md`, `docs/ABLATION_PLAN_LEARNING_LAYERS.md`,
  `docs/UMBRA_IMPLEMENTATION.md`, `dycon42/README.md` and `copa/README.md` now say "Research log §N" (the copa README
  cited old line numbers; its pinned hash in `copa/UPSTREAM.json` was updated).

## Campaign 2026-12-17 prepared (2026-12-16)
**Requested by the user** (plan grilled and approved on 2026-12-16): more consensus in v4.2, a coefficient ablation, and
Magnet3 (the action only from a learned, correct field; continue only if it beats v4).
- `dycon42/lmerge.py`: learned map merge (attention over the own and received entries, age prior; `L_map` against the
  simulator's truth, training only). Flags `v42.map_merge` (default `freshest`), `v42.lambda_map`, `v42.exchange_claims`
  (default true); the recorder stores `lm_alive`. Defaults keep every earlier run unchanged.
- Arm configs `dycon42/config/v42_{noCons,K5,lmerge}.yaml` and `dycon42/config/arms/v42_{job,pred,int}{0,2,3}.yaml`.
- `dycon_mag3/`: Magnet3 (Mag2 stays frozen): learned ingredients with calibration labels (presence, arrival time,
  who-first on the depletion), gate floor 0.25, max-backup field TD, learned map merge, stock Q-head on the field
  features only; no intent loss and no v4 plan losses on the field. Results in `results_mag3/` (git-ignored).
- `scripts/chain_20261217.sh`: Mag3 stage 1 -> decision -> stage 2 -> noCons, lmerge, K5 -> 9 coefficient arms.
- `dycon4/compare.py` finds `results_mag3/`. Tests: `dycon42/tests/test_v42_arms.py` (7), `dycon_mag3/tests` (7).
- `+v42A` (12 seeds) done: 144.6 vs v4 134.1 (paired +10.6, p = 0.023); report §0, §23 and the README updated.

## Umbra removed (2026-12-16)
**Requested by the user:** delete everything related to Umbra, but keep the theory and the execution record in the docs, noting that it failed badly.
- **Deleted:**
  - `dycon_umbra1/`, the code (still in git history, commit `87f2a4b`);
  - `results_umbra1/`, 5.9 GB, git-ignored, gone for good;
  - `r_evals/final_compare_20261213/workflow_umbra1.png`, a copy of the docs figure;
  - the `tr_A_umbra1` entry in `dycon4/config/excluded_seeds.yaml`.
- **Kept:**
  - the theory and the full execution record: `docs/UMBRA_IMPLEMENTATION.md`, with the new §17 (what was built, tests, result S5 23.5 against v4's 134.1, training collapse after 0.5 M steps, decision);
  - `docs/TECHNICAL_REPORT.md` §20 and §22, `docs/ALGORITHMS.md` §12, and `docs/figures/workflow_umbra1.*`, all marked failed;
  - the shared comparison reports in `r_evals/final_compare_20261213/`, because they also hold the v4, v5 and Mag1 results.
- **Commands:** the Umbra entries were removed from `docs/COMMANDS.md`.

## Documentation: DyCon v4.2 (2026-12-15, afternoon)
**Requested by the user:** "update all the documentation with v4.2 data and functioning", and add the v4 ablations,
repeated on v4.2, to the to-do list.
- `docs/TECHNICAL_REPORT.md`:
  - new §23 (how v4.2 works, results at radius 0.1 and 0.2, homogeneity, cost, reading, and the 15 v4 tests to repeat);
  - a summary note;
  - §21 open problems: v4.2 ablations, v4.2's shared resource targets, Magnet2 standby, Umbra1 aborted;
  - the file map.
- `docs/ALGORITHMS.md`: §14 v4.2 card; contents list; Umbra1 marked aborted.
- `docs/COMMANDS.md`: section "DyCon v4.2 (2026-12-15)"; RAM guard at 55 GiB; `chain_v42_K6.sh` marked historical.
- `docs/DYCON42_FEASIBILITY.md` §9; `dycon42/README.md`, `dycon42/CHANGELOG.md`.
- **Status (user):** Magnet2 on standby / work in progress, with no changes (`dycon_mag2/README.md`); Umbra1 aborted (`dycon_umbra1/README.md`).
- **New measurement:** v4.2 same-target pairs 0.32, of which 0.29 on resources (v4 0.17): v4.2's gain does not come from more complementary targets.

## DyCon v4.2: rename of v6 (2026-12-15)
- Paired S5 test, 3-round explicit-job run vs v4 on seeds 1001-1011: 150.7 vs 143.2 (+7.5, p = 0.23), NOT_WORSE →
  renamed as the user asked. DyCon v6 → **v4.2 latent** (latent jobs; tag `tr_A_v42_latent`), v6x → **v4.2** (v4's explicit jobs, 3 fixed rounds; tag `tr_A_v42`), package `dycon6` → `dycon42`, `results_v6` → `results_v42`, config section `v6:` → `v42:` (old configs with `v6:` still load). Names in older text, quotes included, were updated by `scripts/oneoff/rename_v6_to_v42.py`.
- Magnet2 (`tr_A_mag2`, 2 seeds): failed (S5 15.2; the field collapses flat in the first 100k steps, agents idle);
  diagnosis and two probes in `r_evals/mag2_field_20261214/diag/`.
## Magnet2, v4.2 latent memory fix, RAM guard (2026-12-14, afternoon)
- **Incident:** three v4.2 trainings filled the 62 GB host at 10:59 and the host froze (hard reboot at 12:30).
- **RAM guard** `scripts/host_ram_guard.sh` (host): above 50 GiB it kills every chain and training in the container,
  logs `RAM GUARD TRIGGERED` and exits. The user reboots by hand. Probe `scripts/ram_probe.sh`.
- **v4.2 latent / v4.2:** exactly 3 rounds (as v4) and float16 replay windows (19.5 KB per window against 56 KB); `dycon42/paired.py`.
- **Magnet2** (`dycon_mag2/`): learned field grounded in the rule rewards, no residual, field-only A-QMIX head.
  Report script `r_evals/mag2_field_20261214/compare.py` (learned vs reality field).
- `scripts/chain_arm.sh`: `CHAIN_SEEDS`, `CHAIN_K_OUT`. `dycon4/compare.py`: `results_mag2`.
- Sequence `scripts/chain_20261214.sh`: Magnet2 (3 seeds) → report; v4.2 with 3 rounds (6 seeds) → paired decision.

## DyCon v4.2, Mag1 12 seeds, plan analyses (2026-12-14)
**Requested by the user** (2026-12-13).
- **DyCon v4.2** (`dycon42/explicit.py`, `dycon42/config/v42.yaml`): v4.2 latent's belief-row consensus with dynamic rounds on v4's
  explicit jobs and v4's decoding. Chain `dycon42/scripts/chain_v42_K6.sh`, 6 seeds (`results_v42/tr_A_v42_K6`). Fix in
  `dycon42.agent.v42_losses` (masked jobs); v4.2 latent unchanged.
- **Mag1, 12 seeds:** `dycon_mag1/scripts/chain_mag1_12.sh` -> `+mag1A` (tr_A_mag1's 6 seeds + 1013-1023), 2 outliers
  removed, `results_mag1/mag1_12_compare_S5.txt`.
- **Analyses:** `r_evals/v5fl_plan_vs_behaviour_20261214/` (does the agent go where the plan points; same-target pairs by
  kind of target), `r_evals/mag1_plan_20261214/` (Mag1's plan diversification), `r_evals/v42_latent_decoder_20261213/`.

## DyCon v4.2 latent, problem-list updates (2026-12-12)
**Requested by the user.**
- **New package `dycon42/`** (DyCon v4.2 latent): belief-row consensus with softmax certainty, max fusion per agent, dynamic
  rounds by default (`v42.fixed_rounds` for a fixed count), public decoder, `L_job` / `L_pred` / `L_int`. It is a patch
  layer over `dycon5`; results go to `results_v42/` (git-ignored). Design and notes: `docs/DYCON42_FEASIBILITY.md`.
- **`dycon/strategy.py`, `dycon/dashboard.py`:** v4.2 latent recordings (claim tables `B_job` / `B_cert` / `B_src` / `B_slot`)
  are shown as the agents x agents matrix. The diagonal is at 100 % with a "←l" badge when a teammate decided the job;
  round 0 / after the rounds; the GIF shows the scene next to the matrix. Older recordings are unchanged.
- **`dycon4/compare.py`:** also finds runs in `results_v42/`.
- **Chain `dycon42/scripts/chain_v42_latent.sh`:** 12 seeds after the campaign, with a gate after 3 seeds (problem 3). Commit 3
  by `scripts/host_v42_latent_commit.sh`. `scripts/host_final_commit.sh` now also commits `dycon`, `dycon5` and `dycon42`.
- **Technical report §21:** problem 1 answered (auxQ); new open problem "agents are penetrable in training".

## DyCon_Mag1, DyCon_Umbra1, auxQ arm, final comparison report (2026-12-11)
**Requested by the user.**
- **New packages:** `dycon_mag1/` (MAGNET, main arm) and `dycon_umbra1/` (UMBRA-lite V0). Both are patch layers over `dycon5`; no other package is edited. Results go to `results_mag1/` and `results_umbra1/` (git-ignored). See their READMEs and technical report §19–20.
- **`dycon4` 4.7.0:** the auxQ arm (problem 1) and `dycon4.final_report`; see `dycon4/CHANGELOG.md`.
- **`scripts/chain_arm.sh`:** a generic 6-seed chain with a shared training lock (at most 3 trainings at once).
- **`docs/figures/make_workflows.py`:** workflow diagrams of v4, v5, Mag1 and Umbra1.
- **Docs:** technical report §16–22, `ALGORITHMS.md` §7.3 / §11 / §12, `COMMANDS.md`; the MAGNET and UMBRA documents marked implemented.

## Strategy matrix for DyCon v4; `job_names`; v5 package (2026-12-07)
**Requested by the user.**
- **`dycon/strategy.py`:** `job_names(cfg)` (the 5 v4 job names, None for latent roles and for v5), letters R G B I S, `temperature_rgb` and `ink` helpers. Recordings of v4 runs name the jobs instead of the rough 3-label match.
- **`dycon/export.py`, `dycon/dashboard.py`:** for v4 recordings each matrix cell shows the argmax letter and its probability, coloured by the role colour blended toward grey by 1 − p; the page legend uses outlined swatches; the policy GIF labels agents with the job names. v1 / v2 output is unchanged.
- **`dycon5/`** (new package, DyCon v5): see `dycon5/CHANGELOG.md`.
- **Housekeeping:** the `handoff/` folder was removed (user); `results_v5/` is git-ignored.

## Run names may start with "+"; technical report §4.4 on the two learners (2026-12-02)
**Requested by the user.**
- **`dycon/config.py: check_tag`** accepts one leading `+`, for example `+v4A_std`. "+" marks a confirmed run instead of a test run `tr_...`. Everything else is unchanged.
  - The pages send run ids with `encodeURIComponent`, so `+` survives in URLs.
- **`docs/TECHNICAL_REPORT.md` §4.4:** the stock COPA `QLearner` against the DyCon learner: what is the same, what differs, and the measured effect on A-QMIX (−4.6, p = 0.37). `docs/ALGORITHMS.md` §9 links to it.
- **Tests:** `dycon4/tests/test_outliers.py: TestPlusTags`.

## Final evaluation on the multi-invader sets; optional run order in the eval export (2026-12-02)
**Requested by the user** (evaluation chain `dycon4/scripts/chain_evals.sh`).

**`dycon/final_eval.py`:**
- `S5_inv2` / `S5_inv3` are accepted final-evaluation sets.
  - The invader count is taken from the set (`n_invaders_of`) before the environments are built.
  - S3 / S4 / S5 give 1, so they are unchanged.
  - The results land in `evals/S5_inv3_best_*/eval.json`, which the eval dashboard, `export_evals` and `dycon4.compare --set S5_inv3` read.
- New `--max_parallel N`: seeds evaluated at once. The default is unchanged: `assumptions.max_parallel_runs` = 5.

**`dycon/export.py: export_evals(..., order=None)`:**
- Boxes, table rows and legend follow the given run tags. `dycon4.eval_groups --order input` uses this, for example for growing observation radius.
- `None` keeps the alphabetical order, so the dashboard's Save is unchanged.

**Tests:**
- the final-eval sets and the invader count;
- the run order of the export.

## Final-evaluation dashboard: one mean ± std training graph, named save folders in `r_evals/` (2026-12-01)
**Requested by the user.**
- **One training graph with every evaluated run:**
  - mean ± std over seeds per run, with a legend;
  - one circle per run at the mean best policy (mean step, mean score of the seeds' `best_val.json`);
  - placed after the box plot and the tables, before the per-evaluation cards.
- **Save asks for a folder name** and writes everything to `r_evals/<name>/`: box plots, table and `training_curves.png` / `.csv`.

**`dycon/eval_dashboard.py`.**
- **Page:**
  - new `runCurves` / `drawCurves` (seeds aligned on their common checkpoints);
  - the Save button prompts for the name: letters, digits and `. _ -`; an existing name is refused.
- **Server:**
  - `save_folder()` validates the name (400 if invalid, 409 if the folder exists);
  - `give_to_owner()` chowns the new folder to the owner of `r_evals/`, because the dashboard runs as root in the container.
- **Fix:** the page kept one evaluation per run *name*. A seed merged in from another launch (`tr_AQMIX1` seeds 1007 / 1009, also named `tr_AQMIX_s79/…`) was then counted twice: 12 seeds instead of 10, mean 112.3 instead of 113.8. It now keeps the newest evaluation per seed **folder**.

**`dycon/export.py: training_curves_export`.**
- Draws the same mean ± std graph, with the legend and one circle per run.
- `training_curves.csv` holds rows `run, n_seeds, env_steps, mean, std, row` (`curve` / `mean_best`).

**Also:**
- New folder `r_evals/` (with a README), added to the root `.gitignore`.
- `tr_AQMIX1`, `tr_AQF2` and `tr_COPA2` were copied from `results/` to `results_v4/` (identical files), so the v4 dashboard shows every important run.

**Tests:** the save-folder rules, the page order and prompt, and the per-seed-folder duplicate check; the export's mean / std / mean-best rows.

## Several invaders at once: evaluation sets `S5_inv2` / `S5_inv3` (2026-11-30)
**Requested by the user:** evaluate the trained policies (COPA, A-QMIX, A-QMIX-full, DyCon v4) with 2 or 3 invaders at the same time. No retraining. `copa/` is not edited.

**`dycon/env/multi_invader.py: MultiInvaderScenario`** (a subclass of `DynamicScenario`).
- **Invaders:** landmarks 8 and 9 are extra invaders. They behave exactly like COPA's: size 0.03, start on the 1.42 circle, 0.05 sim per step to home, and each has **its own** 1–10-step respawn timer.
- **Reward:** COPA's rule over a list of invaders, in COPA's order (breaches −4, then the first catch +4 and return, then pick-up, then delivery).
- **Masks and entity features** grow to N + 8 + extra.

**`dycon/env/dynamic_env.py`.**
- It builds that scenario when `env.n_invaders > 1` (new config key, default 1; mode A only).
- With several invaders, catches and breaches are logged per invader.
- The join / leave code moved to `_composition_step`; behaviour is unchanged.
- **S5 rewards of an existing checkpoint are identical**, checked on 8 scenarios.

**`dycon/scenarios_multi_invader.py`.**
- **Sets:** `S5_inv2` and `S5_inv3` are the 1,000 S5 scenarios plus `extra_invaders` start positions. They are drawn with COPA's sampler formula, seeded by `env_seed`, and stored once with their hash in `MANIFEST.json`.
- **`--check`** regenerates the sets in memory and compares them with the stored files.

**`dycon/evaluate.py`:** sets `env.n_invaders` from the evaluated set (sets with different counts must be evaluated separately).

**Tests (`tests/test_multi_invader.py`):**
- the sets are stored and reproducible;
- shapes, and team reward = logged event rewards;
- a breach and a catch of two different invaders in the same step;
- one invader still builds the plain scenario.

## Final-evaluation dashboard: training curves of the selected runs (2026-11-30)
**Requested by the user:** a graph of the reward during training of the selected runs, with each best policy marked. It is placed after the box plot and before the per-evaluation box plots, and is also saved with the box plots.

**`dycon/eval_dashboard.py`.**
- **`training_curve(logdir, eval_id)`:** reads the run's `val_history.csv` (the greedy reward on the Val scenarios at every checkpoint, the curve the best policy is chosen on) and `best_val.json` (the best policy; without it, the highest point).
- **New route `/api/curves?ids=…`.**
- **New card "Training: Val reward of the selected runs"**, between the comparison card and "Selected evaluations":
  - one line per seed, coloured like its run's box;
  - a small circle at each seed's best policy;
  - the x axis in millions of steps.

**`dycon/export.py: export_evals`.** The Save button also writes `training_curves.png` (same colours and circles) and `training_curves.csv` (`run, seed, env_steps, val_reward, is_best`).

**`dycon4/compare.py`.**
- Tables are now **tier lists**: rows sorted by mean reward, best first, with a rank column.
- `--order input` keeps the old order.
- Seeds listed in `dycon4/config/excluded_seeds.yaml` are left out of the statistics and shown as `EXCLUDED`.

**Tests:**
- `tests/test_eval_dashboard.py`: the curve and best point, the path checks, and the card order;
- `tests/test_dycon_export.py`: the curve export with one best row per seed;
- `dycon4/tests`: the tier-list order.

**Checked in a real browser** (headless Chrome, no script errors) on `results_v4/`.

## v2 defaults: plan losses off, 5 seeds (5 at a time), `evaluate --eps`, campaign `scripts/chain_v2.sh` (2026-11-25)
**Why (user).** In the ablation (`results/ablation_study.log`, S5, 3 seeds) the arm without L_div / L_cap
(`tr_A_abl_noplan`, 129.0 ± 13.2) was the best. It was also the only arm whose plans carry roles: role entropy
0.23–0.39 and team role entropy 0.88–0.90, while with the losses the rows stay uniform (1.10 = ln 3). It becomes
the default ("v2").
- **`dycon/config/dycon.yaml`:**
  - `loss.lambda_div` / `loss.lambda_cap`: null (calibrated) → **0.0**. The calibrated weights stay in
    `assumptions.lambda_*_A/_B`; turn them on with `--lambda-div 0.087 --lambda-cap 0.024` (mode A) or
    `0.10 / 0.029` (mode B).
  - `seeds`: [1001, 1003, 1005] → **[1001, 1003, 1005, 1007, 1009]**.
  - New `assumptions.max_parallel_runs: 5` (6 DyCon runs at once = OOM).
- **`dycon/run_seeds.py`:** `--max_parallel` defaults to `assumptions.max_parallel_runs`; the header line prints it.
- **`dycon/final_eval.py`:** the seeds of a launch are evaluated at most `max_parallel_runs` at a time (were all at once).
- **`dycon/evaluate.py`:** new `--eps E`, the test-time consensus step size, written to `summary.json` as `eps`.
  - `--eps 0` keeps every message (c, ψ, plan copies; M7 unchanged) and removes only the averaging of the plan
    copies (`consensus.py`: L = base).
  - `--K 0` removes the messages too. Together they separate "communication" from "consensus".
- **Unchanged:** existing runs (each reloads its own `effective_config.yaml`), `--legacy`,
  `dycon_train_old.sh` / `_OPM.sh`.
- **Docs:** `docs/COMMANDS.md` §1 / §9, `dycon/README.md`, `scripts/dycon_train*.sh` headers, CLI help.
- **Tests:**
  - Plan-loss tests that check the calibrated weights now set `lambda_div` / `lambda_cap` null explicitly (`PLAN_ON`).
  - New checks: v2 defaults (λ = 0, 5 seeds, max_parallel 5), the run_seeds header, and `evaluate --eps 0` vs
    `--K 0` (`test_final_eval.test_eps_knockout`).
  - Full suite: 327 tests OK (4 skipped).
- **Results moved (user):**
  - A-QMIX seeds 1007/1009 (`tr_AQMIX_s79`) were merged into `results/tr_AQMIX1`, and `tr_AQMIX_s79` was removed.
  - The idle leftover processes of `tr_Bego_old2_OPM` seed 1003 were killed.
- **Campaign `scripts/chain_v2.sh`** (log `results/chain_v2.log`, started 2026-11-25 13:53). Status:
  `docs/V2_STATUS.md`.

## `docs/TECHNICAL_REPORT.md`: technical report (2026-11-24)
**What (user).** One document with the full math of DyCon, COPA, A-QMIX and A-QMIX-full; observations, reward,
mixer and losses; mode A vs B; old vs new training; the evaluation protocol; current results, training cost and
the investigation leads, focused on the role of the consensus against A-QMIX.
- Documentation only: no code, configuration or run changed.
- Every number was recomputed from `results/` on 2026-11-24 (S5 evaluations, `val_history.csv`, `metrics.csv`,
  `progress.json`).
- New finding recorded there (§10.4): in every new-training run (modes A and B, all seeds) the plan rows stay
  uniform (role entropy ≈ ln 3 for the whole run). The role consensus therefore carries no information in the
  new training; the old training's plans sharpen (entropy ≈ 0.07). Proposed ablations: `--K 0`,
  `--no-q-read-psi`, `--lambda-div 0 --lambda-cap 0` (§14.4).

## `--invader-psi` and `scripts/dycon_train_OPM.sh`: the invader in ψ, read by the Q-head (2026-11-23)
**What (user).** The old training (`--legacy`) plus one option, so that a teammate that does not see the invader still knows where it is. The "own history" memory idea was dropped by the user (no training slowdown).
- **ψ** = [W_psi e (d_psi = 8); report (seen, x, y, age / `assumptions.invader_age_scale` = 10)] in every round message.
  - The report is the agent's own sighting: mode A uses `m[i, N+7]` and the invader entry of `e` (global sim units, multiplied by the agent's own mask); mode B + `--ego` uses the invader track `ob_tok[i, N+7]` (global p / L, track age).
  - Otherwise it is the freshest report received directly in this step's rounds (age + message delay). It is relayed round by round, up to K hops. There is no memory across steps.
- **Q-head:** `q = W2 relu(W1 [h; z; c] + W_inv [seen; pos − own pos; age])`. `W_inv` has no bias and is created in a forked RNG, like `q_ctx`.
- **Consensus:** `PlanConsensus(d_extra=4)`. `g_theta`, the attention key and `phi_w` take 12 numbers; `W_psi` still outputs 8. With the option off, the shapes and outputs are as before.
- **Config:**
  - `model.invader_psi: false`, CLI `--invader-psi` / `--no-invader-psi`; allowed with `--legacy`;
  - mode B needs `--ego`;
  - baselines get the DyCon-only notice;
  - `load_run_config` reloads runs without the key with it off;
  - the report row and the `[invader-psi]` banner in the training log.
- **M7:** `dycon_comm` uses `config.psi_size(cfg)`, so the 4 extra numbers are counted.
- **Logged:** `inv_report_frac` (share of active agents holding a report, replayed windows); `inv` in the log line.
- **`scripts/dycon_train_OPM.sh`** = `dycon_train_old.sh` + `--invader-psi` (left out if `--no-invader-psi` is given). It keeps 7.5M steps and the 1.13 m cone.
- **Tests:** new `tests/test_dycon_invader_psi.py`, 10 tests:
  - the off agent is unchanged;
  - the on shapes;
  - relay over K = 1 / 2 rounds in a chain;
  - own sighting versus a delayed report;
  - no report gives the plain Q-head, and an unseen invader cannot move any Q;
  - the mode B-ego sighting;
  - CLI / validation / reload / notice;
  - M7;
  - a legacy CPU update in A and B-ego (finite, `inv_report_frac`, gradient on `W_inv`);
  - the script.

  `test_dycon_leak` also checks the option in modes A and B + ego.

## Old DyCon training script, Save buttons, no radio links in baseline GIFs (2026-11-22)
**`scripts/dycon_train_old.sh` / `--legacy` (`training.legacy`, user).**
- What it is: `dycon_train.sh` plus `--legacy`, i.e. the DyCon training as it was before the role-complementarity work of 2026-11-19..21.
- Settings forced off: plan losses (λ_div / λ_cap / λ_ent 0, gate none), coherence reset, ψ read, acc margin, id embedding. An explicit flag that switches one of them on is refused.
- Code skipped entirely, not weighted 0: the plan terms, `plan_entropy_frac`, the role statistics (M3, same role, overlap, role mass), the gradient-ratio measurement, the PlanGuard and the drift tables.
- Unchanged: the default steps (7.5M) and the mode-B cone (1.13 m).
- `diagnose_plan` tolerates legacy checkpoints.
- **Result:** the trained weights are identical to a current run with every plan option off (test `test_no_plan_work_and_same_weights`).
- **Measured** (mode A, 3 seeds, train-only, 60k steps each, nothing else running; iterations 10→50):

  | | s / iteration | first iteration | CPU (3 runs) | RAM (PSS) | GPU memory |
  |---|---|---|---|---|---|
  | `dycon_train_old.sh` | 2.01 | 21 s | 362 % | 6.1 GB (max 7.1) | 5.0 GB |
  | `dycon_train.sh` (current defaults) | 2.16 | 63 s | 347 % | 7.0 GB (max 8.4) | 4.9 GB |

**Save buttons (files under `results/` only; user: seeds and steps chosen from a menu).** New `dycon/export.py`.
- **Training dashboard, "Save…":**
  - routes `/api/export_options`, `/api/export?runs=&steps=` and `/api/export_status?id=`;
  - the export runs in a separate nice-10 process, one thread;
  - output in `results/<TAG>/exports/<date_time>/`:
    - reward mean ± std over all seeds (CSV + PNG);
    - per seed, the GIFs of the first and of the best policy (dashboard renderer, strategy test scene; `last` for train-only runs; COPA / A-QMIX checkpoints with `mac.th` are found too);
    - per (seed, step), the strategy matrix (PNG: role over time, D_t, letter matrix at 6 steps; CSV: every held plan entry);
    - `manifest.json` and `status.json`;
  - `exports` is never taken for a run folder.
- **Eval board, "Save":** `/api/export?ids=&boxmode=` writes to `results/exports/eval_<date_time>/`:
  - `boxplot_<metric>.png` for every metric (same Tukey boxes, per run or per seed);
  - `table.csv` + `table.png` (the comparison table, same numbers as the page);
  - `manifest.json`.
- **Checked on real runs:**
  - `tr_A2`: 1 seed, 2 steps, 23 s, through the live HTTP routes;
  - the `tr_A2` evaluations;
  - the test exports were deleted afterwards.

**Baseline GIFs:**
- `render_frame(..., links=False)` draws neither the radio links nor their legend entry, and `rollout_frames` passes `links=method.dycon`.
- So COPA / A-QMIX / A-QMIX-full GIFs (dashboard, `final_eval`, `policy_gif.sh`, export) show no communication. Checked on `tr_COPA1` and `tr_AQMIX1`: 0 link pixels; the DyCon GIF still has them.

**Tests:**
- new `tests/test_dycon_legacy.py` (5) and `tests/test_dycon_export.py` (7);
- `test_dycon_dashboard`: no link pixels with `links=False`, and baseline rollouts without links.

**Note:** the machine rebooted at 19:31 (container exit 137). That stopped `tr_A_oldsetting` (~5.7M / 7.5M) and `tr_B_oldsetting` (~5.4M). There is no resume feature: their checkpoints are kept.

## `--q-read-psi`: the Q-head reads the ψ received from teammates, ON by default (2026-11-21)
**Default on (user, same day):**
- `model.q_read_psi: true`; `--no-q-read-psi` switches it off (the brief Q-head exactly).
- `load_run_config` reloads runs saved without the key with it off, so `tr_A1` / `tr_Bego1` and every earlier checkpoint load as trained (tested).
- Consequence: the 'off' / 'div' / 'div+cap' presets all include the read. The earlier `tr_A1` / `tr_Bego1` runs were trained without it, so they are not like-for-like 'off' runs any more.
- Test: `test_old_runs_reload_without_reader`; `test_cli` covers the default and `--no-q-read-psi`.

**Why:** in the plan diagnostic, failed defences were mostly "nobody had seen the invader" (mode A) or "seen and assigned, still failed" (B+ego). Without this option a teammate's ψ_l (= W_ψ e_l, 8 floats, already in every message) reaches a receiver only inside the plan consensus (g_θ proposals, attention keys), i.e. at most as a role change. The Q-head was `MLP([h_i; z_i; c_i])`, with h_i the GRU over the agent's OWN observations.

**What:** new `model.q_read_psi` (CLI `--q-read-psi` / `--no-q-read-psi`, DyCon only; a baseline given the flag prints the notice).
- New `dycon/modules/inbox_read.py` `PsiReader`: multi-head attention from h_i over the `[c_l; ψ_l]` of the senders heard this step.
  - "Heard": delivered in at least one consensus round, from a sender active when sending, with radio loss and delay applied as in the consensus.
  - An agent that heard nobody gets a zero context.
- The context enters the Q-head's first layer: `q_head[0]([h;z;c]) + W_ctx·ctx`, where W_ctx has no bias. With a zero context, the Q-head is exactly the plain one.
- New assumption `q_read_dim: 32` (context size, over `model.n_head` heads).
- The reader and W_ctx are created only when the option is on, in a forked RNG: every other module starts from the same weights, and with the option off the agent is unchanged.
- Nothing new is sent: messages and M7 bytes are unchanged.
- No memory: the context is not fed to the GRU (user decision).
- Whether ψ learns to carry, e.g., the invader's position is left to training: the TD gradient reaches the sender's W_ψ and encoder through ψ.

**Tests:**
- New `tests/test_dycon_q_read.py`:
  - off = former parameters, on = same initial weights;
  - W_ctx = 0 gives the plain Q;
  - only heard senders count, and an unseen and unheard agent never changes another agent's Q;
  - the heard mask over rounds and sender activity;
  - zero context and no NaN when nobody is heard;
  - radio delay;
  - the learner's TD gradient reaches the reader, W_ctx and W_ψ;
  - the CLI flag and notice.
- `tests/test_dycon_leak.py`: a new A and B check with the option on (global perturbations leave actions unchanged).

**Smoke** (compiled training, `--train-only`, seed 1003):
- A and B+ego to 25k steps: no NaN.
- Side by side with the default to 60k: no measurable steady-state cost (91 s vs 95 s for iterations 10→50), plus about 40 s more compilation at start.

## Plan losses ON by default, v2 "sharp" formulation, calibration, guard and drift logging (2026-11-21)
**New defaults (DyCon only; baselines unchanged):**
- L_div and L_cap are on, gated on the invader (`--div-gate invader`), with a linear warm-up over 0.25 of the total steps (1.875M in a 7.5M run) and the coherence reset on pickups/deliveries on.
- Weights are "auto": `loss.lambda_div` / `lambda_cap` are `null`, which picks `assumptions.lambda_<term>_A` or `_B` by observation mode. An explicit flag overrides them.

**v1 (hinge form) was dropped the same day.**
- Its check run showed uniform plan rows satisfy both hinge losses for free: a uniform row has inner product 1/m = τ, and capacity sums n/m stay under the bound.
- Over 1.75–2.0M, λ·L_div was 0.03 % of L_TD in mode A and 0.001 % in B+ego, and the role entropy went to ln 3.
- The v1 loss stays available as `--div-form hinge` (with τ = 1/m it is exactly the old loss).

**v2 formulation (`dycon/modules/losses.py`):**
- `--div-form sharp` (default): L_div and L_cap act on straight-through one-hot rows. The forward pass uses `one_hot(argmax P)`; the backward pass uses the softmax gradient.
  - With τ = 0 (default), L_div is the mean over j ≠ l of ⟨R[j], R[l]⟩ on each agent's own copy, gated.
  - L_cap keeps only the upper bound `ceil(cap_max_frac · n)`.
- New `--div-temp T` (default none): the backward pass goes through softmax(L / T) instead of P = softmax(L / T_r). The forward value is unchanged.
- New `--lambda-ent λ`: L_ent is the mean row entropy H(P[j]) / ln m over held rows, gated and warmed up. The default is 0 (off) for the first test; `null` selects the calibrated value.
- Tests:
  - uniform rows cost > 0;
  - complementary one-hot rows cost 0;
  - identical one-hot rows cost the maximum;
  - the straight-through gradient is non-zero;
  - permutation invariance holds for sharp L_div, L_cap and L_ent (the hinge tests are kept).

**Diagnostic before calibration (no training; `dycon/diagnose_plan.py`, `scripts/diagnose_plan.sh`, results in `docs/diagnosis_plan.md`).**
- Runs on the 'off' runs `tr_A1` / `tr_Bego1` at 5M and 7.5M (there are no 10M runs), 64 val episodes.
- **The plans were already sharp, not near-uniform:**
  - mean row entropy was 0.002–0.09 of ln 3 (A) and 0.10–0.27 (B+ego) at the execution T_r;
  - near-uniform steps: 0–0.1 %.
- **Invader-active steps:**
  - all agents share the same dominant role in 17–43 % of steps in A (84 % in seed 1001 at 7.5M) and 6–14 % in B+ego;
  - sharp pairwise overlap was 35–88 % (A) and 23–32 % (B+ego).
- **Failed defences:**
  - A: mostly "nobody had seen the invader" (103–129), with "seen but no defender assigned" at 0–5 (66 in seed 1001 at 7.5M);
  - B+ego: unseen 29–42, seen but unassigned 1–11.
- **L_MI** is on (`use_mi`, λ_m = 0.001) and its weight is unchanged. L_MI is 0.26–0.85, so λ_m·L_MI is 0.006–0.024 % of L_TD.

**Calibration (first 100k steps; 3 seeds per mode; every plan term logged but off).**
- Rule: λ = target · |L_TD| / L_term, with targets 7.5 % (div), 3.75 % (cap) and 4 % (ent).
- Measured means:

  | Mode | \|L_TD\| | L_div | L_cap | L_ent |
  |---|---|---|---|---|
  | A | 0.761 | 0.655 | 1.215 | 0.999 |
  | B+ego | 0.833 | 0.621 | 1.089 | 0.999 |

- **New `assumptions`:** A: `lambda_div_A` 0.087, `lambda_cap_A` 0.024, `lambda_ent_A` 0.031; B: 0.10, 0.029, 0.033.
- The v1 values (A 0.82 / 0.23, B 2.25 / 1.25) are superseded.
- **Gradient side.** Per unit weight, ‖∇L_term‖ / ‖∇L_TD‖ on the plan head over the same steps (medians):

  | Mode | L_div | L_cap | L_ent |
  |---|---|---|---|
  | A | 281 | 1550 | 17 |
  | B+ego | 1230 | 6660 | 89 |

  On the sharp-row 'off' checkpoints (5M / 7.5M) it is L_div 1.8–62, L_cap 3.7–194 and L_ent 2.5–28. The straight-through gradient does NOT vanish on sharp rows, and `--div-temp 1.0` changes it by less than 20 %.

**Check run (200k steps, seed 1003, new defaults; warm-up factor 0.107 at 200k; mean over 150–200k).**

| Run | L_div value | L_div grad | L_cap value | L_cap grad |
|---|---|---|---|---|
| A, div_temp none | 0.55 % | 58 % | 0.23 % | 75 % |
| A, div_temp 1.0 | 0.56 % | 63 % | 0.25 % | 84 % |
| B+ego, div_temp none | 0.61 % | 360 % | 0.28 % | 489 % |
| B+ego, div_temp 1.0 | 0.61 % | 258 % | 0.28 % | 359 % |

- At full λ (no warm-up) the value ratios are about 5.2–5.7 % (div) and 2.2–2.6 % (cap).
- With the warm-up, every term is still below 1 % of |L_TD| at 200k.
- `plan_entropy_frac` was 1.00 throughout (rows uniform at initialisation). The 'off' runs are equally uniform until about 1M (A) or 2M (B+ego) steps.
- At 200k, T_r is still about 0.98, so the div_temp none / 1.0 difference there is single-seed noise.

**Guard and drift (`dycon/learner.py` `PlanGuard`, `dycon/train.py`):**
- New logged stats:
  - `plan_entropy_frac`;
  - `div|cap|ent_frac_td` (value ratio);
  - `div|cap|ent_grad_frac_td` (plan-head gradient ratio, every `assumptions.grad_frac_every` = 100 updates);
  - `div_above_1pct` after the warm-up.
- **Entropy warning:** fires when `plan_entropy_frac` > 0.9 for more than 100k steps. It counts only after the warm-up; counting from step 0, it fired at ~101k in every check run without meaning anything.
- **Drift table:** printed at 1M and at the end of training, with `DRIFT` outside 1–30 % of |L_TD|. New `dycon/plan_ratios.py` / `scripts/plan_ratios.sh --run TAG [--at 1000000 last]` prints the same table from any run's `metrics.csv`.
- **Gradient ratios use separate forward passes**, one per term, in a forked RNG.
  - The first version reused the update's graph (`autograd.grad(retain_graph=True)`). Under `torch.compile` (fast math) it crashed with "donated buffers", and with donation disabled it gave NaN gradients in the update that followed (B+ego, update 201).
  - The new version leaves the training numbers unchanged (test `test_grad_ratios_leave_training_unchanged`) and costs about 3 % extra training time.

**Presets:**
- off: `--lambda-div 0 --lambda-cap 0 --lambda-ent 0 --div-gate none --no-coh-reset-on-events`;
- div: `--lambda-cap 0`;
- div+cap: the defaults.

**Files:**
- `dycon/modules/losses.py`, `agent.py` (`aux['L']`), `rollout.py`, `learner.py`, `config.py`, `config/dycon.yaml`, `train.py`;
- new `plan_ratios.py`, `diagnose_plan.py` and their scripts;
- `docs/COMMANDS.md` §9, `dycon/README.md`, `commands.py`;
- tests in `tests/test_dycon_plan_losses.py`.

## Default 7.5M training steps; `dashboard.sh --run` replaces `--tag`; results/ emptied (2026-11-21)
- **Default steps:**
  - `training.total_steps` is 7,500,000 (user; the brief's value was 5,000,000).
  - With no `--freeze-schedules-at`, epsilon, T_r and the loss warm-up end at 7.5M as well (they follow `total_steps`, as before).
  - Saved runs keep their own value. `test_brief_values` was updated; docs: `COMMANDS.md` §1, `train.py` docstring, README speed note, `README-Values.md`.
- **Dashboard flag:**
  - `bash scripts/dashboard.sh --run <TAG>` (and `python3 -B -m dycon.launch_dashboards` / `dycon.dashboard`, `scripts/dycon_dashboard.sh TAG`) selects the launch to show. `--run TAG/<method>/seed<N>` shows that run's launch, with a notice.
  - `--tag` is removed from these commands: argparse refuses it.
  - The training `--tag` (`dycon_train.sh`, `run_seeds`, `dycon.train`) is unchanged.
  - New helper `dashboard.launch_of`; tests in `test_dycon_launcher.test_run_flag`.
- **`results/`:** every previous run folder was deleted at the user's request (T_run*, T15_*, T_10M_s1003 and the early-November toolkit folders). Only the dashboard state files `.dashboards.json` / `.eval_dashboard.json` are left.

## Train-only runs, CPU display, train-only dashboard page, policy GIF command, blue eval page (2026-11-20)
**`--train-only`** (new `training.train_only: false`; flag of `dycon.train`, forwarded by `dycon_train.sh`, any method).
- **Switched off:**
  - the Val process, with `val_history.csv`, `best_val/` and the strategy matrix (a notice is printed if `--strategy_matrix` is given);
  - the `live/` snapshots, so there are no dashboard GIFs.
- **Kept:**
  - checkpoints;
  - `metrics.csv`, TensorBoard, `progress.json`;
  - `--eval-every`, if given (its worker then serves only the periodic jobs).
- `completed.json` gets `best_val: null` and `train_only: true`. Evaluate with `final_eval.sh --ckpt last`.
- The training numbers are identical to a normal run of the same seed (tested on `metrics.csv`).

**Terminal CPU (train-only launches only).**
- `jobs.CpuMonitor` (psutil) adds to the launcher's status block:
  - per run: the CPU use of its process tree, in % of one core;
  - a `CPU` line: the machine % of all cores and the cores this launch takes.
- `launch.json` records `train_only: true`. Without the flag the block is unchanged.

**Train-only dashboard page.**
- `bash scripts/dashboard.sh --train-only` opens `/train_only`, with no TensorBoard and no GIF rendering.
  - One card per train-only launch of `results/`, stacked (running first, then newest).
  - Each card has a per-seed status table (progress, steps/s, ETA) and a reward chart.
- The main page no longer follows train-only launches (`latest_launch(include_train_only=False)`; `final_eval`'s default launch is unchanged). It links to the new page instead.
- `RenderScheduler` never renders GIFs for a train-only launch, even with `--tag`.
- `scripts/dashboard.sh` opens only the URLs the launcher wrote.

**`scripts/policy_gif.sh --run TAG[/method/seedN] [--ckpt best|last|STEP]`** (`dycon.render --run`).
- It renders the chosen checkpoint of every seed run on the final-eval GIF episode (S5 #0; `--set` / `--index` / `--count` / `--format` to change it).
- **Choosing the best checkpoint:** the new helper `final_eval.best_checkpoint` reads `best_val.json` and uses the never-rewritten `checkpoints/step_<N>/` copy, so it is safe mid-training.
- **No best yet** (train-only, or before the first Val result): it uses the latest complete checkpoint (`final_eval.finished_checkpoints`) and says so.
- **Output:** `results/<TAG>/dashboard/<method>_seed<N>/policy_<label>_step<N>_<set>_<id>.gif`.
- **CPU priority:** nice 10.
- `scripts/dycon_render.sh` now also works from the host.

**Final eval page** (`eval_dashboard.py`): main colour `#0098FF` (the RGB inverse of `#FF6700`). It is used for the title, the rule under the header, the buttons, the focus and checkbox accents, the tags and the first series colour. The old `#38bdf8` is gone; the backgrounds are unchanged.

**Tests:** new `tests/test_dycon_train_only.py` (14 tests: flag, outputs, identical training, checkpoint choice incl. mid-training, GIF output, CPU monitor and status block, `launch.json`, dashboard following / API / routes / no GIFs, the dashboard started as a script, launcher, eval page colour). Full suite: 276 tests OK (4 skipped).

**Measured (3 seeds × 200k steps in parallel, GPU, scratch runs deleted afterwards).**
- **Normal:** 475–478 steps/s per run, 1,430 in total, 424 s wall.
- **`--train-only`:** 537–546 steps/s per run, 1,627 in total, 376 s wall (+14 % throughput).
- **CPU:** each train-only run used about 1.1–1.3 cores (the main loop; the 8 environment workers mostly wait); the machine was at about 20 % of 20 cores.
- **Reproducibility:** GPU training with fast math (TF32, `torch.compile`) is not bit-reproducible. Two identical normal launches differed for 2 of 3 seeds from their first updates (7th digit), and so did normal vs train-only. On CPU with `--no_fast`, normal and train-only are bit-identical (test).

## Observation-range sweeps, role-complementarity losses, periodic evaluation / plateau test (2026-11-19)
**Audit (before any change).**
- `L_acc` compares the same row j in the copies of two connected agents, `JS(P_i[j] ‖ P_l[j])` (`losses.pairwise_js`). That is plan agreement, not role conformity. Test: complementary rows with agreeing copies cost 0; identical rows with disagreeing copies cost ln 2.
- The consensus round is a per-row attention-weighted average. Agent i receives the others' current rows, but nothing that updates its own row reads them.
- The proposal head `g_theta(e_i, c_j, psi_j)` / `f_loc(e_i)` has no agent-specific input beyond `c` and the observation.

**Mode A radius.**
- `--obs-radius <FRAC|inf>` (→ `env.rho_o_frac`, default 0.1) applies to every method. `inf` = no masking (`m == ms`; fixed tensor sizes).
- `aqmix_full` always uses `ms` and is unaffected.
- `config.sensing_label` (e.g. `A rho=0.5L (3.25 m)`) is shown in:
  - the training log and `assumptions.txt`;
  - the frame top bar;
  - the training-dashboard runs table;
  - `final_eval --list-runs`;
  - `eval.json` (`sensing`) and the eval-dashboard groups.
- The renderers skip the radius circle for `inf`.

**Mode B constant area.**
- `obs.fov_range_m: null` (the new default) = equal area with the 0.1 L disc (`assumptions.modeB_equal_area_radius_frac`). The length √(2A/θ) is computed in `config.cone_range_m` and logged.
- Values: 120° → 1.126 m (was 1.13), 90° → 1.300, 60° → 1.592, 30° → 2.252.
- `--cone-range` is an alias of `--fov-range-m`. Saved runs keep their saved length.

**Losses** (DyCon only; all OFF by default; defaults bit-identical: δ = 0 runs the former L_acc code path):
- `--acc-margin` (L_acc^δ);
- `--lambda-div` / `--div-tau` (L_div on each agent's own copy after K rounds);
- `--lambda-cap` / `--cap-max-frac` (L_cap, permutation-invariant: the same upper bound ⌈f·n⌉ for every latent role, no minimum, no role named);
- `--div-gate invader` (L_div / L_cap only while the invader is active, global `ms`, loss only);
- `--div-warmup-frac` (default 0.25);
- `--coh-reset-on-events` (L_coh off at pick-up / delivery steps; the recorder stores `hold_change` only then);
- `--agent-id-embed` (slot-id embedding in g_theta / f_loc; created only when on).

**New logged scalars (every update).**
- `div_loss`, `cap_loss`, `M3_conflict_rate`, `same_role_frac`, `role_overlap`, `role_mass_r0..r2`;
- `acc_js` with a margin; `lambda_div` / `lambda_cap` when on.
- The training log line (every 10 iterations) also shows the latest td / acc / mi / coh / div / cap losses, M3, same, overlap and s_r.

**Evaluation.**
- `describe()` adds `se`.
- The failed-defence split `def_fail_unseen` / `def_fail_seen_unchased` / `def_fail_seen_chased` / `defense_success_rate_seen` (behavioural readout, no latent role) is in every evaluation row and in `eval.json`.

**10M plateau test.**
- New flags:
  - `--total-steps` (alias);
  - `--checkpoint-every`;
  - `--freeze-schedules-at S`: epsilon, T_r and the warm-up end at S and stay frozen, so the run up to S equals an S-step run (`config.epsilon_at` reproduces the old formula exactly). There is no learning-rate schedule.
- `--eval-every N`: the trainer saves the execution weights to `periodic_eval/step_X/weights/`; the Val worker (new job kind `periodic`) runs the final-eval procedure on the first 200 S5 scenarios. Results go to `periodic_eval/step_X/eval.json`, `periodic_eval.csv` and the `periodic_<metric>` (+ `_se`) tags.
- Post-hoc on existing runs: `dycon.periodic_eval` / `scripts/periodic_eval.sh`.
- Training dashboard:
  - new "Periodic evaluation" card (only for runs with results): box plots against steps, a dashed freeze line, and the slope after the freeze ± SE;
  - the box JS is shared with the eval dashboard (`eval_dashboard.BOX_JS`).
- **Tests:**
  - new `tests/test_dycon_plan_losses.py` and `tests/test_dycon_obs_radius.py`;
  - `test_final_eval` (defence split, periodic during training / post-hoc / dashboard data);
  - dashboard route markers;
  - cone tests updated to the computed length.

## Eval dashboard: box plots instead of histograms (2026-11-19)
- **Cards:** each evaluation card shows one horizontal box plot per metric over its scenarios (each metric on its own scale, with min / max and the median), in place of the histogram PNGs.
- **Comparison chart:** box plots replace the bar chart. The `Box plots` selector picks per run (the scenarios of all its seeds pooled, e.g. n = 3000) or per seed. Mean ± std over seeds is still in the bold table rows.
- **Box definition (Tukey):** box Q1-Q3 (linear interpolation), line = median, diamond = mean, whiskers = furthest value within 1.5 IQR, dots = beyond. Undefined values (success rate without invaders) are skipped.
- **Data:** the new route `/api/episodes?eval=ID` serves the per-scenario values already stored in `eval.json` (`episode_rewards`, `per_episode`). It uses the same folder check as `/img`, and each evaluation is fetched once per page load. Nothing changes in the evaluation itself; the histogram PNGs are still written.
- **Tests:** `test_episode_values`, plus the route and page markers in `test_serve_free_port`.

## Final evaluation: COPA / A-QMIX runs accepted (2026-11-19)
- **Bug:** `final_eval.sh --run <baseline TAG>` stopped with "has no best_val/ checkpoint yet". `checkpoint_dir` only looked for DyCon's `best_val/agent.th`; the COPA-based baselines (copa, aqmix, aqmix_full, copa_without_vi) save `mac.th`.
- **Fix:** `dycon/final_eval.py` accepts either weight file (`WEIGHT_FILES`). Nothing else changed: evaluation, GIF and table PNG already worked for baselines.
- **Test:** `test_checkpoints` covers a baseline `best_val/` with only `mac.th`; an empty one is still refused.

## Final evaluation: best-policy GIF and metric-table PNG in `results/<TAG>/dashboard/` (2026-11-19)

- **Only when the final evaluation runs** (`bash scripts/final_eval.sh --run <TAG>`, `dycon.final_eval`, `dycon.evaluate --run`), two outputs are added:
  - **`results/<TAG>/dashboard/<method>_seed<N>/best_policy.gif`, one per seed:**
    - one greedy episode of the evaluated checkpoint (best_val by default; `policy_last.gif` / `policy_step<N>.gif` otherwise);
    - always on the same stored scenario, S5 #0, 145 steps (new `assumptions.final_eval_gif_set: S5`, `final_eval_gif_index: 0`), so seeds and runs are comparable;
    - rendered by each seed's evaluation process (in parallel) with the dashboard renderer (roles, links, Mode B cones);
    - replaced at each evaluation;
    - visual only: it never selects a checkpoint;
    - a rendering error only prints a warning;
    - `--no_gif` skips it.
  - **`results/<TAG>/dashboard/final_eval_<set>_<ckpt>_<time>.png`:** one image with only the metric tables.
    - Per seed: mean ± std and the pooled success rate.
    - Over seeds: mean ± std of the per-seed means.
    - Per seed 95 % bootstrap CI.
    - The title gives the run, set, checkpoint, episodes, mode (with ego / cone) and the time.
- `eval.json` gains `policy_gif` and `policy_gif_scenario`. Metrics are unchanged.
- **T_run3 re-evaluated:** the per-seed rewards (113.08, 109.29, 108.17) are identical to the previous evaluation.
- Tests in `tests/test_final_eval.py`. Docs: `docs/COMMANDS.md` §5, `docs/eval_metrics.md`.

## Eval dashboard: `--run` filter (2026-11-18)

- `python3 -B -m dycon.eval_dashboard --run <TAG> [<TAG> ...]` (and `bash scripts/eval_dashboard.sh --run ...`) shows only those runs' final evaluations. Seed ids (`T_run3/dycon/seed1001`, as `--list-runs` prints them) also work. Without `--run`, the dashboard shows every evaluation, as before.
- With `--run`, every shown evaluation is pre-selected. Without it, the newest launch is pre-selected, as before.
- A run with no final evaluation exits with code 2 and lists the evaluated runs.
- Docs: `docs/COMMANDS.md` §6 and the ladder, the `--help` list, `dycon/README.md`. Tests in `tests/test_eval_dashboard.py`.

## Mode B cone length default: 2 m -> 1.13 m (2026-11-18)

**What changed**
- `obs.fov_range_m` default is now **1.13 m** (was 2 m; user decision). A 120° cone 1.13 m long has the same area as mode A's 0.65 m circle: (120/360)·π·1.13² ≈ π·0.65² ≈ 1.33 m² (about 3.1 % of the arena). In sim units 1.13 / 6.5 · 2 = 0.348 (about 0.17 L).
- `--fov-range-m` still overrides it. Mode A is unchanged.
- Text updated: `sensing.py`, the `--obs-mode` help, `dycon/README.md`, `docs/agent_perception.md`, `docs/COMMANDS.md`. Examples that pass `--fov-range-m 1.5` explicitly (ladder rung c) are unchanged; the default is now the equal-area cone.

**Existing runs**
- Runs keep the cone they were trained with: `load_run_config` reads the saved `obs.fov_range_m` (2 for mode-B runs made so far), and the checkpoint check compares against that saved value.

**Tests**
- The Mode B observation golden was recorded with 2 m. It is not regenerated: the test (and `tests/modeA_golden.py --write --mode B`) pass `fov_range_m = 2` (`MODE_B_GOLDEN_OBS`), so it still proves the Mode B code path is bit-for-bit unchanged.
- Default assertions updated to 1.13 (`test_dycon_modeB`, `test_dycon_ego`).

## COMMANDS.md, "How to run", `--help` and wrapper scripts

**What changed**
- **New `docs/COMMANDS.md`** and a **"How to run"** section in `dycon/README.md` (with a pointer from the top `README.md`). The exact commands, with placeholders and one example each:
  - training in mode A, mode B, and mode B + `--ego` (seed, steps, `--fov-deg`, `--fov-range-m`);
  - the training dashboard + TensorBoard;
  - final evaluation (list runs, pick by id, checkpoint, set, several runs);
  - the final dashboard;
  - aggregation over seeds;
  - the mode-B diagnostic ladder (a / b / c, each also with `--ego`).
  - Every command exists. None had to be invented.
- **Verified by running each one:**
  - training with `--dry_run` for every documented form, plus one real short mode-B + `--ego` training through the host wrapper;
  - the dashboard + TensorBoard started;
  - `--list-runs`, `--run <TAG>`, `--run <TAG>/dycon/seed<N>`, several runs, `--ckpt last|<STEP>`, `--set D3to5` and the quoted `"D3->5"`;
  - the eval dashboard started; the aggregation ran.
  - Scratch outputs deleted.
- **New `dycon/commands.py`:** the same list, printed at the end of `--help` of every entry point: `dycon.train`, `dycon.run_seeds`, `dycon.evaluate`, `dycon.final_eval`, `dycon.eval_dashboard`, `dycon.aggregate_final_eval`, `dycon.launch_dashboards`, `dycon.dashboard`.
- **Wrappers:**
  - new `scripts/aggregate_final_eval.sh`;
  - `scripts/dycon_train.sh` now works from the host too (it used to run the host's Python, which has no PyTorch);
  - `scripts/dashboard.sh` uses `docker exec -it` only from a terminal (it failed when run from a script).
- **Fixes found while verifying:**
  - **`aggregate_final_eval` now gives one row per launch and method.** It used to merge all launches of a method, for example T_run1 with T_run3, or all six ladder rungs.
  - **Final-evaluation folders are never reused**, even for two evaluations started in the same second (the second was skipped).
- **Shell caveat, now documented:** an unquoted `--set D3->5` is a shell redirection. Use `D3to5`, or quote `"D3->5"`.

## Strategy matrix page: synchronised scenario animation

**What changed**
- **The replay that records the strategy matrix also stores the scene of every step** (`dycon/strategy.py::replay`): agent positions, carrying, landmark positions / alive / type / size, delivered radio links, return so far, and in mode B each agent's heading and the cone.
  - It is the same separate environment and `isolated_rng` as before, so no training state is touched.
  - About 30–60 kB more per recording.
- **Strategy page:** next to the letter matrix, a canvas replays **the same scenario and checkpoint**, drawn from the stored states, so it cannot go out of sync. It shows:
  - agents coloured by their current own role (the matrix colours c / D / r) with their letter, and a white dot when carrying;
  - home, resources and the invader rhombus;
  - radio links;
  - mode-B cones;
  - an expanding green ring on a join and a shrinking red ring on a leave.
- **Step selector:** a new first option **Auto** (default): the animation plays and the matrix follows it frame by frame.
  - The manual step slider stays. Moving it (or clicking the D_t chart or the role strip) switches to Manual, pauses, and shows that step in both views. Play switches back to Auto.
  - Play / pause, speed, the join/leave markers, the checkpoint selector and the other controls are unchanged.
- **"Export GIF" button:** `/api/strategy_gif` draws the stored states with PIL (`strategy.state_frames`, the same content) and writes `results/<TAG>/dashboard/strategy_<run>_<step>.gif`, which the browser downloads.
- **Older recordings** (made before the scene existed) still show the matrix. The animation area explains how to re-record them with the new option `python3 -B -m dycon.strategy --run results/<TAG>/dycon/seed<N> --rerecord`, which replays only the recordings without a scene.
- **Checked on a mode-B `--ego` run:** screenshot with Auto playing; the GIF export has 145 frames with cones and links.
  - The default strategy scenario (val35 #0) has a fixed team, so the join/leave effect appears only for scenarios with events.

**Tests** (`tests/test_dycon_strategy.py`, 3 new):
- the stored scene matches the environment in modes A and B (B adds heading and cone);
- the API returns the scene;
- an old recording loads with no animation and its export is refused;
- the exported GIF has one frame per step;
- the page has Auto (first, selected), the animation canvas, the export button and the manual slider.

## `--ego`: mode-B perception expressed in common global coordinates

**What changed**
- **New flag `--ego`** (`obs.ego`, default false), active in mode B only.
  - Detection is unchanged: cone, aperture, range, heading, p_d, σ and delay.
  - Each detected position is converted into the global frame with the agent's own pose: `p_j_global = p̂_i + R(θ̂_i) · r_ij`.
  - Tokens become `[p_j_global / L; type; q; age]`, and the mask M_i is unchanged.
  - The own input gains `[p_i / L, cos θ_i, sin θ_i, p_home / L]` (12 → 18 values). The home is a known constant of the task.
  - ψ is computed from these global-frame features, with no new message content. r_c is unchanged.
  - **Assumption, stated in `docs/agent_perception.md` §4b: each robot's own pose is known in a common frame** (motion capture on its own pose, or a shared onboard localisation).
- **Mode A:** `--ego` prints one notice, changes nothing, and is recorded as `ego: false`. Tested against the Mode A golden.
- **Mode B without `--ego`:** bit-for-bit unchanged. A new golden (`tests/data/modeB_obs_golden.json`) was recorded **before** the change, and `tests/modeA_golden.py --mode B` regenerates it.
- **Pose-noise stubs:** `--pose-sigma` (m) and `--heading-sigma` (deg), default 0. They apply only to the pose used in the conversion, and are drawn from a separate generator so the detections never change.
- **Cone overrides:** `--fov-deg` (default 120) and `--fov-range-m`. The default stays **2 m** (user decision), so the diagnostic ladder passes 0.65 / 1.5 explicitly.
- **Run config and every checkpoint** (`checkpoint_meta.json`) store `obs_mode`, `ego`, `fov_deg` and `fov_range_m`. Loading with any different value fails, naming the field, the saved value and the requested value. Older runs load as `ego: false`.
- **New diagnostic `heading_flip_rate`:** the share of agent-steps whose heading turned by more than 90° since the previous step.
  - Logged per iteration in training (metrics.csv / TensorBoard / dashboard selector).
  - Logged per episode in evaluation (`episodes.csv`, `summary.json`, `eval.json`). Mode B only.
- **Assumption report at run start:** lists ego, the cone and the stubs.
- **Baselines B2 and B3 must be trained with the same flags (`--obs-mode B [--ego] --fov-deg --fov-range-m`) for any comparison in mode B.** Mode B is still implemented for DyCon only.
- **Verified:** a 20k-step `--obs-mode B --ego` smoke run trained (flip rate ≈ 0.09 under high exploration), saved the configuration in its checkpoints, and was evaluated with `--run`.

**Tests:** `tests/test_dycon_ego.py` (11 tests):
- global position = true position for 5 headings;
- out-of-cone entities stay invisible;
- two agents agree on a landmark's global coordinates;
- the 18-value own input;
- the pose stubs move positions only;
- the flip rate on a hand-built sequence;
- the flags;
- mode A ignores `--ego` (golden);
- the mode-B golden without `--ego`;
- env tokens equal true positions / L;
- checkpoint mismatches refused for ego, fov_deg and fov_range_m.

## Task 4: observation mode B flag (cone sensor) in the training command

**What changed**
- **`--obs-mode {A,B}`** (alias of `--obs_mode`) in `dycon.train` / `scripts/dycon_train.sh`. The default A is unchanged.
  - Bit for bit: `tests/test_dycon_modeB.py::test_golden` compares SHA-256 hashes of every Mode A observation array (3 S5 scenarios × 145 steps) against a fingerprint recorded **before** the change (`tests/data/modeA_obs_golden.json`, `tests/modeA_golden.py`).
- **Cone:** aperture `obs.fov_deg: 120` and length `obs.fov_range_m: 2`.
  - The length is converted with the map side: `fov_range_m / env.L_metres · L_sim` = 0.615 sim units ≈ 0.3 L. It is computed in `config.derived` as `fov_range`, never hard-coded.
  - It replaces the previous mode-B range rho_o (0.2).
  - No occlusion.
- **Heading (flagged assumption):** the velocity direction, held while the speed is ≤ `assumptions.modeB_heading_min_speed: 0.05` sim units/s (≈ 0.16 m/s; max speeds are 0.3–0.7).
  - Before, any non-zero speed turned the heading. That made it jitter on near-zero velocities, because damping never brings the speed exactly to 0.
- **Features:** egocentric `[R(−θ_i)(p_j − p_i); type; q; age]`, with the mask M_i from the cone (as before).
- **Noise: always on (user decision).** Every episode uses the p_d, σ and perception delay stored in its scenario.
  - `--p-d`, `--sigma` (metres) and `--perception-delay` replace the per-episode draws with one fixed value. The scenario files are not modified.
  - `--fov-noise` is a documented stub; non-zero values are refused.
  - The yaml comment and the run-start report state this explicitly.
- **Unchanged:** communication (G_t with radius r_c, the messages) and the mixer's global state / M*. A test checks that G_t and the links are identical in modes A and B.
- **Mode stored with the weights:**
  - every save writes `checkpoint_meta.json` (`obs_mode`, method);
  - `load_for_eval` refuses another mode with a clear error;
  - older checkpoints fall back to the run's `effective_config.yaml`.
- **Older mode-B runs** (saved without the new keys) load with range = rho_o and a heading threshold of 0, which is how they were trained.
- **Run start:** `assumptions.txt` lists the mode, the cone, "mode-B noise ALWAYS ON", and the fixed overrides.
- **Rendering:** dashboard GIFs and `dycon.render` draw each agent's cone (current heading) and thin white lines to the entities it perceives. `dycon.render_perception` uses the cone length.
- **The scenario sets (Val, S3, S4, S5, D3→5, D5→3, Dvar) and their seeds are unchanged.** Only the observation function changes.
- **Baselines B2 and B3 must be trained with the same flag for any comparison in mode B (ablation A6).**
  - Today mode B is implemented for DyCon only. The baselines keep COPA's encoder, and `--obs-mode B --method aqmix|copa` is refused.
  - Adding mode B to B2/B3 is still to do.
- **Verified:** a 20k-step mode-B smoke run (scratch tag, deleted) trained, validated, was evaluated with `--run`, and rendered a GIF with cones. A mode A↔B mismatch was refused in both directions.

**Tests:** `tests/test_dycon_modeB.py` (14 tests):
- cone length from metres;
- just inside / outside the range (and the landmark size rule);
- just inside / outside ±60°;
- an entity behind the agent is invisible;
- the rotation of the egocentric features for 4 headings;
- the heading held below the threshold;
- the flags and stubs;
- noise always on, and the overrides;
- communication independent of the mode;
- old mode-B configs;
- the A↔B checkpoint refusal;
- mode-B frames render;
- the Mode A golden.

## Task 3: dashboard for the final-evaluation metrics

**What changed**
- **New `python3 -B -m dycon.eval_dashboard [--logdir results/] [--port 8090]`**, or from the host or the container `bash scripts/eval_dashboard.sh`.
  - It is separate from the training dashboard: its own command and port, and the next free port is used if the given one is busy.
  - It does not start TensorBoard and does not need a training run.
  - It reads the `eval.json` files only.
- **Selectors:**
  - launches / methods (baselines appear as soon as they have evaluations), seed by seed or a whole group;
  - evaluation set, checkpoint (best / last / step) and observation mode.
  - By default the newest launch is selected.
- **Shows:**
  - **One card per selected evaluation:** mean ± std of reward, defenses succeeded, defenses failed, resources collected and deliveries; observation mode, checkpoint step, evaluation time; the histograms of task 2.
  - **A comparison table:** mean ± std and the 95 % CI per seed, plus a bold run row with mean ± std over seeds. The success rate also shows the pooled value.
  - **A bar chart with error bars:** per run (± std over seeds) or per seed (± std over scenarios).
- **Empty state:** "Nothing evaluated yet", with the exact command to run.
- **New `scripts/final_eval.sh`:** runs `dycon.evaluate` from the host or in the container.
- **New assumption `eval_method_labels`:** display names per method. Edit them to the B0..B5 names; B0 has no method in this code base yet and appears only if its evaluations exist.

**Tests:** `tests/test_eval_dashboard.py`:
- evaluations found and sorted, with labels / mode / step;
- the empty-state command;
- figures served only from `evals/` folders;
- the server on a free port when the preferred one is busy;
- the page selectors.

## Task 2: per-scenario task metrics with standard deviations

**What changed**
- **New `dycon/eval_metrics.py`.** It counts, for every evaluated scenario, from the episode's event log (no reward weights):
  - defenses succeeded (`catch`);
  - defenses failed (`breach`, invader at the centre);
  - resources collected (`collect`);
  - deliveries (`deliver`);
  - the defense success rate = caught / (caught + failed), per scenario (NaN without invaders) and pooled over the set.
  - No "unresolved invaders" metric (user decision).
- **`eval.json` stores, per metric:** mean, std, variance (ddof 1), median, min, max and the 95 % bootstrap CI of the mean.
- **Figure `final_eval_metrics.png/.pdf`:** one histogram panel per metric, with the mean line, a mean ± 1 std band, and mean / std / N in the panel title. It is sized for a paper column (3.5 in wide).
- **New `python3 -B -m dycon.aggregate_final_eval [--set S5] [--ckpt best] [--mode A|B] [--tags ...]`:** mean ± std over seeds of the per-seed means, for every method with finished, evaluated runs. Writes `results/aggregate_final_eval_<set>_<ckpt>.json/.csv`.
- **New `docs/eval_metrics.md`:** the exact definitions, and the line of code that writes each event (`dycon/env/dynamic_env.py:235–243`) with the COPA reward branch it mirrors (`copa/environment/mpe84.py:337–360`).
- **`evaluate_scenarios`** gained two optional hooks (`extra`, `on_chunk`). The existing outputs are unchanged when they are not used.

**Tests:** `tests/test_final_eval.py` covers:
- a hand-built episode (2 catches, 1 breach, 3 collects, 2 deliveries → rate 2/3);
- no invader → NaN rate;
- the pooled rate;
- the aggregate over two seeds.

## Task 1: manual final evaluation, selectable run

**What changed**
- **`python3 -B -m dycon.evaluate --run TAG`** evaluates **every seed of the launch at the same time**, one process per seed under MPS, with one progress bar each.
  - Each seed plays the 1000 stored S5 scenarios, 145 steps each: greedy (eps = 0), no updates, no GIFs, no strategy replay, no rendering.
  - Options:
    - `--ckpt best|last|STEP`: default `best` = the Val-selected checkpoint; never chosen on a test set.
    - `--set S5|S3|S4|D3->5|D5->3|Dvar` (alias `--final-eval-set`).
    - `--episodes N`, `--obs-mode`, `--device`, `--n_envs`, `--no_mps`.
  - `--run TAG/method/seedN` evaluates one seed.
  - `--run T1 T2` evaluates launches one after the other.
  - No `--run` = the last training launch.
  - `--list-runs` prints: id, method, seed, mode, steps, start, status, best Val.
- **Observation mode:** read from the run's saved config. Asking for a different mode is refused.
- **Output per seed:** `<run>/evals/<set>_<ckpt>_<time>/`, containing `eval.json`, `episodes.csv` and `final_eval_hist.png/.pdf`, plus a summary line printed and appended to the run's training log.
  - `eval.json` holds the per-episode rewards and the mean / std / variance / median / min / max / bootstrap CI, with the checkpoint step, seed, set, mode, and local time with time zone.
- **Per launch:** `results/<TAG>/evals/<set>_<ckpt>_<time>.json` (per-seed means, mean ± std over seeds) and a final table.
- **The old `--checkpoint ... --scenario_set ...` interface is unchanged.**
- **New assumptions:**
  - `eval_episodes: 1000`;
  - `eval_bootstrap_resamples: 10000`;
  - `eval_bootstrap_seed: 0`;
  - `eval_hist_bins: 30`.
- **Small fixes:**
  - The training dashboard ignores `evals/` folders.
  - The assumption report's comment for `fast` now says "TF32 + torch.compile" (it wrongly said "CUDA graph").

**Tests:** `tests/test_final_eval.py`:
- run selection, `--list-runs`, checkpoints best / last / STEP;
- set aliases and refusals, refusal of a mode mismatch;
- `describe` statistics and the reproducible bootstrap CI;
- an end-to-end two-seed launch evaluated in parallel processes;
- the legacy CLI dispatch.

## Roles spread, letter strategy matrix, faster training

**What changed**
- **Team role balance `L_bal` (user request, default ON; `--no_role_balance`).**
  - What the matrix showed: in T_run1 every agent puts 65–95 % on the same latent role (one of the three
    roles is almost never used).
  - Cause: nothing rewards a team for spreading its roles, and `L_MI` as implemented (−H(role | trajectory))
    is minimised by everyone holding one constant role. Its entropy bonus is per agent and tiny
    (λ_m·η_H = 1e-4).
  - Fix: `L_bal = −H(mean_i z_i)` over the active agents of each replay window, weight
    `assumptions.role_balance_lambda = 0.01`. With `L_MI` it gives the full mutual information
    H(role) − H(role | trajectory).
  - New curves: `team_role_entropy`, `balance_loss`, `val_D_role_spread` (Val, entropy of the team's role
    histogram).
  - Saved runs without the key load with it off.
- **Strategy matrix page:** the two heatmaps are replaced by **one N × N letter matrix**.
  - Row i = agent i's plan copy, column j = agent j.
  - Letter = the role i believes j plays: **c** collect, **D** defend, **r** deliver/retrieve.
  - Blank = row not held or agent absent; the diagonal is outlined; hover shows the probabilities.
  - The role strip gains a **team** row (share of agents in each role).
  - The API adds `role_letters`.
  - Everything else is unchanged.
- **Faster training.** Profile of a 60k-step run (old code): learner update ~48 % of training time,
  acting ~27 %, env stepping ~17 % (mostly pipe waits), plus ~36 s per Val checkpoint.
  - **Exact (always on):**
    1. **Val in a background process** (`dycon/val_worker.py`). Training does not wait, and Val episodes
       no longer use the training process's random numbers. Numbers are those of `dycon.evaluate` for the
       checkpoint. If the worker dies, the remaining checkpoints are evaluated inline.
    2. **DyCon-side MHA subclass without COPA's per-call NaN check.** That check
       (`if torch.isnan(...).sum() > 0: pdb.set_trace()`) forced a GPU sync in every attention head. The
       outputs are bit-identical and the parameter names the same; `copa/` is untouched.
    3. One device→host copy per acting step and per update (instead of ~40 / ~10).
    4. Batched behavioural readout for the live role naming.
  - **Fast math (default ON, `--no_fast` for exact training):** TF32 and `torch.compile` of the agent
    step, mixers and role posterior, in the training process only.
    - Validation, `dycon.evaluate`, the dashboard and the strategy matrix stay eager and exact.
    - Microbenchmark: update 100 → 56 ms, act 3.8 → 1.9 ms.
  - Env stepping was not changed: it is not the bottleneck (see the plan's B3).

**Measured** (one 60k-step run, checkpoints every 20k so Val weighs more than in a real run):

| Version | Wall time | Steady-state training |
|---|---|---|
| Old code | 242 s | ~440 st/s |
| New, `--no_fast` | 154 s | ~440 st/s |
| New, fast (default) | 178 s, of which ~40 s is one-time compilation | ~527 st/s (+16 %) |

For a real 5M run (checkpoints every 100k) the expected gain is about 1.3–1.4×: Val no longer adds ~13 %,
and fast math adds ~16 %.

**How to use**
```bash
bash scripts/dycon_train.sh --tag MY_RUN --strategy_matrix                 # balance + fast math on (defaults)
bash scripts/dycon_train.sh --tag EXACT --no_fast                          # bit-exact training math
bash scripts/dycon_train.sh --tag OLD_LOSS --no_role_balance               # the brief's loss only
```

**What to watch for**
- `team_role_entropy` / `val_D_role_spread` near 0 = collapse. With the balance on they should stay well
  above 0. The balance is a user request and **not part of the brief**: report it as DyCon+balance and
  compare against `--no_role_balance`.
- Fast-math training is statistically equivalent, **not bit-identical**, to `--no_fast`. Use the same
  setting for B2–B5 and DyCon in reported comparisons. Baselines get TF32 only (no compiled modules).
- The Val worker is one more process on the GPU per run (under MPS with `run_seeds`). The progress line
  shows `validating` only at the very end, while the last checkpoints finish.
- The first ~40–60 s of a fast run are spent compiling (the first iteration looks slow).

## Task 7 — One command opens everything

**What changed**
- New `scripts/dashboard.sh`, backed by `dycon/launch_dashboards.py`. It starts the custom dashboard
  **and** TensorBoard on the same results:
  - **Ports:** 8088 / 6006, or the next free ones if busy. Both URLs are printed and written to
    `results/.dashboards.json`.
  - **TensorBoard logdir:** `--logdir`; else `results/<TAG>` with `--tag`; else the newest launch, followed
    automatically (TensorBoard restarts on the new launch's folder when one starts).
  - **On the host:** the script runs the launcher in the container (`docker exec`, settings from
    `docker/common.sh`) and opens both pages in the host browser (`xdg-open`).
  - **Inside the container:** it only prints the URLs.
  - **Ctrl+C** stops both: SIGTERM, then SIGKILL after 10 s, and the state file is removed. On the host,
    an exit trap also stops the in-container launcher, by its pid (checked to still be the launcher), if
    the terminal is closed or the client is killed.
  - Every process starts from an argument list; nothing is assembled into shell strings.
- Options: `--tag`, `--logdir`, `--port`, `--tb_port`, `--no_browser`, plus `--fps`, `--fixed_length`
  and `--no_gifs`, which are forwarded to the dashboard.
- `scripts/dycon_dashboard.sh` and `scripts/dycon_tensorboard.sh` still work on their own.

**How to use**
```bash
cd ~/docker_env/marl-copa-env/src/marl-copa && bash scripts/dashboard.sh          # from the host
bash scripts/dashboard.sh --tag T_run1 --fps 6                                     # one launch, slower GIFs
```

**What to watch for**
- `xdg-open` uses your default browser. Pass `--no_browser` to only print the URLs.
- If a port is taken (e.g. an old dashboard), the next free one is used. Read the printed URLs.

**Checked for real:**
- with 8088 occupied, the dashboard came up on 8089 and TensorBoard on 6006, both answering;
- Ctrl+C stopped both and freed the ports;
- the host script under a pseudo-terminal, killed by a signal, still stopped everything in the container.

**Tests:** `tests/test_dycon_launcher.py` checks:
- busy-port skipping;
- children started from lists, with the state file holding both URLs;
- TensorBoard following a new launch, and `--tag` pinning;
- close() stops both; SIGKILL escalation.

## Task 6 — Dashboard: start and end time

**What changed**
- New `dycon/runmeta.py`, which writes `run_meta.json` for every run (`dycon.train`) and every launch
  (`dycon.run_seeds`, in `results/<TAG>/`):
  - at start: `start_local` (ISO 8601 with seconds and offset), `timezone`, `start_utc`, `start_epoch`, pid,
    host, `status: running`;
  - at the end: `end_local` / `end_utc` / `end_epoch`, a **fixed** `elapsed_s`, and the status:
    `finished` (normal end), `stopped` (Ctrl+C / SIGTERM), or `crashed` (exception; the error is stored).
  - Time zone: `$TZ` if set, else `assumptions.display_timezone: Asia/Tokyo` (flagged).
- **Heartbeat:** `progress.json` `updated_at` (rewritten every iteration). If a run still says running but
  its process is gone and the heartbeat is more than 120 s old (e.g. `kill -9`), the dashboard shows
  `crashed (no heartbeat)`, with elapsed frozen at the last heartbeat.
- **Dashboard:**
  - table columns **Started / Elapsed / Ended**;
  - states `finished` / `stopped` / `crashed` / `crashed (no heartbeat)`;
  - ETA unchanged (from steps per second);
  - the header shows the launch status, its start (with zone), its elapsed time and its end.
- `train.main` now wraps the training body (`_train`) in the start / end bookkeeping.

**How to use:** nothing to do. Every new run writes it; the dashboard shows it. Older runs without
`run_meta.json` show `-` for the times.

**What to watch for**
- A `kill -9` of the *launcher* also leaves its NVIDIA MPS daemon running. Stop it with
  `CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-dycon nvidia-cuda-mps-control <<< quit`. Ctrl+C stops it cleanly.
- For the first 2 minutes after a hard kill, a run shows `stale`, not yet `crashed (no heartbeat)`.

**Checked for real:**
- Ctrl+C of a launch → launch and run `stopped`, Tokyo times, fixed elapsed;
- `kill -9` → `crashed (no heartbeat)` after the timeout.

**Tests:** `tests/test_dycon_runmeta.py` checks:
- the time formats (+09:00, Z) and the `$TZ` override;
- elapsed is fixed after the end;
- heartbeat crash detection;
- `train.main` records finished / stopped / crashed;
- the dashboard row fields.

## Task 5 — Episode length that grows with the checkpoint

**What changed**
- **Schedule** `config.episode_length(cfg, step)`:
  `T(step) = clip(T0 + (Tmax − T0)·step/total_steps, T0, Tmax)`, with `assumptions.length_T0: 60` and
  `length_Tmax: 300` (validated: replay window ≤ T0 ≤ Tmax).
- **Dashboard GIFs** (on by default, as specified): each episode lasts T(step of the weights shown).
  - `python3 -B -m dycon.dashboard --fixed_length` gives 145-step videos.
  - The GIF footer shows the length.
- **Training: `--length_curriculum`** (`config: length_curriculum`, **default off**):
  - every iteration uses T(step), shared by all envs (`VecEnv.set_max_steps`);
  - the loop runs until `total_steps`;
  - epsilon follows the same schedule in terms of step/total; without the flag the nominal loop is
    bit-for-bit unchanged;
  - logs `episode_length`.
  - **No padding / masks are needed:** replay windows are fixed 5-step slices inside one episode, and
    the GRU unrolls within a window, so episode length never enters a batch.
- **New curve `reward_per_step`** (return / length, last 100 episodes), always logged; it is the comparable
  number across lengths.
- **Mandatory protocol, unchanged:** Val checkpoint selection and every `dycon.evaluate` use
  `env.max_steps = 145`. The curriculum only changes the *training* envs (tested).

**How to use**
```bash
bash scripts/dycon_train.sh --tag RUN --length_curriculum     # ONLY after you approve it (see below)
python3 -B -m dycon.dashboard --fixed_length                  # dashboard videos at 145 steps
```

**What to watch for**
- **Not enabled for anything but the dashboard. Enabling it for reported results needs your OK.** If
  used, it must be applied identically to B2, B3, B4, B5 and DyCon; they all train through
  `dycon.train`, so the same flag covers them.
- With the curriculum, compare `reward_per_step`, not `reward` (raw return grows with length).
- Checked with a short real run: lengths 60 → 79 → … → 240, Val on 145 steps.

**Tests:** `tests/test_dycon_length.py` checks:
- the schedule values and their validation;
- the GIF length follows the weights step (60 at step 0; 145 with the schedule off);
- evaluation stays at 145 steps even for a curriculum config;
- `set_max_steps` ends episodes at T, without touching the run's config.

## Task 4 — Dynamic scenarios: agents stay longer

**Diagnosis** (`docs/diagnosis_events.md`, `python3 -B -m dycon.diagnose_events`):
- Dvar has 13.9 events per episode, a mean agent lifetime of 52 steps, 25 % of presences shorter than
  20 steps, and a shortest of 8.
- The brief's training spec / `val` have 7 events per episode (in 50 % of episodes).
- D3→5 / D5→3 have 2 events, both in the first ~20 steps.
- Current training has none.

**What changed**
- **Event interval per set:** `event_interval: slow | [lo, hi]` (default `env.event_interval` = U(8, 12),
  unchanged). New `assumptions.slow_event_interval: [25, 40]`.
- **Optional `min_lifetime`** (`env.min_lifetime: null`, or per set): no agent leaves before being present
  that many steps.
  - It has its own generation path, so the approved sets keep their exact random stream.
  - All 8 approved sets regenerate byte-identically (tested).
- **New sets**, generated once, seeded and hashed in MANIFEST: `D3to5_slow`, `D5to3_slow`, `Dvar_slow`
  (shown as D3→5-slow / D5→3-slow / Dvar-slow). They use the same format, test characteristics and team
  bounds as the originals.
- **Rendering (GIFs, `dycon.render`):**
  - join animation: an expanding green ring and fade-in, labelled "*k* joined";
  - leave animation: a faded ghost in a shrinking red ring, labelled "left";
  - an **event timeline** strip with a playhead under every video (frames are now 700 × 766);
  - slower playback: `python3 -B -m dycon.dashboard --fps 6`, `dycon.render --fps 6`.

  Example: `docs/figures/leave_animation_timeline.png`.

**How to use**
```bash
python3 -B -m dycon.evaluate --checkpoint DIR --scenario_set D3to5_slow D5to3_slow Dvar_slow
bash scripts/dycon_render.sh --checkpoint DIR --scenario_set Dvar_slow --count 3 --fps 6
```

**What to watch for**
- The slow sets are NEW evaluation sets. Report them separately from the approved ones.
- **Training is unchanged** (fixed team 3–5). Switching training to slow events is pending your decision.

**Tests:** `tests/test_dycon_events.py` checks:
- the approved sets are unchanged;
- the slow sets: stored, reproducible, intervals within U(25, 40), same bounds as the originals;
- `min_lifetime` is respected;
- the lifetime bookkeeping;
- the timeline and animation drawing.

`tests/test_dycon_env.py` now knows the three new set sizes.

## Task 3 — Strategy matrix across checkpoints

**What changed**
- New `dycon/strategy.py`. With `--strategy_matrix` (`config: strategy_matrix`, **default off**), `dycon.train`
  replays at every checkpoint ONE fixed val35 scenario (`assumptions.strategy_scenario: 0`; static team, user
  choice) greedily, and saves `strategy/step_XXXXXXXXX.npz`:
  - `P_own [T,N,N,3]`: every agent's own plan copy; rows = agent id; NaN for absent agents or unheld rows;
  - `D [T]`: disagreement;
  - `alive [T,N]`;
  - `events`;
  - `role_names`.

  About 35 kB per checkpoint.
- **Isolation:** the replay uses its own env and its own policy wrapper. It runs under `torch.no_grad`
  and inside `isolated_rng()`, which restores the torch (CPU + CUDA), numpy-global and python RNGs.
  The test checks that the RNG streams and the weights are unchanged. A failure is logged, never fatal.
- **Backfill** for existing runs: `python3 -B -m dycon.strategy --run results/TAG/dycon/seed1001 [--every 5] [--device cuda]`
  (10 T_run1 checkpoints in 9 s).
- **Dashboard:** new **Strategy matrix** page (`/strategy`, header button; API `/api/strategy_index`,
  `/api/strategy?run=&step=`). It has:
  - checkpoint and step sliders;
  - the heatmap of the selected agent's copy and the mean over copies (labelled with role names);
  - the D_t curve with a cursor and event markers;
  - the per-agent role-over-time strip;
  - a play / pause animation.

  Screenshot: `docs/figures/strategy_matrix_page.png`. Documented in `dycon/README-Values.md` §5b.
- **Fix:** `dashboard.py`'s `if __name__ == '__main__'` guard is now at the end of the file, so the page
  constant exists when the server runs as a script.

**How to use**
```bash
bash scripts/dycon_train.sh --tag RUN --strategy_matrix          # record while training
python3 -B -m dycon.strategy --run results/T_run1/dycon/seed1001 --every 5 --device cuda   # or backfill
# then: dashboard -> "Strategy matrix"
```

**What to watch for**
- One fixed scenario: it shows how the plan *evolves*; it is not a statistic. Use the Val metrics (M3–M5) for numbers.
- First look at T_run1 seed 1001: the trained policy uses essentially two roles (deliver / defend); "collect" barely appears.

**Tests:** `tests/test_dycon_strategy.py` checks:
- the flag (default off);
- that RNG streams and weights are untouched;
- shapes, NaN for absent agents, rows of own copies summing to 1, and a deterministic replay;
- that the API serves only runs of the launch, with null for NaN.

## Task 2b — Reconnection of isolated agents (`--reconnect`, default **rule**, user decision)

Built at the user's request after the 2a diagnosis **rejected** the hypothesis. It is a feature, not a
data-supported fix.

**What changed**
- New `dycon/reconnect.py`, with `--reconnect {off,obs,shaping,rule}` (`config: reconnect.mode`, **default
  `rule`**, user choice; this overrides the "default OFF" rule for this feature only).
  - **rule:** after more than `tau_iso` = 3 steps without any received message, Q-values are blended
    towards the move to the **home (static rally point**, per the user) with `reconnect_blend` = 0.5.
    - It lives in `DyConPolicy.act`, so it is identical in training and evaluation.
    - It is inactive in mode B and with K = 0.
  - **obs:** a ghost-teammate token built from the agent's own mask / observation / received links
    (`GhostTracker`); the encoder gets an extra token (`LocalEncoder(rc_dim=6)`).
  - **shaping:** training-only potential-based shaping in the learner's TD target. Env reward, logged
    reward, Val and M1 are unchanged.
- New `assumptions:` values: `tau_iso`, `reconnect_blend`, `reconnect_rally_point`,
  `reconnect_ghost_decay`, `reconnect_shaping_weight` (printed at every start, together with
  `reconnect.mode`).
- New metric `D_rally_frac`.
- `dycon.evaluate --reconnect off|rule` (test-time switch). The dashboard column is now
  "Obs / K / Reconnect".
- `config.load_run_config()`: runs and checkpoints saved before this feature are replayed with
  `reconnect = off`, i.e. exactly as trained. It is used by evaluate, the dashboard GIFs and the render scripts.
- Replay windows also store `pos` (learner only, for shaping) and `rc` (obs option).

**How to use**
```bash
bash scripts/dycon_train.sh --tag RUN                  # DyCon + reconnect rule (default)
bash scripts/dycon_train.sh --tag RUN_OFF --reconnect off   # brief's nominal DyCon
python3 -B -m dycon.evaluate --checkpoint DIR --scenario_set S3 S5 Dvar --reconnect off   # test-time switch
```

**What to watch for**
- **The nominal method changed.** New default runs are "DyCon+reconnect-rule"; T_run1 and earlier runs
  are "DyCon (off)".
- B2/B3 have no reconnection; say so in every comparison, or use `--reconnect off`.
- First look on T_run1 (trained without the rule): the rule lowers isolation a little and costs 0–3 % M1
  (S3 66.8 → 64.9, S5 114.1 → 114.0, Dvar 91.5 → 90.3).
- `obs` changes the network: its checkpoints only load with `reconnect = obs`.

**Tests:** `tests/test_dycon_reconnect.py` (11 tests) checks:
- the config default, the CLI flag and old runs loading with `off`;
- the isolation counter and that the bonus points home;
- that isolated agents move towards home; off never rallies; train and eval act identically;
- that the rule is inactive in mode B and with K = 0;
- the shaping formula, and that evaluation ignores shaping;
- the ghost features, plus a no-leak check for the obs option.

The leak test now gives the twin policy the same config.

## Task 2a — Isolation diagnosis (no behaviour change) → hypothesis REJECTED, 2b not implemented

**What changed**
- `EpisodeTrace` (`dycon/metrics.py`) records the neighbour count of every active agent in G_t at every step.
- New metric `D_isolated_frac`, written by every `dycon.evaluate` run: the share of active agent-steps
  with zero neighbours.
- `evaluate_scenarios(..., keep=list)` hands back the per-episode traces and event logs, for offline diagnoses.
- New `dycon/diagnose_isolation.py`:
  - it reports isolated vs connected reward per agent-step (task events credited to the acting agent),
    a paired bootstrap CI, the return-vs-isolation correlation, and breaches;
  - parallel GPU mode: `--jobs 15 --device cuda` runs one worker per (checkpoint, set) under NVIDIA MPS.
    The full sets ran in minutes instead of hours.
- Result: `docs/diagnosis_isolation.md` (+ `.json`). **REJECTED on all five sets**: isolated agents earn
  *more* per step (they are out collecting); the episode-level link is weak and explained by team size or
  home defence. As instructed, `--reconnect` (2b) was **not** implemented.
- **Bug fix:** `VecEnv.step` (`dycon/env/vec_env.py`) returned rewards as float32.
  - With a trained policy (returns of about 100), the rounding broke `dycon.evaluate`'s check that the
    event log reproduces the return, so evaluation of good checkpoints crashed.
  - Rewards are now float64, and M1 is the exact environment return. Earlier numbers differ by about 1e-5 at most.
  - Training is unchanged: the replay buffer already stored float32.

**How to use**
```bash
python3 -B -m dycon.diagnose_isolation --checkpoint results/TAG/dycon/seed1001/best_val \
    results/TAG/dycon/seed1003/best_val results/TAG/dycon/seed1005/best_val \
    --episodes 1000 --jobs 15 --device cuda --output docs/diagnosis_isolation.md
```

**What to watch for**
- The per-agent credit leaves out breaches (team-level), so the defence cost of being far from home is
  not in the per-agent numbers.
- Isolation is far more frequent at r_c = 0.2 L (A5) and in mode B. Re-run the diagnosis there before
  revisiting reconnection.

**Tests:** `tests/test_dycon_isolation.py` checks:
- the isolation fraction and the event credit timing;
- the verdict rule;
- that the vector env returns float64 rewards.

## Task 1 — How the agents see the scene (docs + render script, no behaviour change)

**What changed**
- New `docs/agent_perception.md`. It covers, with code locations:
  - mode A inputs (mask M_i, radius rho_o + landmark size, features, **global frame**);
  - what goes into e_i, psi_i, h_i and the messages (id, c, psi, L + row ages);
  - what the Q-head gets ([h; z; c]) and never gets (s_t, M\*, G, positions, others' h);
  - mode B (120° FOV, p_d, σ, perception delay, egocentric tokens, age);
  - forgetting: mode A forgets an entity at once; mode B keeps a track with an age for up to 5 steps.
- New `dycon/render_perception.py` + `scripts/dycon_render_perception.sh`. They draw one frame with the
  whole map faded, the agent's radius (A) or FOV cone (B), and only the entities in its input highlighted.
  - Mode B adds track ages, plus crosses at the stored track positions.
  - Repeat `--agent` for side-by-side panels.
- Figures: `docs/figures/perception_two_agents.png` (mode A, T_run1 policy) and
  `docs/figures/perception_two_agents_modeB.png`.
- **Fix in the GIF renderer** (`dycon/dashboard.py`): the canvas is now RGB, so translucent shapes blend.
  The observation halo is now the intended light veil instead of solid white. Nothing else in the drawing changed.

**How to use**
```bash
bash scripts/dycon_render_perception.sh --set val35 --scenario 0 --step 40 --agent 0 --agent 1 \
     --checkpoint results/TAG/dycon/seed1001/best_val --output docs/figures/my_view.png
```
- Without `--checkpoint`, the replay uses seeded random actions.
- `--obs_mode B` needs a mode-B checkpoint, or no checkpoint.

**What to watch for**
- Mode A positions are absolute (COPA's design), so a mode-A policy is not translation-invariant.
- Mode-B tracks are stale by construction: their position is from detection time.

**Tests:** `tests/test_dycon_perception.py` checks:
- the highlighted entities equal the encoder's mask (both modes);
- mode-B ages are within the TTL;
- the side-by-side output size, and that an inactive agent is refused.
