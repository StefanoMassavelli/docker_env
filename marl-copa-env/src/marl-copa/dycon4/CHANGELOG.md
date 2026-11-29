# DyCon v4 changelog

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
