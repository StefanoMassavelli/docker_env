# DyCon v4: consensus on interchangeable job types, with an explicit shared map

*Designed with the user on 2026-11-25. A separate package: nothing in `dycon/`, `copa/` or `support/` is modified. v4 results go to `results_v4/<TAG>/`.*

## In short
Paths in brackets: the new results layout (`scripts/oneoff/reorganize_20261217_dryrun.txt`), then the old path. Lines: this worktree.

### What it does
- **DyCon v4:** each agent keeps a map of the 8 landmarks, sends `(id, c, ψ = [position; held colour; map], plan rows)` by radio, and agrees with its neighbours on a plan over 5 **job types** (harvest red / green / blue, intercept, scout) by K = 3 rounds of logit averaging. A fixed rule decodes the agreed jobs into one target per agent; the Q-head acts on `[h; z; τ]`. Why: shared information and c reach the action only through the agreed plan, so the plan can be tested (details: "Per-step algorithm" below).
- **Fair baselines** (`aqmix_comm.py`): A-QMIX with a carried GRU, plus the own map (`aq_map`), plus v4's radio as teammate tokens (`aq_comm`); TD only, no plan, no consensus. Why: to ask whether v4's gain is the plan / consensus or only the memory and information A-QMIX lacks.
- **Plan-path arms:** `agent_noplan.py` (noplanQ: `Q = MLP(h)`, the plan is computed but never reaches the action) and `agent_auxq.py` (auxQ: noplanQ + an auxiliary critic that reads the plan, used only for training). Why: is the plan useful as an *input* or only as a *training signal*?

### What it needs (inputs)
- **Observations, local only** (`dycon/modules/agent.py:46-49`; the agent refuses anything else, `dycon4/agent.py` `forward_step`): mode A `o, e, m, c, alive, links, delay`; mode B needs `--ego` (`dycon4/agent.py` `check_config`). The A-QMIX baselines also run in mode B with `--ego` since 2027-01-01 (never trained in it).
- **Messages:** id, c (4), ψ (46 numbers, `assumptions.d_psi`), the plan rows; maps are merged after every round. Radio cost M7 = 4K Σ_i (1 + 4 + 46 + 5|S_i|) bytes per step.
- **Config:** `dycon/config/dycon.yaml` + `dycon4/config/defaults.yaml` (`v4:` section) + an overlay (`v4.yaml`, or `aq_*.yaml` / `aqf_*.yaml`, `v4_noplanq.yaml`, `v4_auxq.yaml`, ablation overlays). K = 3, α = 0.7, ε = 0.5 (`dycon/config/dycon.yaml:101-103`).
- **Training-only data (CTDE):** replay windows that also carry the map state (`dycon4/install.py:96`); the QMIX mixer reads the global state (o, e, c of all agents) and the global mask M* (`dycon/learner.py:279-287`).

### Where the learning is
| Module | Where | Trained by |
|---|---|---|
| Encoder e_i (token projections + masked MHA + personal MLP) | `dycon/modules/encoder.py:89-95`, built at `dycon4/agent.py:71` | all losses below (shared core) |
| Proposal scorer s_ijt (W_e, W_c, W_f, w₂) | `dycon4/consensus.py:48-51` | L_TD (through z, τ), L_acc, L_MI, L_coh, L_job |
| Consensus attention (query from e_i, key from [c_l; ψ_l]), local term f_loc | `dycon/modules/consensus.py:97-100` | same as the scorer |
| GRU h_i (input [e; a_prev; z_prev]) | `dycon4/agent.py:76` | L_TD |
| Q-head `MLP([h; z; τ])` | `dycon4/agent.py:77` | L_TD (critic of L_job, detached) |
| QMIX mixer (training only) | `dycon/learner.py:238` | L_TD = MSE to r + γ max Q_tot' (`dycon/learner.py:345, 389`) |
| Role posterior (training only) | `dycon/learner.py:239`, `dycon/modules/losses.py:214` | L_MI (`dycon/learner.py:392-394`) |
| Colour head (diagnostic, reads detached inputs) | `dycon4/agent.py:79` | L_target only (`dycon/learner.py:403, 495`) |

- **v4 loss** = L_TD + 0.01 L_acc + 0.001 L_MI + 0.01 L_coh (`dycon/learner.py:347, 349, 406-412`; weights `dycon/config/dycon.yaml:116-118`) + 0.1 L_job (`dycon4/agent.py:218-241`, added in `dycon4/install.py:174`; weight `dycon4/config/defaults.yaml:12`). No learned W_ψ: ψ is explicit (`dycon4/consensus.py:27-31`).
- **noplanQ:** map-token encoder `dycon4/agent_noplan.py:42`, GRU `:76`, Q-head `MLP(h)` `:77`; L_job off (`:162-163`).
- **auxQ:** + `q_aux` and its own mixer (`dycon4/agent_auxq.py:34-36`), TD loss `aux_td_loss` (`:69-89`, weight 1.0, added in `dycon4/install.py:192`), L_job on `q_aux` (`dycon4/install.py:197`).
- **A-QMIX baselines:** token encoders, MHA, personal MLP, GRU, Q-head (`dycon4/aqmix_comm.py:67-76`) + the mixer; TD only, every DyCon loss refused (`dycon4/aqmix_comm.py:188-191`).

### What it achieves (S5, best_val; mean ± std over seeds; Welch vs v4)
| Rank | Run | What | Seeds | Reward | vs v4 (p) | File |
|---|---|---|---|---|---|---|
| 1 | `+COPA_std` | COPA (coach) | 10 | 169.4 ± 10.7 | +31.1 (0.000) | a |
| 2 | `+v4A_obs02` | v4, view radius 0.2 L (others 0.1 L) | 10 | 155.7 ± 2.6 | +17.5 (0.001) | a |
| 3 | `+v4A_std` | **DyCon v4** | 10 | 138.3 ± 12.0 | — | a, b |
| 4 | `+AQMIX_memComm` | A-QMIX + GRU + map + v4 radio (`aq_comm.yaml`) | 10 | 127.5 ± 4.7 | −10.8 (0.022) | a, b |
| 5 | `+v4A_noCons` | v4, ε = 0 and L_acc off (`v4_eps0.yaml`) | 10 | 126.2 ± 7.6 | −12.1 (0.017) | a, b |
| 6 | `tr_AQ_mem` | A-QMIX + GRU + own map | 5 | 122.9 ± 22.5 | −15.3 (0.211) | b |
| 7 | `tr_A_v4_noplanQ` | plan cut from the action | 5 | 122.5 ± 10.5 | −15.7 (0.028) | b |
| 8 | `tr_A_v4_auxQ` | noplanQ + plan-aware aux critic | 5 | 118.6 ± 2.5 | −19.6 (0.001) | b |
| 9 | `+AQMIX_std` | stock A-QMIX | 10 | 108.3 ± 7.0 | −30.0 (0.000) | a |

- Outliers removed (2 of 12 seeds per `+` run, 1 of 6 for the 6-seed arms, the user's rule of 2026-12-02). a = `results/2026-12-06_seeds12/data/seeds12_compare_S5.txt` (was `results_v4/seeds12_compare_S5.txt`); b = `ablations/v4/auxQ/data/auxq_compare_S5.txt` (was `results_v4/auxq_compare_S5.txt`), first table.
- **With every seed kept** (b, "All seeds"): v4 134.1 ± 14.7 (12) > noCons 130.0 (−4.1, p = 0.453) > A-QMIX + comm 125.3 (−8.8, p = 0.079) > auxQ 117.4 (6) > noplanQ 114.7 (6) > A-QMIX 113.0 (−21.1, p = 0.001). So v4 beats stock A-QMIX in both readings; its lead over the no-consensus arm and A-QMIX + comm is significant only with outliers removed. The trimming took v4's two worst seeds and noCons's two best.
- **Consensus or communication?** Verdict "not separable" with 5 seeds per arm: consensus effect +13.9 (p = 0.113), communication effect −4.3 (p = 0.605); test-time knockouts of trained v4 cost −2.5 (ε = 0) and −6.2 (K = 0) (`ablations/v4/_tables/data/consensus_vs_comm_S5.txt`, was `results_v4/consensus_vs_comm_S5.txt`).
- **Plan as input vs training signal:** auxQ ≈ noplanQ, both below v4: the agents must see the decoded targets as input while they learn (b; reading rule in `dycon4/agent_auxq.py:15-16`).
- A-QMIX-full with memory (global mask M*, `tr_AQF_mem`, 4 seeds) reaches 177.8 ± 7.3, +35.3 vs v4 (p = 0.001): it sees more than any decentralised agent (`ablations/A-QMIX/_tables/data/fair_compare_S5.txt`, was `results_v4/fair_compare_S5.txt`).

## Why v4
The v2 ablation (`docs/V2_STATUS.md`) showed three things:
- DyCon's gain over A-QMIX comes from the messages.
- In v1.5, the gain went through the Q-head reading teammates' ψ, while the plan stayed uniform.
- The largest gaps to COPA are invaders nobody saw and low skill per pick-up.

v4 changes how information reaches the action:
- **Shared information and the characteristics c reach the action only through the agreed plan.**
- The plan is over **job types**, not 3 latent roles:

| Column | Job |
|---|---|
| 0 | harvest red |
| 1 | harvest green |
| 2 | harvest blue |
| 3 | intercept |
| 4 | scout |

- A job names a kind of work, never one landmark, so jobs are *interchangeable*: any red resource fulfils "harvest red", and any agent can take any job.
  - This keeps v4 away from task-instance allocation (CBBA-style lists of task #k).
- The colour jobs tie the skills to the plan:
  - skill_r ↔ harvest red;
  - speed ↔ intercept and scout.

## Per-step algorithm (`dycon4/agent.py`, `dycon4/tasks.py`, `dycon4/consensus.py`)

1. **Encode.** e_i = MHA over agent i's local tokens.
   - The characteristics input of the encoder is **zeros** (`v4.c_in_encoder: false`).
   - So neither e_i nor the memory h_i carries c.
2. **Map memory.** Per landmark k = 0..7: M_i[k] = (info, present, x, y, age). Positions are in sim units (mode A) or p / L (mode B + `--ego`, required). Each step:
   - **Age** grows by 1 step.
   - **Invader prediction.** The invader is predicted straight to home: p ← p − 0.05·p/|p|. At |p| ≤ 0.12 (mpe84's breach distance) it is marked absent.
   - **Expiry.** An entry is dropped after its TTL: resources 60 steps, invader 30, "absent" facts 10.
   - **Own sightings** are written in:
     - mode A: mask m[i, N+k] and entity e[k];
     - mode B: track ob_tok[i, N+k], with the track's age.
   - **Seen-empty (mode A only).** A remembered landmark within ρ_o − 0.02 that is not seen is marked absent, with age 0. This is how "the resource was taken" spreads.
   - **Home** is fixed and always known.
3. **Explicit ψ.** ψ_i = [p_i (2); held colour one-hot (4); M_i with age/10 (40)] = **46 numbers**. There is no learned W_ψ.
   - Note: the plan approved on 2026-11-25 had 43, with "carrying" as a single number. It became the held colour, because the proposal needs "j carries colour t".
4. **Proposal.** One scorer is shared by every job type t, owner i and row j:

   s_ijt = w₂ᵀ ReLU(W_e e_i + W_c c_j + W_f f_ijt + b₁) + b₂

   f_ijt (12 numbers) comes from i's map and j's cached ψ_j:
   - present instances of t (÷ 2);
   - distance from p_j to the nearest one;
   - its age / 10;
   - job one-hot (5);
   - j's matching characteristic: the colour skill for harvest jobs, speed for intercept and scout;
   - j carrying;
   - j carrying colour t;
   - any information about t.

   For scout, the distance is to the guard ring and the age slot is the share of landmarks i knows nothing about.
5. **Consensus.** Unchanged from v2:
   - L⁽⁰⁾ = α L^prev + (1 − α) s on rows with a direct contact;
   - K rounds of logit averaging, with attention key [c_l; ψ_l];
   - f_loc;
   - joins, relays and expiry.

   In addition, after every round each agent merges the maps it received directly. The freshest entry wins; age = sender's age + message delay, and an invader report is advanced by the delay. The next round sends the merged map, so map information travels up to K hops per step.
6. **Plan.** P_i[j] = softmax over the *available* jobs of L_i[j] / T_r:
   - harvest t: a present resource of colour t is in i's map, or j carries colour t;
   - intercept: the invader is in i's map as present, **also while j carries a resource** (mpe84 lets a carrying agent catch the invader and keep its load);
   - scout: always.

   z_i = P_i[i, :].
7. **Decode.** The agreed plan is turned into ONE target by a deterministic rule, with **no averaging of positions**:
   - Agreed jobs: a_ij = argmax_t P_i[j, t] for the rows i holds with a cached ψ_j.
   - **Harvest t.** If carrying, the target is home. Otherwise, the not-carrying agents agreed on t are matched to the present resources of colour t by greedy nearest pairs (shortest first, ties by id). An agent left without a match takes its nearest resource.
   - **Intercept.** The invader position predicted one step ahead.
   - **Scout.** The scouts agent i knows of, ordered by id, take evenly spaced points on a ring of radius 0.7 around home.
   - τ_i = [target − p_i (2), distance, target known, target age / 10] (5 numbers).
8. **Act.** **Q_i = MLP([h_i; z_i; τ_i])**, where h_i = GRU(h_prev, [e_i; a_prev; z_prev]).
   - The plan z_i is a direct input.
   - No message is read by the Q-head.
   - A **joiner starts from h = 0** (`v4.joiner_from_psi: false`), so teammates' ψ does not bypass the plan.

**Where c enters.** The proposal (W_c c_j and the matching characteristic), the attention keys and the messages. The mixer (training only, CTDE) and the diagnostic colour head still read c; neither acts.

**Losses.**
- On: L_TD + 0.01 L_acc + 0.001 L_MI + 0.01 L_coh (with the coherence reset at pick-up / delivery).
- Off: L_bal, L_div, L_cap.

**Radio cost.** M7 = 4K Σ_i (1 + 4 + 46 + 5|S_i|) bytes per step.

## Configuration
- `dycon4/config/defaults.yaml`: the `v4:` section (TTLs, speeds, radii, switches), each value with a comment. It is added to the DyCon defaults at load time.
- `dycon4/config/v4.yaml`: the overlay used by default:
  - `v4.enabled: true`;
  - `model.n_roles: 5`;
  - `assumptions.d_psi: 46`;
  - no `q_read_psi` / `invader_psi` / balance;
  - λ_div = λ_cap = 0.
- **Ablations:**
  - Copy `v4.yaml`, change e.g. `v4.c_in_encoder: true` or `v4.joiner_from_psi: true`, and pass it with `--config`.
  - A config given with `--config` replaces `v4.yaml`, so it must keep `v4.enabled: true`.

## How it plugs in (`dycon4/install.py`)
The v4 entry modules patch the DyCon code in memory when they are imported; no file is edited:
- `dycon.config.load` adds the `v4:` section;
- `results_dir` and `final_eval.RESULTS` point to `results_v4/`;
- `dycon.learner.DyConAgent` builds `V4Agent` when `cfg.v4.enabled` (and the replay windows also carry the map);
- child commands `-m dycon.train|final_eval|periodic_eval|evaluate` become `-m dycon4.…`.

The Val worker (spawned) re-imports the `dycon4` entry module, and env workers are forked, so they are patched too.

**Why v4 runs go to `results_v4/`:** the vanilla tools (dashboards, `final_eval --list-runs`, `scripts/chain_v2.sh` (historical; script removed 2026-12-17)) reject the unknown `v4` key.

## Commands (inside the container, or via the scripts from the host)
| What | Command |
|---|---|
| Train mode A, 5 seeds (3 at a time) | `bash dycon4/scripts/train_v4.sh --tag tr_A_v4 --max_parallel 3` |
| Train mode B + ego | `bash dycon4/scripts/train_v4.sh --tag tr_Bego_v4 --obs-mode B --ego` |
| Final evaluation (S5, best_val) | `bash dycon4/scripts/final_eval_v4.sh --run tr_A_v4 --set S5` |
| Robustness / knockouts of one checkpoint | `python3 -B -m dycon4.evaluate --checkpoint results_v4/tr_A_v4/dycon/seed1001/best_val --scenario_set S5 --output … [--p_loss 0.6 \| --eps 0 \| --K 0]` |
| Table vs v2 / A-QMIX / COPA (Welch) | `python3 -B -m dycon4.compare --tags tr_A_v4 tr_A_abl_noplan tr_AQMIX1 tr_COPA1 --ref tr_AQMIX1` |
| Campaign: consensus or communication? (below) | `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_v4.sh` (historical; script removed 2026-12-17) |
| Robustness / knockout table | `python3 -B -m dycon4.robustness [--tags …] [--per_seed]` |
| Consensus-vs-communication report | `python3 -B -m dycon4.attribution` |
| Live training dashboard + TensorBoard (v4 launches, newest first) | `bash dycon4/scripts/dashboard_v4.sh [--run TAG]` |
| Final-evaluation dashboard of v4 | `bash scripts/eval_dashboard.sh --logdir results_v4/` |
| Report figures (methods, invaders, observation ablations, mode A vs B) in `r_evals/figures_<date>/` | `python3 -B -m dycon4.report_figures [--only 1 5 ...]` |
| Ablation chain: 12-seed mode B, GRU reset 73 / 37 steps, consensus every 4 steps / on events | `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_v4abl.sh` (historical; script removed 2026-12-17) |
| Tier list with every seed (no outlier removal) | `python3 -B -m dycon4.compare --tags T1 T2 ... --all-seeds` |
| Outlier seeds of a run (2 farthest from the median; `--write` records them in `excluded_seeds.yaml`) | `python3 -B -m dycon4.outliers --tags T1 T2 ... [--k 2] [--write]` |
| One saved comparison (box plots + table + training graph + tier list) in `r_evals/` | `python3 -B -m dycon4.eval_groups --name NAME --set S5 --tags T1 T2 ... [--order input]` |
| Tests | `python3 -B -m unittest discover -s dycon4/tests -t .` |

Do not start a v4 GPU training while another campaign is running.
- **At most 3 v4 trainings at once** on this 62 GB host: each holds about 10 GB of RAM, and 5 ran the host out of memory on 2026-11-27.
- Pass `--max_parallel 3` to `train_v4.sh`; `chain_v4.sh` (historical; script removed 2026-12-17) uses `CHAIN_MAX_PARALLEL` (default 3).

## Plan without a path to the action (4.6.0, 2026-12-10)
- `--config dycon4/config/v4_noplanq.yaml` (`v4.plan_to_q: false`): v4 whose Q-head reads only `h`; the own map enters the encoder as tokens; the plan is still computed and trained by its own losses. Mode A only.
- Chain: `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_noplanq.sh` (historical; script removed 2026-12-17), which waits for the v5 FL chain; tables go to `results_v4/noplanq_compare_S5.txt`.
- `--config dycon4/config/v4_auxq.yaml` (`v4.aux_q: true`, `dycon4/agent_auxq.py`): acts like noplanQ, plus an auxiliary plan-aware critic `q_aux([h; z; tau])`. The critic has its own mixer and TD loss, is never used for acting, and carries `L_job`. This is problem 1 (seeing the targets vs `L_job`).
  - Chain: `dycon4/scripts/chain_auxq.sh` (historical; script removed 2026-12-17), under the shared training lock; tables go to `results_v4/auxq_compare_S5.txt`.
- `python3 -B -m dycon4.final_report`: the final comparison folder in `r_evals/` (see `docs/COMMANDS.md`).

## Memory ablations and several invaders (4.4.0, 2026-11-30)
**What memory v4 has.**
- **GRU:** h is carried for the whole episode; `v4.gru_reset_every: k` zeroes it every k steps.
- **Map:** updated every step. Entries are forgotten after their lifetime: resources 60, invader 30, "gone" facts 10 steps (`v4.ttl_*`).

**Arms** (seeds 1001 / 1005 / 1007):

| Tag | What |
|---|---|
| `tr_A_v4_gru5` | GRU reset every 5 steps |
| `tr_A_v4_mapS` | map lifetimes 10 / 15 / 5 |
| `tr_A_v4_gru5_mapS` | both |
| `tr_A_v4_frz5`, `tr_Bego_v4_frz5` | ε and T_r schedules frozen at 5M steps |

**Several invaders:** the evaluation sets `S5_inv2` and `S5_inv3` (`dycon/scenarios_multi_invader.py`, mode A). Report: `python3 -B -m dycon4.invaders`.

**Campaign:** `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_mem.sh` (historical; script removed 2026-12-17) (waits for `chain_fair.sh` (historical; script removed 2026-12-17)). Log: `results_v4/chain_mem.log`.

## Fair baselines: A-QMIX with memory and v4's communication (4.3.0, 2026-11-27)
Is v4's gain due to its plan and consensus, or to the memory and shared information A-QMIX lacks? The A-QMIX network gets the same memory and information as **extra observation tokens**, in the same paradigm: independent Q, QMIX mixer, TD only; no plan, no consensus. It is trained in the DyCon learner, because stock A-QMIX cannot train a carried memory. Agent: `dycon4/aqmix_comm.py`.

| Tag | Config | Memory (carried GRU) | Own map tokens | Shared map + teammate tokens (radio) | Mask |
|---|---|---|---|---|---|
| `tr_AQ_gru` | `aq_gru.yaml` | ✓ | | | $M_i$ |
| `tr_AQ_mem` | `aq_mem.yaml` | ✓ | ✓ | | $M_i$ |
| `tr_AQ_comm` | `aq_comm.yaml` | ✓ | ✓ | ✓ (K = 3, 3 060 B/step) | $M_i$ |
| `tr_AQF_mem` | `aqf_mem.yaml` | ✓ | ✓ | | $M^\ast$ |
| `tr_AQF_comm` | `aqf_comm.yaml` | ✓ | ✓ | ✓ | $M^\ast$ |

- Stock COPA, A-QMIX and A-QMIX-full are then retrained with 5 seeds (`tr_COPA2`, `tr_AQMIX2`, `tr_AQF2`), so every row of the final table is trained under the same conditions.
- **Campaign:** `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_fair.sh` (historical; script removed 2026-12-17). It waits for `chain_v4.sh` (historical; script removed 2026-12-17). Log: `results_v4/chain_fair.log`; table: `results_v4/fair_compare_S5.txt`.

## Job exploration and the job loss (v4.2, 2026-11-26)
Without them the plan collapses to "scout" for everyone; see the first campaign in `results_v4/*_fail` and the CHANGELOG entry 4.2.0.

| | What it does | Setting |
|---|---|---|
| Exploration | While training, an agent's own job is, with probability ε (the action-exploration schedule), drawn uniformly among its available jobs. The learner replays the same samples from a seed carried in the state. | `v4.job_explore` |
| Job loss | Cross-entropy of the own plan row towards $\mathrm{softmax}(V_i/\beta)$, with $V_i(t) = \max_a Q_i([h; z; \tau_t])$ for the target each job would give. It moves the plan towards the jobs the critic values most, even when the row is saturated. | `v4.lambda_job` (0.1), `v4.job_value_temp` (β = 1) |

## Campaign: consensus or communication? (`dycon4/scripts/chain_v4.sh` (historical; script removed 2026-12-17), 2026-11-26)
In v2 the gain over A-QMIX came from the messages: test-time ε = 0 cost 3.8, K = 0 cost 36 (`docs/V2_STATUS.md`). This campaign asks whether, in v4, the gain comes from the **agreement** or still from the **shared information**.

In every arm the Q-head reads [h_i; z_i; τ_i]. What changes is what agent i knew when it built z_i and τ_i:

| What agent i has | full | ε = 0 | K = 0 |
|---|---|---|---|
| Its map | merged | merged | its own sightings only |
| Teammates' position, carrying, c | yes | yes | no |
| Plan rows for teammates | its own guess averaged with teammates' copies (agreed) | its own guess only | none |
| τ_i | rules applied to the agreed jobs (consistent across agents) | the same rules applied to its own guesses (they can conflict) | alone |

A relayed row copied with ε = 0 reaches neither z_i (own row only) nor τ_i (rows heard directly only).

**Trained arms (mode A, 5 seeds each):**

| Arm | Tag | Config |
|---|---|---|
| full | `tr_A_v4` | `v4.yaml` |
| no consensus | `tr_A_v4_eps0` | `v4_eps0.yaml`: ε = 0 **and** L_acc off (no averaging, no training pressure to agree) |
| no messages | `tr_A_v4_K0` | `v4.yaml` + `--K 0` |
| full, mode B + ego | `tr_Bego_v4` | `v4.yaml` + `--obs-mode B --ego` |

- **Consensus effect** = full − no consensus.
- **Communication effect** = no consensus − no messages.
- Both use Welch's t-test.

**Test-time knockouts** of the full runs (same policy, S5), in `results_v4/<run>/robust/seed<S>_<test>/`:

| Test | Flags | Messages | Map merge | Averaging |
|---|---|---|---|---|
| `eps0` | `--eps 0` | kept | kept | off |
| `nomap` | `--no_map_share` (v4 only) | kept | off | kept |
| `eps0_nomap` | both | kept | off | off |
| `K0` | `--K 0` | none | — | — |

Packet loss 0.3 / 0.6 / 0.9 is also tested, as in v2.

**Verdict** (`dycon4.attribution`, α = 0.05, on the trained arms):

| Condition | Verdict |
|---|---|
| Consensus effect > 0 and significant, and either ≥ the communication effect or the communication effect is not significant | **consensus** |
| Communication effect significant, consensus effect not | **still communication** |
| Both significant, communication larger | **both, mostly communication** |
| Anything else | **not separable** with these seeds |

**Commands:**

| What | Command |
|---|---|
| Start (host) | `docker exec -d -w /root/marl-copa copa_lab_rtx50 bash dycon4/scripts/chain_v4.sh` (historical; script removed 2026-12-17) |
| Log | `results_v4/chain_v4.log` |
| Verdict and reports (rewritten after every step) | `results_v4/consensus_vs_comm_S5.txt`, `compare_S5.txt`, `robustness_S5.txt` |
| Check the commands without running | `CHAIN_DRY=1 bash dycon4/scripts/chain_v4.sh` (historical; script removed 2026-12-17) (inside the container) |
| Stop (inside the container) | `pkill -f "[c]hain_v4.sh"`, then `pkill -INT -f "[d]ycon4.run_seeds"` |

The chain can be resumed after a stop:
- a run whose 5 seeds have `best_val` is not retrained;
- an existing evaluation is not redone;
- an incomplete run folder is reported and left alone.

## Limitations
- **One invader slot (open problem, user 2026-11-30).** With several invaders (`S5_inv2` / `S5_inv3`) the map tracks only the **nearest seen** invader.
  - The agents still see every invader in their raw tokens.
  - The map, ψ, the intercept job and its decoded target follow one invader at a time.
  - Multi-invader results of v4 are therefore a lower bound. Possible fixes:
    - k invader slots;
    - intercept with matching across invaders, like the harvest jobs;
    - training with several invaders.
- **Not supported:**
  - mode B without `--ego` (no common frame to share the map);
  - the reconnect `obs` option;
  - `--q-read-psi`, `--invader-psi`, `--agent-id-embed`.

  The agent refuses all of these.
- **Strategy matrix and GIFs (fixed 2026-12-07):** v4 recordings name the 5 jobs R / G / B / I / S (cell = argmax letter with its probability, colour blended toward grey by 1 − p), and `dycon4.final_eval` draws the policy GIF again by default (`--no_gif` turns it off). `name_roles` still writes `role_names.json`, but the v4 readers ignore it.
- **Map limits:**
  - Map entries rely on fixed TTLs.
  - In mode B a resource taken elsewhere is only forgotten by expiry (a missed detection p_d < 1 makes "not seen" unreliable).
  - The invader prediction assumes mpe84's straight-line motion to home.
- **Matching runs on each agent's own copy.** Two agents with different copies or maps can still go for the same resource. The agreement loss L_acc and the map merge make this rarer, not impossible.
