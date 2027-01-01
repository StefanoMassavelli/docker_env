# dycon42: DyCon v4.2 (current) and v4.2 latent, consensus on per-agent belief rows

## In short
State 2026-12-18. Results at their post-campaign path, the current one in parentheses (`scripts/oneoff/reorganize_20261217_dryrun.txt`).
Code locations are relative to `dycon42/` unless a package is named.

### What it does
Every step, each agent picks one of v4's five jobs (harvest red / green / blue, intercept, scout) and the team agrees on
who does what without a coordinator. Each agent holds a claim table: for every teammate, a job and its certainty p (the
claimant's softmax probability). In 3 fixed rounds per step (`config/v42.yaml`) the agents exchange their tables and keep,
per teammate, the claim with the largest `p * gamma**age` (`belief.py:39`), each claimant counting only with its freshest
claim (`belief.py:49-53`); in the middle round each agent re-scores its own
job from what the others claim (learned response `Delta_self`, `agent.py:361`). The agreed job becomes a target by v4's fixed
rule (greedy matching of same-colour harvesters, scout ring; `explicit.py:53`) and the Q-head picks the move. Why: a certainty
lets a sure teammate decide a job; the aim is complementary jobs and more reward (`explicit.py:1-3`). Self-contained since
2026-12-17: v5's parts are `jobs.py` and `v5_agent.py`, Mag1's intent labels `install.py:67,182` (v5: `archive/v5/`).
v4.3 (`dycon43/`) = this minus `Delta_self`: a fixed max rule with a convergence proof, freshness first, then p
(`dycon43/consensus.py:40-63`), so a teammate cannot relay an agent's old own claim back over its fresh proposal.

### What it needs (inputs)
- Observations: mode A (mode B runs with `--ego` since 2027-01-01, never trained), the local keys `o, e, m, c, alive, links, delay` (+ `rc` with the reconnect option, `dycon/modules/agent.py:47`);
  any other key is refused (`agent.py:183`). Observation radius 0.1 L (`dycon/config/dycon.yaml:27`).
- Messages, every round (`agent.py:247`): the claim table `L [N, 5 + 2]` (p * one-hot job, claimant, round), `known`, `age`,
  `c`, and `psi` (47 = v4's 46: own position, held colour, 8-entry map; + a per-step priority that breaks ties, `agent.py:203`).
- Memory: GRU state h, v4's map (entries expire after 60 / 30 / 10 steps, `dycon4/config/defaults.yaml:32-34`), claim table.
- Config: `config/v42.yaml` over the `v42:` section of `config/defaults.yaml`; `v5.job_mode: latent` is only the build path.
- Training only (centralised): replay windows stored in float16 (`install.py:35`), pushed 8 steps late with the intent label
  (`install.py:67`), and the global state for the mixer (`dycon/learner.py:279`).

### Where the learning is
| Module | Defined | Trained by (loss, file:line) |
|---|---|---|
| encoder `LocalEncoder` | `v5_agent.py:53` | TD; L_job / L_pred through e_i |
| GRU `rnn` | `v5_agent.py:60` | TD (and the aux losses through h_prev) |
| own proposal `pi_self` | `agent.py:94` | L_job = CE(own logits at round 0 and after the response, pi*), `agent.py:400-405` |
| teammate prediction `pi_pred` | `agent.py:95` | L_pred = CE(prediction of j, pi*_j), pairs heard directly, `agent.py:406-410` |
| context attention `ctx_q/k/v` | `agent.py:97-99` | TD (the Q-head reads ctx) and L_job (through `Delta_self`) |
| response `Delta_self` (starts at 0) | `agent.py:100-102` | L_job and L_int = -log P(own job's entry = entry reached 12 steps later), `agent.py:413-424` |
| Q-head | `agent.py:103` | TD, `dycon/learner.py:389`; also gives pi* = softmax(V / beta), no gradient, `agent.py:327-334` |
| mixer A-QMIX (arm vdn: sum) | `dycon/learner.py:76` | TD |
| learned map merge (arm lmerge only) | `lmerge.py:28` | L_map = presence BCE + position MSE vs the truth, `lmerge.py:78` |
| target head (diagnostic) | `v5_agent.py:63` | L_target on detached inputs, trains only itself (`dycon/learner.py:400-403`) |

Total `L = L_td + 0.1 L_job + 0.1 L_pred + 0.1 L_int (+ 0.1 L_map)` (`install.py:254-256`; weights `config/defaults.yaml`).
Not learned: the max fusion (`belief.py`), job masks and decoding (`explicit.py`). The v4 scorer (`v5_agent.py:55`) is never
called; two old decoders are built and deleted (`agent.py:92`, `explicit.py:40`) only to keep the seeded weights identical.

### What it achieves
S5, best_val, 12 seeds, radius 0.1 L, all seeds kept, Welch vs v4
(`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt` (was `results_v42/v42_12_compare_S5.txt`)):

| Rank | Run | Reward | vs `+v4A_std` |
|---|---|---|---|
| 1 | `+COPA_std` | 164.9 ± 14.6 | +30.8 (p = 0.000) |
| 2 | `+mag1A` (code deleted, record only) | 153.0 ± 11.6 | +19.0 (p = 0.002) |
| 3 | **`+v42A` (v4.2)** | **144.6 ± 10.2** | +10.6 (p = 0.054); paired p = 0.023 (`v42_12_vs_v4_paired.txt`, same folder) |
| 4 | `+v5A_fl` (archived) | 140.2 ± 15.4 | +6.1 (p = 0.332) |
| 5 | `+v4A_std` | 134.1 ± 14.7 | |
| 6 | `+AQMIX_memComm` | 125.3 ± 6.7 | -8.8 (p = 0.079) |
| 7 | `+AQMIX_std` | 113.0 ± 13.0 | -21.1 (p = 0.001) |

The lead over v4 is suggestive (Welch p = 0.054, Mann-Whitney p = 0.089; developed on the same test set). The lead over A-QMIX
with memory and radio is clear: +19.3 on the same 12 seeds (paired p = 0.0001). v4.2 stays below COPA (-20.3, p = 0.001, same file). 6-seed arms (1001-1011), paired, best first:
1. `tr_A_v42_noCons` 152.6 vs `tr_A_v42` 150.7 (+1.9, p = 0.698): dropping the claim exchange loses nothing measurable
   (`ablations/v4.2/noCons/data/v42_noCons_paired.txt` (was `results_v42/v42_noCons_paired.txt`)).
2. `tr_A_v42` 150.7 vs `+v4A_std` 143.2 (+7.5, p = 0.230; `ablations/v4.2/_reference/data/v42_vs_v4_paired.txt` (was `results_v42/v42_vs_v4_paired.txt`)).
3. `tr_A_v42_lmerge` 144.5 vs `tr_A_v42` 150.7 (-6.2, p = 0.139): the learned map merge does not help
   (`ablations/v4.2/lmerge/data/v42_lmerge_paired.txt` (was `results_v42/v42_lmerge_paired.txt`; new path by the ARM rule, `scripts/oneoff/reorganize_20261217.py:76`)).
Radius 0.2 L: 155.8 vs v4 155.3, p = 0.853 (`ablations/v4.2/obs02/data/v42_obs02_paired.txt` (was `results_v42/v42_obs02_paired.txt`)). Not more
complementary: same-target pairs 0.32 vs v4 0.18 (`ablations/v4.2/_tables/data/v42_homogeneity.txt` (was `results_v42/v42_homogeneity.txt`)).

## Ablation switches (user 2026-12-17)
Each default keeps v4.2 unchanged, with the same seeded weights (`tests/test_v42_ablations.py:48`). Config `config/v42_<arm>.yaml`;
chain `scripts/chain_ablations_20261217.sh` (6 seeds each, results in `ablations/v4.2/<arm>/data`).

| Arm | Switch | What it removes | Code |
|---|---|---|---|
| noGRU | `v4.gru_reset_every: 1` | recurrent memory (h zeroed before every use) | `agent.py:210-213`, `agent.py:309-310` |
| noMapMem | `v4.ttl_resource / ttl_invader / ttl_absent: 0` | map memory (this step's sightings and messages only) | `dycon4/tasks.py:103-106` |
| noMem | both of the above | all memory except the claim table | as above |
| noPred | `v42.predict_teammates: false`, `lambda_pred: 0` | round-0 predictions of teammates | `agent.py:232-233` |
| flatCert | `v42.certainty: flat` | the certainty (every claim p = 1: freshest wins) | `agent.py:222-223`, `agent.py:286-287` |
| noCtxQ | `v42.q_reads_ctx: false` | the consensus context in the Q-head | `agent.py:320-321` |
| vdn | `model.mixer: vdn` | the A-QMIX mixer (Q_tot = sum of Q_i) | `dycon/learner.py:70`, `dycon/learner.py:76` |

Earlier arms (2026-12-16): noCons (`v42.exchange_claims: false`, `agent.py:261-262`), lmerge (`v42.map_merge: learned`,
`agent.py:109`, `agent.py:280`; training now (finished 2026-12-18: 144.5, see "In short"), `ablations/v4.2/lmerge/data/chain_v42_lmerge.log` (was
`results_v42/chain_v42_lmerge.log`)), K5 (`consensus.K: 5`), coefficient arms `config/arms/v42_{job,pred,int}{0,2,3}.yaml`.
Tests: `python3 -B -m unittest dycon42.tests.test_v42_ablations dycon42.tests.test_v42_arms`.
Not to be confused with noMapMem: the live campaign's arm noMap (user 2026-12-18, `v4.share_map: false`: no map sharing,
map memory kept; config only in the live tree, `results_v42/chain_v42_noMap.log`). K5 (5 rounds) and the nine loss-weight arms are done: nothing beats the default (`ablations/v4.2/README.md`).
Update 2026-12-18, 20:12 JST: noMap finished at 18:59: 138.1 vs 150.7, paired −12.6 (sd 14.0, p = 0.077), Welch
p = 0.033 (`results_v42/v42_noMap_paired.txt`, `results_v42/v42_noMap_compare_S5.txt`); K5 started at 19:00.

## Out of date in the text below (2026-12-17 reorganisation)
- `config/v42_latent.yaml`, `tests/test_v42_latent.py`, `scripts/chain_v42_latent.sh` and `dycon5` are in `archive/v5/`;
  `v42.jobs: latent` is refused (`agent.py:435`) and the default config is `config/v42.yaml` (`install.py:28`).
- `dycon42/scripts/chain_v42_{12,K6,obs02}.sh` are removed (git history); chains now go through `scripts/chain_arm.sh`.
- `results_v42/` becomes `results/<date>_v4.2/data` or `$DYCON_RESULTS_ROOT` (`dycon/paths.py:51`).

## Before 2026-12-17 (kept as written)
**Renamed 2026-12-15 (user):** DyCon v6 → **v4.2 latent** (latent jobs; tag `tr_A_v42_latent`), v6x → **v4.2** (v4's explicit jobs, 3 fixed rounds; tag `tr_A_v42`), package `dycon6` → `dycon42`, `results_v6` → `results_v42`, config section `v6:` → `v42:` (old configs with `v6:` still load). Names in older text, quotes included, were updated by `scripts/oneoff/rename_v6_to_v42.py`.
Design, implementation notes and results: `docs/DYCON42_FEASIBILITY.md`. Algorithm summary: `docs/ALGORITHMS.md` §13.

**v4.2 (explicit jobs, the current DyCon) is described at the end of this file.**

**What v4.2 latent is.** DyCon v5 FL with the plan replaced:
- every agent holds a **claim row**: for each agent, a latent job and its certainty (the claimant's softmax
  probability at T = 1);
- claims are fused **per agent by the maximum** over **dynamic consensus rounds**: an agent sends only when its row
  changed, and the step's consensus ends when nobody sends (cap `consensus.K` = 6). `v42.fixed_rounds: true` gives a
  fixed number of rounds instead;
- the agent responds with its own job to what the others intend; a more certain teammate can decide its job;
- a **public decoder** turns any agent's job into a target from data every holder has.

Mode A only. A patch layer over `dycon5` (`dycon42/install.py`); results go to `results_v42/`.

| Command (inside the container, from `/root/marl-copa`) | What it does |
|---|---|
| `python3 -B -m dycon42.train --tag TAG --seed 1001` | train one seed (`--config dycon42/config/v42_latent.yaml` by default) |
| `python3 -B -m dycon42.run_seeds --tag TAG --seeds 1001 1003 --max_parallel 3` | several seeds |
| `python3 -B -m dycon42.final_eval --run TAG/dycon/seed1001 --set S5 --no_gif` | final evaluation |
| `python3 -B -m dycon42.homogeneity --root results_v42 --tag TAG --gate 0.25` | problem-3 measure (same-target pairs) and gate |
| `python3 -B -m unittest discover -s dycon42/tests -t .` | tests |
| `bash dycon42/scripts/chain_v42_latent.sh` (historical; script removed 2026-12-17; archived as `archive/v5/chain_v42_latent.sh`) | the 12-seed chain with the 3-seed gate (see `docs/COMMANDS.md`) |

**Strategy matrix:** recorded at every checkpoint; dashboard `/strategy`, "Matrix (DyCon v4.2 latent)". Each cell is one claim:
- the job number;
- its certainty (the colour fades to grey as it falls);
- a small square for the map entry the job points to.

The diagonal is the job the agent will do, always at 100 %, with "←l" when teammate l's claim decided it.

## v4.2: explicit jobs (the current DyCon, 2026-12-15)
`--config dycon42/config/v42.yaml` (`v42.jobs: explicit`, `v42.fixed_rounds: true`, `consensus.K: 3`;
`dycon42/explicit.py`). The same claim rows, softmax certainty and max fusion, but on v4's five named jobs (harvest
red / green / blue, intercept, scout), with **3 fixed rounds** (fuse / respond and fuse / announce).
- Only available jobs can be claimed (v4's mask: a known resource of the colour, a known invader; scout always).
- The own target is v4's rule on the claim table: two agents claimed on the same colour take different resources
  (greedy matching), scouts spread on the guard ring.
- Replay windows are float16 (19.5 KB); about 11.3 GB of host RAM per training, 3 at once.

| Run | Seeds | S5 | Notes |
|---|---|---|---|
| `tr_A_v42` | 6 | **150.7 ± 6.0**, defence 80.4 % | v4 on the same seeds 143.2 (+7.5, paired p = 0.23) |
| `tr_A_v42_obs02` | 6 (done) | 155.8 | radius 0.2 L; v4 at the same radius and seeds 155.3 (paired p = 0.85, equal) |
| `+v42A` | 12 (done) | **144.6 ± 10.2** | `tr_A_v42` + 1013-1023; v4 on the same 12 seeds 134.1 (paired +10.6, p = 0.023) |
| `tr_A_v42_latent` | 3 | 132.9 | latent jobs; gate failed |

Chains: `scripts/chain_v42_obs02.sh` (historical; script removed 2026-12-17), `scripts/chain_v42_12.sh` (historical; script removed 2026-12-17). Historical: `scripts/chain_v42_K6.sh` (historical; script removed 2026-12-17) (dynamic rounds,
aborted). Paired test: `python3 -B -m dycon42.paired --tag TAG [--ref REF]`. Tests: `python3 -B -m unittest dycon42.tests.test_v42`.
Full commands: `docs/COMMANDS.md` "DyCon v4.2 (2026-12-15)". Results and ablation plan: `docs/TECHNICAL_REPORT.md` Research log §23 (Appendix A; current state in Parts 4.5, 5 and 6).
