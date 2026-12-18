# ablations/v4/: what each part of DyCon v4 is worth

*Written 2026-12-18 on branch `reorg-v43`, before the move. The folders below are filled once, after campaign
2026-12-17, by `scripts/oneoff/reorganize_20261217.py --apply`; the list is its dry run
`scripts/oneoff/reorganize_20261217_dryrun.txt`. That script neither moves nor trips on this README: it only moves items
of the old roots (`reorganize_20261217.py:41, 238-245`) and refuses only destinations that exist (`:351`). Paths: new
path first, old path in parentheses. Code: [`dycon4/README.md`](../../dycon4/README.md). Plan of the learned-layer
ablations (v4 tables T2-T4 included): [`docs/ABLATION_PLAN_LEARNING_LAYERS.md`](../../docs/ABLATION_PLAN_LEARNING_LAYERS.md).*

## In short

### What it does
DyCon v4 (`dycon4/README.md`, "In short"): each agent keeps a rule-based map, sends `(id, c, ψ, plan rows)` by radio and
agrees with its neighbours on a plan over 5 job types in K = 3 rounds of logit averaging; a fixed rule turns the agreed
job into a target; the Q-head acts on `[h; z; τ]`. Each folder retrains v4 with **one** part removed or changed, so a
loss can be blamed on that part: consensus (`eps0`, `noCons_12seeds`, `K0`, `c4`, `cevent`), memory (`gru5/37/73`,
`mapS`, `gru5_mapS`), plan → action path (`noplanQ`, `auxQ`), schedules (`frz5`), view radius (`obs02/05/inf`), mode B
sensing (`modeB*`). Why: v4 beats stock A-QMIX (134.1 vs 113.0, 12 seeds, p 0.001, file b), and we need to know which part pays.

### What it needs (inputs)
- Observations, local only (`dycon/modules/agent.py:46-49`): mode A `o, e, m, c, alive, links, delay`, radius 0.1 L
  (`dycon/config/dycon.yaml:27`); `modeB*`: a cone. Messages: id, c, ψ (46: position, held colour, map), plan rows.
- Config: `dycon/config/dycon.yaml` + `dycon4/config/defaults.yaml` + `dycon4/config/v4.yaml` + the arm's change
  (overlay `dycon4/config/v4_<arm>.yaml`, or a flag: `--K 0`, `--obs-radius`, `--freeze-schedules-at 5000000`).
- Data: stored scenario sets (`val35` picks `best_val`, `S5` tests; `dycon/README.md`, "What it needs"); training
  only: the global state and mask M* for the mixer (`dycon/learner.py:279`).

### Where the learning is
| Learned module | Defined | Trained by |
|---|---|---|
| encoder (token projections, masked MHA, MLP) | `dycon/modules/encoder.py:89-95`, built `dycon4/agent.py:71` | every loss |
| proposal scorer + consensus attention | `dycon4/consensus.py:48-51`, `dycon/modules/consensus.py:97-100` | L_TD (via z, τ), L_acc, L_MI, L_coh, L_job |
| GRU `[e; a_prev; z_prev]`; Q-head `MLP([h; z; τ])` | `dycon4/agent.py:76`; `:77` | L_TD |
| QMIX mixer (training only) | `dycon/learner.py:238` | L_TD = MSE to r + γ max Q_tot' (`dycon/learner.py:389`) |
| role posterior (training only); colour head (diagnostic, detached inputs) | `dycon/learner.py:239`; `dycon4/agent.py:79` | L_MI (`dycon/learner.py:392-394`); L_target only |

Loss = L_TD + 0.01 L_acc + 0.001 L_MI + 0.01 L_coh + 0.1 L_job (`dycon4/agent.py:218-241`, `dycon4/install.py:174`). `eps0`
drops L_acc (`dycon4/config/v4_eps0.yaml:14`); `noplanQ`: `Q = MLP(h)`, no L_job (`dycon4/agent_noplan.py:77, 162`); `auxQ`
adds `q_aux` with its own TD loss (`dycon4/agent_auxq.py:34, 69`).

### What it achieves (S5, best_val, mean ± std over seeds, Welch t-test)
Files (each was `results_v4/<same name>`): a = `ablations/v4/_tables/data/v4abl_compare_S5.txt`, b = `ablations/v4/auxQ/data/
auxq_compare_S5.txt`, c = `ablations/v4/_tables/data/mem_compare_S5.txt`, d = `ablations/v4/_tables/data/obs_compare_S5.txt`.
**Same 6 seeds (1001-1011), all kept, vs `+v4A_std` 143.2 ± 10.3:**

| Rank | Folder | Reward | vs v4 (p) | File |
|---|---|---|---|---|
| 1 | `c4` (consensus every 4 steps) | 133.2 ± 14.1 | −10.0 (0.194) | a |
| 2 | `cevent` (consensus on events) | 131.4 ± 12.3 | −11.8 (0.103) | a |
| 3 | `gru73` (GRU reset every 73 steps) | 130.1 ± 11.9 | −13.1 (0.069) | a |
| 3 | `noCons_12seeds` (ε = 0, no L_acc; its 6 seeds) | 130.1 ± 12.3 | −13.1 (0.075) | b |
| 5 | `gru37` (GRU reset every 37 steps) | 128.7 ± 13.1 | −14.5 (0.061) | a |
| 6 | `auxQ` (plan only in an aux critic) | 117.4 ± 3.7 | −25.8 (0.001) | b |
| 7 | `noplanQ` (plan cut from the Q-head) | 114.7 ± 21.4 | −28.6 (0.021) | b |

**Seeds 1001 / 1005 / 1007 vs `tr_A_v4` 148.4 ± 4.3:**

| Rank | Folder | Reward | vs v4 (p) | File |
|---|---|---|---|---|
| 1 | `gru5_mapS` | 135.4 ± 21.5 | −13.0 (0.406) | c |
| 2 | `eps0` (no averaging, no L_acc) | 133.2 ± 16.1 | −15.2 (0.240) | c |
| 3 | `mapS` (map lifetimes 10 / 15 / 5) | 130.7 ± 16.3 | −17.7 (0.196) | c |
| 4 | `frz5` (ε, T_r schedules frozen at 5 M) | 128.9 ± 12.9 | −19.5 (0.108) | c |
| 5 | `K0` (no messages) | 125.8 ± 8.8 | −22.6 (0.030) | c |
| 6 | `gru5` (GRU reset every 5 steps) | 123.4 ± 6.6 | −25.0 (0.008) | c |

- View radius and mode B sensing (not parts of v4, but of what it observes): tables in "Sensing arms" below.
- Reading: the plan must reach the Q-head (`noplanQ`, `auxQ`); a 5-step memory (`gru5`) and no messages (`K0`) cost
  significantly on 3 seeds; the agreement alone (`noCons_12seeds`, 12 seeds) costs −12.1 (p 0.017) with 2 outliers removed
  but −4.1 (p 0.453) with all seeds (b); consensus vs communication is "not separable"
  (`ablations/v4/_tables/data/consensus_vs_comm_S5.txt`, was `results_v4/consensus_vs_comm_S5.txt`).

## The folders (from the dry run; method `v4`, rule `reorganize_20261217.py:135-143`)
Run folders go to `<folder>/data/<TAG>/`. Mode A unless "mode B". Seeds: 1001 / 1005 / 1007 (3), 1001-1009 (5), 1001-1011 (6).

| Folder | Run (was `results_v4/<TAG>`) | What is removed or changed | How (config / flag) | Seeds |
|---|---|---|---|---|
| `_reference` | `tr_A_v4` + export `eval_20261127_225045` | nothing: the base run (142.5 ± 11.4, `ablations/v4/_tables/data/compare_S5.txt`, was `results_v4/compare_S5.txt`) | `dycon4/config/v4.yaml` | 5 |
| `_tables` | none: shared tables and chain logs | `compare`, `robustness`, `consensus_vs_comm`, `mem_compare`, `obs_compare`, `obs_invaders`, `invaders`, `v4abl_compare` (`_S5.txt`), `v4abl_outliers.txt`, `chain_{v4,v4_fail,mem,obs,v4abl}.log` | | |
| `eps0` | `tr_A_v4_eps0` | the agreement: no averaging (ε = 0) and no L_acc | `v4_eps0.yaml` | 5 |
| `noCons_12seeds` | `+v4A_noCons` | same as `eps0`, 12 seeds | `v4_eps0.yaml` | 12 |
| `K0` | `tr_A_v4_K0` | every message (K = 0) | `--K 0` | 5 |
| `c4` | `tr_A_v4_c4` | consensus only every 4 steps | `v4_c4.yaml` (`replan_every: 4`) | 6 |
| `cevent` | `tr_A_v4_cevent` | consensus only when something new is seen | `v4_cevent.yaml` (`replan_every: 0`) | 6 |
| `gru5` / `gru37` / `gru73` | `tr_A_v4_gru{5,37,73}` | GRU memory, zeroed every 5 / 37 / 73 steps | `v4_gru{5,37,73}.yaml` | 3 / 6 / 6 |
| `mapS` | `tr_A_v4_mapS` | map memory: lifetimes 10 / 15 / 5 instead of 60 / 30 / 10 | `v4_mapshort.yaml` | 3 |
| `gru5_mapS` | `tr_A_v4_gru5_mapS` | both memories | `v4_gru5_mapshort.yaml` | 3 |
| `noplanQ` | `tr_A_v4_noplanQ` + `noplanq_*`, `chain_noplanq.log` | the plan as Q-head input | `v4_noplanq.yaml` | 6 |
| `auxQ` | `tr_A_v4_auxQ` + `auxq_*`, `chain_auxq.log` | the plan as input; kept only in an aux critic | `v4_auxq.yaml` | 6 |
| `frz5` | `tr_A_v4_frz5` | late training: ε and T_r schedules frozen at 5 M steps | `--freeze-schedules-at 5000000` | 3 |
| `obs02` / `obs05` / `obsinf` | `tr_A_v4_obs{02,05,inf}` | view radius 0.2 L / 0.5 L / unlimited (v4: 0.1 L) | `--obs-radius 0.2 / 0.5 / inf` | 3 |
| `modeB` | `tr_Bego_v4` | mode A sensing → 120° cone, 1.126 m, with ego features | `--obs-mode B --ego` | 5 |
| `modeB_c30` / `_c60` / `_c90` | `tr_Bego_v4_c{30,60,90}` | cone angle; range 2.252 / 1.592 / 1.300 m keeps the area of 120° / 1.126 m (30 · 2.252² ≈ 120 · 1.126²) | `--fov-deg`, `--fov-range-m` | 3 |
| `modeB_c120r2` / `_c120r325` | `tr_Bego_v4_c120r{2,325}` | cone range 2 m / 3.25 m | `--fov-deg 120 --fov-range-m 2.0 / 3.25` | 3 |
| `modeB_frz5` | `tr_Bego_v4_frz5` | `frz5` in mode B | as `frz5` | 3 |

Flags and tags: `ablations/v4/_tables/data/chain_{mem,obs,v4,v4abl}.log` (was `results_v4/chain_*.log`), lines `=== <TAG> (...)`.
Not here: the 12-seed v4 runs (`results/2026-12-04_seeds12/data/+v4A_std`, `results/2026-12-06_seeds12/data/+v4A_obs02`,
`results/2026-12-08_seeds12-modeB/data/+v4B_std`), the failed first campaign (deleted, `tr_A_v4_fail`), and the
pre-v4 ablations `tr_A_abl_*` (`archive/pre-v4/data/`). Test-time knockouts (`eps0`, `nomap`, `K0` on the trained
`tr_A_v4`, no retraining) are in `ablations/v4/_tables/data/robustness_S5.txt` (was `results_v4/robustness_S5.txt`): −2.5, −0.5, −6.2.

## Sensing arms (same seeds 1001 / 1005 / 1007; files c, d of "In short")
They change what v4 observes, not a part of v4. Mode A, Welch vs `tr_A_v4` 148.4 ± 4.3 (d):

| Rank | Folder | Reward | vs v4 (p) |
|---|---|---|---|
| 1 | `obs02` (radius 0.2 L) | 156.6 ± 1.3 | +8.3 (0.071) |
| 2 | `obs05` (radius 0.5 L) | 144.2 ± 6.9 | −4.2 (0.431) |
| 3 | `obsinf` (no view limit) | 116.9 ± 19.3 | −31.4 (0.100) |

Mode B + ego, Welch vs `tr_Bego_v4` (120° / 1.126 m) 113.1 ± 3.5 (c for `frz5`, d for the cones):

| Rank | Folder | Reward | vs `tr_Bego_v4` (p) |
|---|---|---|---|
| 1 | `modeB_c120r325` | 135.9 ± 6.4 | +22.8 (0.011) |
| 2 | `modeB_c120r2` | 133.8 ± 3.0 | +20.6 (0.002) |
| 3 | `modeB_frz5` | 120.4 ± 1.9 | +7.2 (0.048) |
| 4 | `modeB_c60` | 115.6 ± 2.0 | +2.4 (0.364) |
| 5 | `modeB_c90` | 114.3 ± 3.8 | +1.2 (0.704) |
| 6 | `modeB_c30` | 111.1 ± 2.3 | −2.0 (0.455) |

`obsinf` is 31.4 lower, but with 3 seeds and sd 19.3 that is not significant (p 0.100).
