# ablations/A-QMIX/: A-QMIX with more memory, information or view, to test what v4's gain is made of

*Written 2026-12-18 on branch `reorg-v43`, before the move. The folders are filled once, after campaign 2026-12-17, by
`scripts/oneoff/reorganize_20261217.py --apply` (dry run: `scripts/oneoff/reorganize_20261217_dryrun.txt`; rule:
`tr_AQ*` → `ablations/A-QMIX/<tag without tr_>/data/`, `reorganize_20261217.py:144-145`). The script neither moves nor
trips on this README (it moves only items of the old roots, lines 41, 238-245; it refuses only existing destinations,
line 351). Paths: new path first, old path in parentheses. Code: stock A-QMIX = COPA's author code,
[`copa/README.md`](../../copa/README.md), run by [`dycon/baselines.py`](../../dycon/baselines.py); the fair baselines =
[`dycon4/aqmix_comm.py`](../../dycon4/aqmix_comm.py), described in [`dycon4/README.md`](../../dycon4/README.md), "Fair
baselines". Learned-layer plan (A-QMIX mixer, `vdn` arm): [`docs/ABLATION_PLAN_LEARNING_LAYERS.md`](../../docs/ABLATION_PLAN_LEARNING_LAYERS.md) §3.10.*

## In short

### What it does
A-QMIX (attention QMIX, COPA's baseline): every agent attends over the entities it sees, updates a GRU and outputs a
Q-value per action; a monotonic mixer turns them into a team value (`copa/README.md`, "What it does"). It has no
communication and no plan. The folders here **add** one thing at a time, in A-QMIX's own paradigm (independent Q, QMIX
mixer, TD only, no plan, no consensus; `dycon4/aqmix_comm.py:1-22`): a carried GRU memory (`AQ_gru`), + the own v4 map
(`AQ_mem`), + v4's radio as teammate tokens (`AQ_comm`), the global mask M* (`AQF2`, `AQF_mem`, `AQF_comm`), a wider view
(`AQMIX_obs02`). Why: is v4's gain over A-QMIX its plan and consensus, or only the memory and information A-QMIX lacks?

### What it needs (inputs)
- Observations: own features `o`, entities `e`, visibility mask `m` (radius 0.1 L; `AQMIX_obs02`: 0.2 L), attributes
  `c` (`copa/README.md`, "What it needs"); the `AQF*` runs use the global mask M* instead of `m`
  (`AQF2`: COPA's `aqmix+full`, `copa/README.md`; `AQF_*`: `dycon4/aqmix_comm.py:14`).
- Extra tokens (fair baselines): 8 own-map tokens (`v4.aq_map`), one teammate token per sender heard over v4's radio,
  whose ψ (46) carries position, held colour and map (`v4.aq_comm`, `dycon4/aqmix_comm.py:9-13`). Mode A only (`:178`).
- Config: stock `dycon.train --method aqmix | aqmix_full` (`support/common.py:13`) with COPA's values (`dycon/config/dycon.yaml:196-204`); fair
  `dycon4/config/{aq_gru,aq_mem,aq_comm,aqf_mem,aqf_comm}.yaml` (TD only, every DyCon loss refused, `dycon4/aqmix_comm.py:188-191`).
- Training only: the full state for the mixer's hypernetworks (`copa/README.md`, "What it needs").

### Where the learning is
| Learned module | Defined | Trained by |
|---|---|---|
| stock: encoders, masked attention, MLP, GRU, Q-head | `copa/modules/agent.py:67-93` | TD (MSE), `copa/modules/q_learner.py:190-191`, step `:245` |
| stock: mixer, 4 attention hypernetworks over the state | `copa/modules/mixer.py:72-97` | same TD loss |
| fair: token encoders (agent, entity, map, teammate), MHA, MLP, carried GRU, Q-head | `dycon4/aqmix_comm.py:67-76` | L_TD only |
| fair: COPA's A-QMIX mixer, in the DyCon learner | `dycon/learner.py:238` | L_TD = MSE to r + γ max Q_tot' (`dycon/learner.py:389`) |

Why the fair runs use the DyCon learner: it stores the carried state at the window start, so the GRU memory is
replayed; stock A-QMIX restarts every training window from 0 (`dycon4/aqmix_comm.py:6-8`).

### What it achieves (S5, best_val, mean ± std over seeds, Welch t-test)
File: `ablations/A-QMIX/_tables/data/fair_compare_S5.txt` (was `results_v4/fair_compare_S5.txt`), both sections.

| Rank | Folder (run) | Seeds | Reward | vs stock `tr_AQMIX2` (p) | vs v4 `tr_A_v4` (p) |
|---|---|---|---|---|---|
| 1 | `AQF_mem` (M* + GRU + own map) | 4 | 177.8 ± 7.3 | +66.5 (0.000) | +35.3 (0.001) |
| 2 | `AQF_comm` (M* + GRU + map + radio) | 5 | 166.5 ± 15.3 | +55.2 (0.000) | +24.0 (0.025) |
| 3 | `AQF2` (A-QMIX-full, M*) | 5 | 148.5 ± 31.8 | +37.2 (0.057) | +5.9 (0.711) |
| 4 | v4 (`ablations/v4/_reference`) | 5 | 142.5 ± 11.4 | +31.2 (0.003) | |
| 5 | `AQ_comm` (GRU + map + radio) | 5 | 123.8 ± 8.0 | +12.5 (0.097) | −18.7 (0.019) |
| 6 | `AQ_mem` (GRU + own map) | 5 | 122.9 ± 22.5 | +11.6 (0.348) | −19.6 (0.133) |
| 7 | `AQMIX1` (stock A-QMIX) | 10 | 113.8 ± 14.0 | +2.4 (0.735) | −28.8 (0.002) |
| 8 | `tr_AQMIX2` (stock, retrained; `archive/pre-v4/data/`) | 5 | 111.3 ± 12.2 | | −31.2 (0.003) |
| 9 | `AQ_gru` (carried GRU only) | 5 | 109.1 ± 5.1 | −2.2 (0.725) | −33.4 (0.001) |

- `AQF_mem` seed 1003 (29.6, collapsed) is excluded by the user's decision of 2026-11-30 (same file).
- Reading: memory alone adds nothing (`AQ_gru`); map and radio add about 12 (not significant); with the same radio
  A-QMIX stays below v4 (`AQ_comm` −18.7, p 0.019; 12 seeds `+AQMIX_memComm` 125.3 vs 134.1, −8.8, p 0.079, all seeds:
  `ablations/v4/auxQ/data/auxq_compare_S5.txt`, was `results_v4/auxq_compare_S5.txt`). Only the global mask M* lifts
  A-QMIX above v4: it sees more than any decentralised agent.
- `AQMIX_obs02` (radius 0.2 L, 3 seeds): 149.4 ± 4.4, vs v4.2 at 0.2 L −5.5 (p 0.144), outliers removed:
  `results/2026-12-16_v42_report/data/13_obs02_S5.txt` (was `r_evals/v42_report_20261216/13_obs02_S5.txt`).
  With 3 invaders (set S5_inv3) it is 172.8 ± 1.9, −10.3 vs v4 at 0.2 L (p 0.019): `results/2026-12-03_evals/data/
  4_obs02_vs_baselines_S5_inv3/tier_list.txt` (was `r_evals/evals_20261203/4_obs02_vs_baselines_S5_inv3/tier_list.txt`).

## The folders (from the dry run; every run was `results_v4/<TAG>`)
| Folder | Run | What is added to stock A-QMIX | How | Seeds |
|---|---|---|---|---|
| `AQMIX1` | `tr_AQMIX1` | nothing: stock A-QMIX (COPA code) | `--method aqmix` | 10 (1001-1019) |
| `AQF2` | `tr_AQF2` (+ its 20 `dashboard/` files that exist only in `results/tr_AQF2`, merged first: `reorganize_20261217.py:49`) | the global mask M* (A-QMIX-full, an oracle view) | `--method aqmix_full` | 5 |
| `AQ_gru` | `tr_AQ_gru` | a GRU state carried for the whole episode | `aq_gru.yaml` | 5 |
| `AQ_mem` | `tr_AQ_mem` | + the own v4 map as 8 tokens | `aq_mem.yaml` | 5 |
| `AQ_comm` | `tr_AQ_comm` | + v4's radio (K = 3), merged maps and teammate tokens | `aq_comm.yaml` | 5 |
| `AQF_mem` | `tr_AQF_mem` | `AQ_mem` with M* | `aqf_mem.yaml` | 5 (1 excluded) |
| `AQF_comm` | `tr_AQF_comm` | `AQ_comm` with M* | `aqf_comm.yaml` | 5 |
| `AQMIX_obs02` | `tr_AQMIX_obs02` | view radius 0.2 L (stock otherwise) | `rho_o_frac: 0.2` | 3 (1001, 1005, 1007) |
| `_tables` | none | `fair_compare_S5.txt`, `fair_robustness_S5.txt`, `chain_fair.log` | | |

Configs are in `dycon4/config/`. Launch lines: `ablations/A-QMIX/_tables/data/chain_fair.log` (was
`results_v4/chain_fair.log`), `=== <TAG> (<config>)`; `AQMIX_obs02`: `results/2026-12-03_evals/data/chain_evals.log`
(was `results_v4/chain_evals.log`). The `results/` copies of `tr_AQMIX1`, `tr_AQF2`, `tr_AQMIX_obs02` are
identical to these runs or byte prefixes of them and are deleted (dry run, "Duplicates"). Not here: the 12-seed runs `+AQMIX_std`
and `+AQMIX_memComm` (`results/2026-12-06_seeds12/data/`), and the older `tr_AQMIX2`, `tr_AQF1` (`archive/pre-v4/data/`).
