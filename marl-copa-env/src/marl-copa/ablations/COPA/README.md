# ablations/COPA/: COPA (coach + players), the upper reference, retrained and with a wider view

*Written 2026-12-18 on branch `reorg-v43`, before the move. The folders are filled once, after campaign 2026-12-17, by
`scripts/oneoff/reorganize_20261217.py --apply` (dry run: `scripts/oneoff/reorganize_20261217_dryrun.txt`; rule:
`tr_COPA*` → `ablations/COPA/<tag without tr_>/data/`, `reorganize_20261217.py:146-147`). The script neither moves nor
trips on this README (it moves only items of the old roots, lines 41, 238-245; it refuses only existing destinations,
line 351). Paths: new path first, old path in parentheses. Code: COPA's author code, [`copa/README.md`](../../copa/README.md),
run unmodified by [`dycon/baselines.py`](../../dycon/baselines.py) ([`dycon/README.md`](../../dycon/README.md)). COPA is
not ablated layer by layer; the DyCon learned-layer plan is [`docs/ABLATION_PLAN_LEARNING_LAYERS.md`](../../docs/ABLATION_PLAN_LEARNING_LAYERS.md)
(its §3.10 mixer arm uses the same A-QMIX mixer as COPA).*

## In short

### What it does
COPA = A-QMIX + a **coach** that sees the full state and, every `centralized_every` = 4 steps, gives each agent a
Gaussian strategy z (128 numbers) appended to the GRU state before the Q-head (`copa/modules/agent.py:160-166`); a
variational term makes z recoverable from the agent's own trajectory, so z must shape behaviour (`copa/modules/coach.py:1-7`).
Two folders: `COPA2` retrains stock COPA with 5 seeds under the same conditions as the fair A-QMIX baselines, so every
row of `ablations/A-QMIX/_tables/data/fair_compare_S5.txt` is comparable (`dycon4/README.md`, "Fair baselines");
`COPA_obs02` retrains it with the agents' view radius at 0.2 L instead of 0.1 L. Why: COPA is the upper reference of
the project, because its coach is omniscient (`dycon/baselines.py:6-8`); the gap to it is an information gap
(`copa/README.md`, "What it achieves").

### What it needs (inputs)
- Observations (`copa/README.md`, "What it needs"): own features `o`, entities `e`, attributes `c`, visibility mask `m`
  (radius 0.1 L here, `dycon/config/dycon.yaml:27`; `COPA_obs02`: `rho_o_frac: 0.2`, the run's `effective_config.yaml`).
- Messages: coach → agents, z every 4 steps, computed from the full state (`copa/main.py:437-440`); no agent radio
  (`dycon/baselines.py:6-8`).
- Config: `dycon.train --method copa`, COPA's values from `inherited_from_copa` (`dycon/config/dycon.yaml:196-204`).
- Training only: mixer and VI read the full state and all actions (`copa/README.md`, "What it needs").

### Where the learning is
One RMSprop step on `td_error + elbo` (`copa/modules/q_learner.py:245`).

| Learned module | Defined | Trained by |
|---|---|---|
| agent: encoders, masked attention, MLP, GRU, Q-head | `copa/modules/agent.py:67-93` | TD (MSE), `copa/modules/q_learner.py:190-191` |
| mixer: 4 MLPs on coach features | `copa/modules/mixer.py:72-97` | same TD loss |
| coach: encoder, attention, mean / log-variance heads | `copa/modules/coach.py:34-40` | TD + `vi_lambda` × VI − `vi_lambda`/10 × entropy (`copa/modules/q_learner.py:230-236`) |
| VI posterior q(z given own trajectory) | `copa/modules/coach.py:113-125` | negative log-likelihood of the coach's z |

### What it achieves (S5, best_val, mean ± std over seeds, Welch t-test)
**Radius 0.1 L, vs v4 `tr_A_v4`.** File: `ablations/A-QMIX/_tables/data/fair_compare_S5.txt` (was `results_v4/fair_compare_S5.txt`).

| Rank | Run | Seeds | Reward | vs v4 (p) |
|---|---|---|---|---|
| 1 | `tr_COPA1` (first COPA run, `archive/pre-v4/data/`) | 3 | 168.2 ± 16.9 | +25.7 (0.098) |
| 2 | `COPA2` (`tr_COPA2`) | 5 | 162.7 ± 14.4 | +20.2 (0.041) |
| 3 | v4 (`ablations/v4/_reference`) | 5 | 142.5 ± 11.4 | |
| 4 | stock A-QMIX (`ablations/A-QMIX/AQMIX1`) | 10 | 113.8 ± 14.0 | −28.8 (0.002) |

**Radius 0.2 L, vs v4.2 at 0.2 L, outliers removed.** File: `results/2026-12-16_v42_report/data/13_obs02_S5.txt` (was
`r_evals/v42_report_20261216/13_obs02_S5.txt`).

| Rank | Run | Seeds | Reward | vs v4.2 r 0.2 (p) |
|---|---|---|---|---|
| 1 | v4 r 0.2 (`+v4A_obs02`) | 10 | 155.7 ± 2.6 | +0.8 (0.609) |
| 2 | v4.2 r 0.2 (`ablations/v4.2/obs02`) | 5 | 154.9 ± 2.9 | |
| 3 | A-QMIX r 0.2 (`ablations/A-QMIX/AQMIX_obs02`) | 3 | 149.4 ± 4.4 | −5.5 (0.144) |
| 4 | `COPA_obs02` | 3 | 146.4 ± 11.5 | −8.5 (0.329) |

- At 0.1 L COPA beats v4 (+20.2, p 0.041); at 0.2 L it is last of four, but no difference there is significant.
  With 3 invaders (S5_inv3) at 0.2 L: 171.5 ± 9.7, −11.7 vs v4 (p 0.161): `results/2026-12-03_evals/data/
  4_obs02_vs_baselines_S5_inv3/tier_list.txt` (was `r_evals/evals_20261203/4_obs02_vs_baselines_S5_inv3/tier_list.txt`).
- No file tests COPA at 0.2 L against COPA at 0.1 L. On the same seeds (1001, 1005, 1007) the means are 146.4
  (0.2 L, above) and 169.8 ± 14.9 (0.1 L, `ablations/v4/_tables/data/mem_compare_S5.txt`, was `results_v4/mem_compare_S5.txt`).
- 12 seeds (`+COPA_std`, `results/2026-12-06_seeds12/data/`): 164.9 ± 14.6 all seeds, first of every method
  (`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`, was `results_v42/v42_12_compare_S5.txt`).

## The folders (from the dry run; every run was `results_v4/<TAG>`)
| Folder | Run | What is changed vs stock COPA | How | Seeds |
|---|---|---|---|---|
| `COPA2` | `tr_COPA2` | nothing: stock COPA retrained under the fair-baseline conditions | `--method copa` (`chain_fair.log`: `=== tr_COPA2 (copa)`) | 5 (1001-1009) |
| `COPA_obs02` | `tr_COPA_obs02` | agents' view radius 0.2 L (the coach is omniscient either way) | `rho_o_frac: 0.2` | 3 (1001, 1005, 1007) |

Launch logs: `ablations/A-QMIX/_tables/data/chain_fair.log` (was `results_v4/chain_fair.log`) for `COPA2`;
`results/2026-12-03_evals/data/chain_evals.log` (was `results_v4/chain_evals.log`) for `COPA_obs02`. The `results/`
copies: `results/tr_COPA_obs02` is identical and is deleted; `results/tr_COPA2` differs in one log
(`logs/copa-seed1001.log`) and is kept, stripped, as `archive/pre-v4/data/tr_COPA2` (dry run, "Duplicates"). Not here:
the 12-seed run `+COPA_std` (`results/2026-12-06_seeds12/data/`) and `tr_COPA1` (`archive/pre-v4/data/`).
