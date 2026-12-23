# DyCon v4.2 report (2026-12-16)

All numbers are from the S5 test set: 1000 scenarios per seed, with each seed's best validation checkpoint.

- **Trimming:** where a run has 12 seeds, the 2 seeds farthest from the median are removed (`dycon4/config/excluded_seeds.yaml`). Runs with 6 seeds lose 1.
- **No test runs**, except in item 12.
- **No v5** anywhere.

| # | File | What |
|---|------|------|
| 1 | `01_box_v42_vs_baselines_S5.png/.pdf` | Box plot: v4.2 (10 of 12 seeds) vs COPA, A-QMIX and A-QMIX-full. The episodes of all kept seeds are pooled, best first |
| 2 | `02_tasks_table_v42_vs_baselines_v4.png/.md/.csv` | Task table, tier list: reward, defence success, invaders caught / breaches, collected, delivered. Welch test vs v4.2 |
| 3 | `03_training_curves_v42_vs_baselines.png/.pdf/.csv` | Validation reward during training, mean ± std over the kept seeds. Circle = mean best step and score. v4 is dashed |
| 4 | `04_top10_runs_trimmed_S5.png/.md`, `04_all_runs_ranked_S5.txt` | Top 10 runs (trimmed), with "what is different". Left out: v5, Mag1/Mag2, Umbra1, A-QMIX ablations (memory / GRU / radio variants: tr_AQF_mem, tr_AQF_comm, tr_AQ_mem, tr_AQ_gru, +AQMIX_memComm). Kept from A-QMIX: stock A-QMIX, A-QMIX-full, A-QMIX at radius 0.2. The `.txt` ranks every remaining run |
| 5 | `05_gif_copa_best_seed1005.gif` | Best COPA policy (S5 194.5 on this scene), no radio links drawn |
| 6 | `06_gif_aqmix_best_seed1019.gif` | Best A-QMIX policy (122.8), no radio links |
| 7 | `07_gif_v42_best_seed1009.gif` | Best v4.2 policy (168.5) |
| 8 | `08_gif_v4_best_seed1005.gif` | Best v4 policy (141.3) |
| 9 | `09_gif_v4_best_targets_{5agents,3agents,1agent}.gif` | v4 best policy with each agent's current target drawn as a dashed line, coloured by job |
| 10 | `10_workflow_v42_learned_vs_hardcoded.png/.svg` | How v4.2 works. The side table marks each part as learned or hand-coded, and shows where the consensus acts |
| 11 | `11_strategy_matrix_v42_best.png/.csv/.gif` | Strategy matrix of the best v4.2 policy (seed 1009, step 7 301 040, scene val35 #0) |
| 12 | `12_box_v4_top7_ablations_S5.png/.pdf`, `.txt` | The 7 best v4 ablations, test runs included, with plain v4 as a grey reference |
| 13 | `13_box_obs02_v42_v4_copa_aqmix_S5.png/.pdf`, `13_obs02_S5.txt` | Radius 0.2 L: v4.2 (5 of 6 seeds), v4 (10 of 12), COPA and A-QMIX (3 seeds each: 1001/1005/1007). Welch vs v4.2 |
| 14 | `14_gif_aqmix_full_best_seed1007.gif` | Best A-QMIX-full policy (`tr_AQF2` seed 1007, S5 179.1; this scene 180.8), no radio or target lines |
| 15 | `15_box_plus_runs_S5_S4_S3.png/.pdf` | Team size: v4.2, v4, COPA, A-QMIX on S5 / S4 / S3 (10 of 12 seeds each) |
| 16 | `16_box_plus_runs_S5_inv2_inv3.png/.pdf` | Several invaders: the same 4 runs on S5 / S5_inv2 / S5_inv3 |
| 17 | `17_task_success_plus_runs_all_sets.md/.csv/.png` | Task table of items 15–16: for each set, best reward first, Welch test against v4.2 |

## Headline (v4.2, 12 seeds)

| Comparison | v4.2 | v4 | Difference | p |
|---|---|---|---|---|
| Trimmed, 10 of 12 seeds | 147.9 ± 7.5 | 138.3 ± 12.0 | +9.6 | 0.049 (Welch) |
| All 12 seeds | 144.6 | 134.1 | +10.6 | 0.023 (paired) |

- v4.2 beats v4 on every task: defence 79.6 % vs 75.2 %, collected 22.5 vs 21.0, delivered 20.5 vs 19.1.
- v4.2 does **not** beat COPA: 169.4, p < 0.001.
- It ties A-QMIX-full: 148.5, p = 0.97, but A-QMIX-full has only 5 seeds and sees everything.
- Seeds removed by trimming: 1013 (129.8) and 1021 (127.2).
- Radius 0.2 L, 6 seeds: v4.2 155.8 vs v4 155.3 (p = 0.85). With a larger view the two are equal.

## Caveats

### Runs and seeds
- **A-QMIX-full** (`tr_AQF2`) has 5 S5-evaluated seeds (1001–1009), not 10. It is an observability oracle: every agent sees every entity.
  - `tr_AQF1`, `tr_AQMIX2` and `tr_COPA1` are left out of the ranking. Their seeds are copies already inside `tr_AQF2`, `+AQMIX_std` and `+COPA_std`.
- **A-QMIX GIF:** seed 1019 has the best checkpoint (S5 143.2), but the trimming removes it as a high outlier. It still holds the best policy, so it is used for the GIF.
- **Best seeds:** a "best" policy is the seed with the highest S5 mean. The GIF return is one episode (S5 scene #0), so it differs from the S5 mean.

### Figures
- **Strategy matrix:** for v4.2, the `D_t` panel title says "JS between connected copies". Here it actually means the share of linked pairs that disagree on at least one job they hold. Each agent holds only its own claim plus the ones it has heard, so `D_t` stays near 1. Read the claim table and the GIF instead.
- **3-agent and 1-agent target GIFs:** these are the 5-agent S5 #0 scene cut down to its first 3 agents (or 1). The extra agents are removed from the start positions and from the character table. Scheduled join and leave events are dropped. The policy is the same 5-agent v4 checkpoint and was never trained with fewer agents:
  - 3 agents reach 97.5;
  - 1 agent reaches 2.6, because one agent cannot both defend and harvest.

## How to rebuild
Run these in the container from `/root/marl-copa`, with `PYTHONPATH=.`:

```
python3 -B r_evals/v42_report_20261216/make/report.py box tasks curves top10 abl obs02 sets inv succ
python3 -B r_evals/v42_report_20261216/make/gifs.py policy  NAME  <run>/dycon/seedXXXX/best_val
python3 -B r_evals/v42_report_20261216/make/gifs.py targets NAME  <run>/dycon/seedXXXX/best_val N
python3 -B r_evals/v42_report_20261216/make/strategy.py results_v42/+v42A/dycon/seed1009
```

Run this on the host (it needs Chrome):

```
python3 docs/figures/make_workflows.py --only dycon42
```

Then copy the result to item 10.

## Items 15–17: evaluations added on 2026-12-16
- **New S3, S4, S5_inv2 and S5_inv3 evaluations** for `+COPA_std`, `+AQMIX_std` and `+v42A` (12 seeds each), plus the 7 `+v4A_std` seeds that were missing. That is 172 runs, made by `make/evals.sh` (log: `make/evals.log`); each is saved in its run's own `evals/` folder.
- **Outlier seeds** are the ones chosen on S5 (`dycon4/config/excluded_seeds.yaml`), removed from every set, so each run keeps the same 10 seeds everywhere.
- **The trained teams always have 5 agents.** S3 and S4 test them with fewer agents.
