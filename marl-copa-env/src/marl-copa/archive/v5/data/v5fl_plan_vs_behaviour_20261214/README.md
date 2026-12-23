# Why does v5 FL do as well as v4 when its plan says "home"? (2026-12-14)

**Question (user, 2026-12-13):** is the flat "home" plan of v5 FL a visualisation problem or a learning problem?
**Method:** greedy replays of the first 10 S5 scenarios, `best_val`, seeds 1001–1011.
- `plan_follow.py`: v4 (`+v4A_std`) and FL (`+v5A_fl`): does the agent reach its decoded target point within 12 steps?
- `pairs.py`: same-target pairs of free agents (the gate's measure), split by the kind of the shared target.

**Raw numbers:** `plan_follow.json`, `plan_follow_raw.json`, `pairs_*.json`.

## Free agents (not carrying)

| | v4 | v5 FL |
|---|---|---|
| Decoded target = home | 0.00 | 0.61 |
| … reached within 12 steps | — | 0.05 |
| Decoded target = resource | 0.51 | 0.34 |
| … reached within 12 steps | 0.31 | 0.28 |
| Decoded target = invader | 0.03 | 0.04 |
| Decoded target = other (v4: scout ring point) | 0.46 | 0.02 |
| … reached within 12 steps | 0.06 | 0.04 |
| Within 0.3 of home | 0.40 | 0.38 |
| Next to a landmark 12 steps later (home / resource / invader / none) | 0.02 / 0.01 / 0.01 / 0.96 | 0.02 / 0.01 / 0.01 / 0.97 |

## Same-target pairs of free agents, by kind of the shared target (mean over seeds)

| | all (gate measure) | home | resource | invader | other |
|---|---|---|---|---|---|
| v4 (6 seeds) | 0.20 | 0.00 | 0.17 | 0.01 | 0.02 |
| v5 FL (6 seeds) | 0.63 | 0.45 | 0.15 | 0.03 | 0.01 |
| Mag1 (6 seeds) | 0.53 | 0.44 | 0.08 | 0.00 | 0.00 |
| v4.2 latent (3 seeds) | 0.47 | 0.26 | 0.19 | 0.02 | 0.01 |

## Reading
- FL's "home" target is not a destination. Free agents with that target reach home within 12 steps in only 5 % of cases,
  and FL and v4 spend the same time near home and move between the same kinds of places.
- It is FL's "no particular target" default, the role v4's scout job plays. v4 sends 46 % of its free-agent steps to
  scout ring points, which it also rarely reaches (6 %).
- When FL's plan names a resource, it is followed about as often as v4's (28 % against 31 %).
- **Not a drawing bug, but a misleading label.** The figure shows the decoder's output correctly, but reading it as
  "where the agent goes" is wrong for home. The decoder learned to point at home, the one entry that is always known,
  whenever it has nothing better.
- **Problem 3 is mostly this default.** Home pairs are 0.45 of FL's 0.63. On real targets (resources), FL collides as
  often as v4 or less (0.15 against 0.17). v4's default (the scout ring) gives each scout a different point, so it never
  counts as a collision. The measure favours v4 by construction.
