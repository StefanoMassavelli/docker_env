# Mag1's plan diversification (2026-12-14)

**Method:** `mag1_plan.py`, greedy replays of the first 10 S5 scenarios, `best_val`, `tr_A_mag1` seeds 1001–1011.
- Mag1's "job" is the argmax entity of its own claim row.
- The kind split of same-target pairs is in `../v5fl_plan_vs_behaviour_20261214/pairs_mag1.json`.

| Measure | Mean [min–max] over 6 seeds |
|---|---|
| Same-entity pairs (all agents) | 0.56 [0.51–0.59] |
| All agents on one entity | 0.27 [0.20–0.31] |
| Distinct entities among the agents | 2.08 [1.97–2.21] |
| Same-target pairs of free agents (gate measure) | 0.53 [0.44–0.57] |
| … of which at home / resource / invader | 0.44 / 0.08 / 0.00 |
| Own row's max probability (softmax at the learned τ_f) | 0.38 [0.30–0.43] |
| Free agents' own-row argmax = home / resource / invader | 0.63 / 0.35 / 0.02 |
| Reached within 12 steps: home / resource / invader | 0.04 / 0.49 / 0.72 |

- Learned repulsion η = 0.02–0.10 (`best_val` of the 6 seeds).
- Home is the argmax of the own row most of the time but is almost never reached. Like FL's, it is a default, not an
  intention.
- On real targets, Mag1 has the fewest collisions of all runs (0.08 against v4's 0.17), and it reaches the resource it
  names more often (49 % against about 30 % for v4 and FL).
