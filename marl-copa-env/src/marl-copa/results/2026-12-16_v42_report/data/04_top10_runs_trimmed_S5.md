# Top 10 runs on S5, outliers removed, best first (no v5, Mag, Umbra or A-QMIX ablations)

| Rank | Run | Method | Seeds kept | S5 reward | Defence | Collected | What is different |
|---|---|---|---|---|---|---|---|
| 1 | +COPA_std | COPA | 10 of 12 | 169.4 ± 10.7 | 86.2 % | 20.2 | Centralised coach sees the whole state and sends each agent a strategy vector every few steps; agents never talk to each other; radius 0.1 L |
| 2 | +v4A_obs02 | DyCon v4, radius 0.2 L | 10 of 12 | 155.7 ± 2.6 | 92.3 % | 22.4 | v4 (averaged plan copies, 5 named jobs, hand-coded target matching) with a 2x larger own view |
| 3 | tr_A_v42_obs02 | DyCon v4.2, radius 0.2 L | 5 of 6 | 154.9 ± 2.9 | 91.8 % | 22.5 | v4.2 (claims fused by max certainty, 3 rounds, teammates' intentions in the critic) with a 2x larger own view |
| 4 | tr_AQMIX_obs02 | A-QMIX, radius 0.2 L | 3 of 3 | 149.4 ± 4.4 | 87.2 % | 18.7 | Stock A-QMIX (no memory, no communication) with a 2x larger own view |
| 5 | tr_AQF2 | A-QMIX-full (stock) | 5 of 5 | 148.5 ± 31.8 | 73.4 % | 19.0 | ORACLE VIEW, stock COPA learner, 1 step of memory, no communication |
| 6 | +v42A | DyCon v4.2 | 10 of 12 | 147.9 ± 7.5 | 79.6 % | 22.5 | v4's jobs, map and matching; plan = one claim per agent fused by max certainty over 3 rounds; critic sees the teammates' claims; radius 0.1 L |
| 7 | tr_COPA_obs02 | COPA, radius 0.2 L | 3 of 3 | 146.4 ± 11.5 | 89.4 % | 18.2 | COPA with a 2x larger own view |
| 8 | tr_A_v4_obs05 | DyCon v4, radius 0.5 L | 3 of 3 | 144.2 ± 6.9 | 88.5 % | 21.1 | v4 with a 5x larger own view |
| 9 | +v4A_std | DyCon v4 | 10 of 12 | 138.3 ± 12.0 | 75.2 % | 21.0 | Averaged N x 5 plan copies over K = 3 rounds, 5 named jobs, hand-coded target matching; radius 0.1 L |
| 10 | tr_A_v4_c4 | DyCon v4, consensus every 4 steps | 5 of 6 | 137.0 ± 12.0 | 75.9 % | 20.9 | v4, rounds only every 4th step (cached plan in between) |

Radius = own observation radius (standard 0.1 L). "Oracle view" runs see every entity, so they are upper bounds, not fair competitors.
