# S5 task comparison, outliers removed (mean ± std over seeds; 1000 scenarios per seed)

| Rank | Method | Seeds | Reward | Defence success | Invaders caught | Invaders reached home | Resources collected | Deliveries | Reward vs v4.2 (Welch p) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | COPA | 10 | 169.4 ± 10.7 | 86.2 ± 4.1 % | 5.6 ± 0.4 | 0.8 ± 0.2 | 20.2 ± 1.3 | 18.2 ± 1.2 | +21.5 (p = 0.000) |
| 2 | A-QMIX-full | 5 | 148.5 ± 31.8 | 73.4 ± 10.1 % | 4.5 ± 0.7 | 1.5 ± 0.5 | 19.0 ± 3.4 | 17.0 ± 3.1 | +0.6 (p = 0.968) |
| 3 | DyCon v4.2 | 10 | 147.9 ± 7.5 | 79.6 ± 5.5 % | 5.1 ± 0.5 | 1.2 ± 0.3 | 22.5 ± 1.1 | 20.5 ± 1.0 | reference |
| 4 | DyCon v4 | 10 | 138.3 ± 12.0 | 75.2 ± 9.0 % | 4.7 ± 0.8 | 1.5 ± 0.5 | 21.0 ± 2.0 | 19.1 ± 1.9 | -9.6 (p = 0.049) |
| 5 | A-QMIX | 10 | 108.3 ± 7.0 | 63.5 ± 2.9 % | 3.9 ± 0.2 | 2.1 ± 0.2 | 15.7 ± 1.0 | 14.1 ± 1.0 | -39.6 (p = 0.000) |

Defence success = share of invaders stopped before reaching home. A-QMIX-full: 5 seeds, sees every entity (oracle). Welch t-test on the seed means.
