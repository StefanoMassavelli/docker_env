# Plan diagnostic of the losses-off runs (`dycon/diagnose_plan.py`, 2026-11-21)

Runs `tr_A1` (mode A) and `tr_Bego1` (mode B + ego), 3 seeds each, default config of the morning of 2026-11-21 (L_div / L_cap off), 7.5M steps: the step-5.0M checkpoint and the final one (no 10M runs exist). Command: `bash scripts/diagnose_plan.sh --runs tr_A1 tr_Bego1 --steps 5000000 last --episodes 64`.

First 64 `val` scenarios per checkpoint, greedy. H = row entropy / ln m (held rows of active copies). Near-uniform = H >= 0.9. inv = invader-active steps (global state, diagnostic only).

## Plan rows, execution temperature T_r_end

| run | ckpt step | T_r | H mean | rows H>=0.9 | steps H>=0.9 | H mean (inv) | rows H>=0.9 (inv) | steps H>=0.9 (inv) | same dominant (inv) | sharp overlap (inv) | M1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tr_A1/dycon/seed1001 | 5,000,760 | 0.30 | 0.010 | 0.0 % | 0.0 % | 0.011 | 0.0 % | 0.0 % | 42.9 % | 58.8 % | 65.3 |
| tr_A1/dycon/seed1001 | 7,499,400 | 0.30 | 0.002 | 0.0 % | 0.0 % | 0.002 | 0.0 % | 0.0 % | 83.5 % | 88.3 % | 68.3 |
| tr_A1/dycon/seed1003 | 5,000,760 | 0.30 | 0.088 | 0.2 % | 0.0 % | 0.094 | 0.2 % | 0.0 % | 18.6 % | 37.1 % | 65.7 |
| tr_A1/dycon/seed1003 | 7,499,400 | 0.30 | 0.086 | 0.1 % | 0.0 % | 0.092 | 0.1 % | 0.0 % | 24.2 % | 43.4 % | 92.1 |
| tr_A1/dycon/seed1005 | 5,000,760 | 0.30 | 0.069 | 0.2 % | 0.0 % | 0.072 | 0.2 % | 0.0 % | 18.9 % | 36.2 % | 71.1 |
| tr_A1/dycon/seed1005 | 7,499,400 | 0.30 | 0.044 | 0.1 % | 0.0 % | 0.044 | 0.1 % | 0.0 % | 16.5 % | 35.4 % | 70.1 |
| tr_Bego1/dycon/seed1001 | 5,000,760 | 0.30 | 0.187 | 0.8 % | 0.0 % | 0.191 | 0.9 % | 0.0 % | 13.9 % | 31.8 % | 67.1 |
| tr_Bego1/dycon/seed1001 | 7,499,400 | 0.30 | 0.154 | 0.6 % | 0.0 % | 0.155 | 0.6 % | 0.0 % | 9.4 % | 26.4 % | 73.1 |
| tr_Bego1/dycon/seed1003 | 5,000,760 | 0.30 | 0.167 | 0.9 % | 0.0 % | 0.168 | 0.9 % | 0.0 % | 7.6 % | 27.2 % | 73.5 |
| tr_Bego1/dycon/seed1003 | 7,499,400 | 0.30 | 0.102 | 0.3 % | 0.0 % | 0.103 | 0.3 % | 0.0 % | 10.4 % | 29.8 % | 69.0 |
| tr_Bego1/dycon/seed1005 | 5,000,760 | 0.30 | 0.269 | 1.6 % | 0.0 % | 0.270 | 1.7 % | 0.0 % | 6.5 % | 23.2 % | 71.5 |
| tr_Bego1/dycon/seed1005 | 7,499,400 | 0.30 | 0.197 | 1.0 % | 0.0 % | 0.201 | 1.0 % | 0.0 % | 6.2 % | 22.9 % | 66.5 |

## Plan rows, training temperature at that step

| run | ckpt step | T_r | H mean | rows H>=0.9 | steps H>=0.9 | H mean (inv) | rows H>=0.9 (inv) | steps H>=0.9 (inv) | same dominant (inv) | sharp overlap (inv) | M1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tr_A1/dycon/seed1001 | 5,000,760 | 0.53 | 0.019 | 0.0 % | 0.0 % | 0.020 | 0.0 % | 0.0 % | 41.5 % | 57.7 % | 62.2 |
| tr_A1/dycon/seed1001 | 7,499,400 | 0.30 | 0.002 | 0.0 % | 0.0 % | 0.002 | 0.0 % | 0.0 % | 83.5 % | 88.3 % | 68.3 |
| tr_A1/dycon/seed1003 | 5,000,760 | 0.53 | 0.144 | 0.5 % | 0.0 % | 0.152 | 0.6 % | 0.0 % | 19.4 % | 38.2 % | 65.5 |
| tr_A1/dycon/seed1003 | 7,499,400 | 0.30 | 0.086 | 0.1 % | 0.0 % | 0.092 | 0.1 % | 0.0 % | 24.2 % | 43.4 % | 92.1 |
| tr_A1/dycon/seed1005 | 5,000,760 | 0.53 | 0.118 | 0.5 % | 0.0 % | 0.120 | 0.6 % | 0.0 % | 18.6 % | 35.9 % | 68.9 |
| tr_A1/dycon/seed1005 | 7,499,400 | 0.30 | 0.044 | 0.1 % | 0.0 % | 0.044 | 0.1 % | 0.0 % | 16.5 % | 35.4 % | 70.1 |
| tr_Bego1/dycon/seed1001 | 5,000,760 | 0.53 | 0.320 | 2.5 % | 0.0 % | 0.324 | 2.7 % | 0.0 % | 13.5 % | 31.0 % | 67.1 |
| tr_Bego1/dycon/seed1001 | 7,499,400 | 0.30 | 0.154 | 0.6 % | 0.0 % | 0.155 | 0.6 % | 0.0 % | 9.4 % | 26.4 % | 73.1 |
| tr_Bego1/dycon/seed1003 | 5,000,760 | 0.53 | 0.290 | 2.9 % | 0.1 % | 0.292 | 3.0 % | 0.1 % | 9.0 % | 29.1 % | 75.3 |
| tr_Bego1/dycon/seed1003 | 7,499,400 | 0.30 | 0.102 | 0.3 % | 0.0 % | 0.103 | 0.3 % | 0.0 % | 10.4 % | 29.8 % | 69.0 |
| tr_Bego1/dycon/seed1005 | 5,000,760 | 0.53 | 0.420 | 4.3 % | 0.1 % | 0.421 | 4.5 % | 0.1 % | 6.9 % | 23.0 % | 69.5 |
| tr_Bego1/dycon/seed1005 | 7,499,400 | 0.30 | 0.198 | 1.0 % | 0.0 % | 0.201 | 1.1 % | 0.0 % | 6.1 % | 23.0 % | 66.3 |

## Failed defences (execution temperature; counts summed over the episodes)

| run | ckpt step | failed: nobody sensed | sensed, no defender assigned (latent) | sensed, assigned | sensed, nobody chased (behaviour) | sensed, chased |
|---|---|---|---|---|---|---|
| tr_A1/dycon/seed1001 | 5,000,760 | 125 | 5 | 63 | 5 | 63 |
| tr_A1/dycon/seed1001 | 7,499,400 | 129 | 66 | 3 | 5 | 64 |
| tr_A1/dycon/seed1003 | 5,000,760 | 103 | 1 | 68 | 2 | 67 |
| tr_A1/dycon/seed1003 | 7,499,400 | 110 | 1 | 83 | 2 | 82 |
| tr_A1/dycon/seed1005 | 5,000,760 | 103 | 2 | 71 | 0 | 73 |
| tr_A1/dycon/seed1005 | 7,499,400 | 119 | 0 | 64 | 3 | 61 |
| tr_Bego1/dycon/seed1001 | 5,000,760 | 40 | 11 | 179 | 9 | 181 |
| tr_Bego1/dycon/seed1001 | 7,499,400 | 41 | 5 | 171 | 7 | 169 |
| tr_Bego1/dycon/seed1003 | 5,000,760 | 39 | 6 | 185 | 10 | 181 |
| tr_Bego1/dycon/seed1003 | 7,499,400 | 31 | 1 | 200 | 7 | 194 |
| tr_Bego1/dycon/seed1005 | 5,000,760 | 29 | 1 | 204 | 10 | 195 |
| tr_Bego1/dycon/seed1005 | 7,499,400 | 42 | 1 | 197 | 11 | 187 |

## L_MI (training temperature; replay windows of these episodes, no gradient step)

| run | ckpt step | use_mi | lambda_m | L_MI | NLL | H(z) | L_TD | lambda_m L_MI / L_TD | logged L_MI (median +-100k) | logged NLL | logged H(z) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tr_A1/dycon/seed1001 | 5,000,760 | True | 0.001 | 0.469 | 0.472 | 0.025 | 3.618 | 0.013 % | 0.355 | 0.358 | 0.024 |
| tr_A1/dycon/seed1001 | 7,499,400 | True | 0.001 | 0.255 | 0.255 | 0.003 | 3.966 | 0.006 % | 0.183 | 0.183 | 0.002 |
| tr_A1/dycon/seed1003 | 5,000,760 | True | 0.001 | 0.837 | 0.852 | 0.145 | 4.052 | 0.021 % | 0.773 | 0.789 | 0.156 |
| tr_A1/dycon/seed1003 | 7,499,400 | True | 0.001 | 0.826 | 0.835 | 0.091 | 5.193 | 0.016 % | 0.654 | 0.663 | 0.083 |
| tr_A1/dycon/seed1005 | 5,000,760 | True | 0.001 | 0.686 | 0.700 | 0.132 | 4.005 | 0.017 % | 0.588 | 0.600 | 0.127 |
| tr_A1/dycon/seed1005 | 7,499,400 | True | 0.001 | 0.854 | 0.857 | 0.038 | 3.584 | 0.024 % | 0.610 | 0.613 | 0.039 |
| tr_Bego1/dycon/seed1001 | 5,000,760 | True | 0.001 | 0.641 | 0.670 | 0.291 | 4.244 | 0.015 % | 0.621 | 0.653 | 0.319 |
| tr_Bego1/dycon/seed1001 | 7,499,400 | True | 0.001 | 0.570 | 0.585 | 0.144 | 4.209 | 0.014 % | 0.558 | 0.574 | 0.160 |
| tr_Bego1/dycon/seed1003 | 5,000,760 | True | 0.001 | 0.619 | 0.646 | 0.268 | 4.048 | 0.015 % | 0.727 | 0.761 | 0.342 |
| tr_Bego1/dycon/seed1003 | 7,499,400 | True | 0.001 | 0.678 | 0.688 | 0.102 | 4.257 | 0.016 % | 0.613 | 0.624 | 0.108 |
| tr_Bego1/dycon/seed1005 | 5,000,760 | True | 0.001 | 0.654 | 0.693 | 0.386 | 4.720 | 0.014 % | 0.705 | 0.748 | 0.428 |
| tr_Bego1/dycon/seed1005 | 7,499,400 | True | 0.001 | 0.625 | 0.644 | 0.191 | 5.243 | 0.012 % | 0.585 | 0.604 | 0.192 |
