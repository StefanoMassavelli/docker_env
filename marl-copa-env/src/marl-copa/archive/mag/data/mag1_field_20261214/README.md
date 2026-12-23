# Mag1: where the "home" plan comes from, and who chooses the action (2026-12-14)

Greedy replays of S5 scenarios, `best_val`, `results_mag1/tr_A_mag1` seeds 1001–1011; free agents only (carrying nothing).
Run inside the container: `PYTHONPATH=/root/marl-copa python3 -B r_evals/mag1_field_20261214/{field_check,action_check}.py`.

## Well depths (`field_check.py`, 6 episodes × 6 seeds, 16,239 agent-steps)
Amplitude `a_ie = (prior_ie + 15 tanh(f_A)) u_ie`; the hand-written prior gives home 0 to a free agent.

| Steps where the own job is | home amplitude | resource amplitude (prior) | home's own well at home | other wells at home | max claim mass |
|---|---|---|---|---|---|
| all (61.5 % home) | 6.2 | 0.25 (6.4) | 6.05 | 0.04 | 0.16 |
| home | 6.9 | −4.1 (5.8) | 6.77 | −1.45 | 0.17 |
| a resource | 5.0 | 5.6 (7.2) | 4.90 | 2.44 | 0.14 |

* The learned correction digs a well on home (≈ 6–7) for free agents; when home wins, it has turned the known resources into hills (−4.1 against a prior of 5.8). 28 % of home-job steps know no resource at all.
* The other wells' basins add almost nothing at home (0.04): this is not a geometric effect of home being central.
* Claims: at most 0.16 against the deepest well 8.6 (≈ 2 %); they fall mostly on home (0.16) and hardly on resources (0.03).

## Who chooses the action (`action_check.py`, 4 episodes × 6 seeds, 10,906 agent-steps)
`Q = −β ΔΦ + residual(h, ΔΦ, c, hold, t_breach)`.

| Own job | action = field-only choice | spread of field term | spread of residual | far from home: field alone heads home | far from home: actual action heads home |
|---|---|---|---|---|---|
| home | 15 % | 0.07 | 0.53 | 68 % | 7 % |
| resource | 58 % | 0.17 | 0.59 | 22 % | 7 % |

The residual (GRU-driven) term is 3–8× larger than the field term and overrides it, above all when the field points home: home is the field's
learned "nothing worth taking" well, and the residual moves the agent instead. The field steers only when a resource is the target.
