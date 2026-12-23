# Mag2 stage 1: a field that represents the environment (2026-12-14)

Code: `dycon_mag2/reality.py` (no learning; every constant is an environment rule). Scripts here:
`validate.py [N_EP]` and `figure.py`, run inside the container with `PYTHONPATH=/root/marl-copa`.

## The field
Agent i, position x, γ = 0.99, T(x, e) = steps to touch e (travel model below).
* resource e (colour k), agent free: V = γ^T(x,e) · (10·c_ik + γ^T(e,home) · (1 + W_i))
* home, agent carrying: V = γ^T(x,home) · (1 + W_i); home for a free agent and resources for a carrying agent: 0
* invader: V = 4·γ^t_c + 4·γ^t_b if i can touch it at step t_c before its breach step t_b, else 0
* W_i = value of standing free at home: fixed point W = max_e γ^T(home,e) (10 c_ik + γ^T(e,home) (1 + W))
* depletion: a resource / the invader is worth 0 to i when a teammate committed to it arrives first
* V_i(x) = max over options (soft: τ·logsumexp(V/τ))

Travel model, fitted on the exact MPE physics: T = 0.999 · max(0, d − reach) / (0.1 · speed) + 1.37 steps.

## Validation (20 S5 scenarios, real simulator, agents driven by the field from the true state)
| | depletion | no depletion |
|---|---|---|
| team return | 189.2 ± 37.5 | 174.3 ± 34.9 |
| pick-ups / deliveries / catches / breaches per episode | 26.1 / 23.9 / 2.45 / 2.9 | 23.5 / 21.2 / 2.45 / 3.05 |
| resource arrival: mean error (steps), within ±2 | 1.3, 95 % | 2.2, 85 % |
| resource value: predicted vs realised, mean error, correlation | 0.08, 0.996 | 0.13, 0.983 |
| home arrival: error, within ±2 | 1.1, 97 % | 1.1, 96 % |
| invader arrival: error, within ±2 | 0.4, 100 % | 0.7, 100 % |
| resource commitments that end in the pick-up | 52 % | 57 % |

Travel model on fresh physics runs: mean error 0.67 steps, all within ±2 (mean trip 21.8 steps).
The controller uses the true state (all entities, no radio): an upper reference, not comparable with v4's 134.1.
About half of the resource commitments are abandoned for a better option before the pick-up (re-planning each step).

`field_compare.png`: Mag1's learned field and the reality field for the same free agent (S5 scenario 1, step 20,
Mag1 job = home). Mag1: home 8.0, red 7.7, blue −3.9, green −1.7; reality: home 0, resources 13.4–18.8.
(Mag1's map knew 3 of the 6 resources at that step; the reality panel uses the true state.)

## Field from each agent's own map (`map_check.py`, 20 S5 scenarios)
Same field, computed from agent i's map (Mag1 seed 1001's map pipeline: own sensing + radio merges; its actions
discarded); agents follow the map field, with a scripted ring sweep (radius 0.7) when no option has value.

| | from the map | from the true state |
|---|---|---|
| team return | 77.5 ± 28.6 | 189.2 ± 37.5 |
| pick-ups / deliveries / catches / breaches per episode | 11.9 / 11.1 / 3.65 / 2.25 | 26.1 / 23.9 / 2.45 / 2.9 |

Free agents (11,884 agent-steps):
* resources known: 0.45 of 6 on average (under Mag1's own movement: 1.7, `r_evals/mag1_field_20261214`)
* no option with any value (nothing known): 64 % of steps
* known positions are mostly right: mean error 0.08, 9 % stale (> 0.1 off)
* invader known when present: 14 %
* best option the same as with the true state: 15 %
* value of the best option: believed 9.0, obtained 9.8, true best 30.4

The gap is missing knowledge, not wrong knowledge: what an agent knows is accurate, but it knows very little.
The scripted sweep is a weak explorer (77.5 < v4's 134.1); the field needs an exploration term (where unseen
resources probably are) before it can drive the agents.
