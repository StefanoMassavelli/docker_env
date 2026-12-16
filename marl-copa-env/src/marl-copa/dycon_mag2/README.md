# Magnet2 (`dycon_mag2/`)

> **Status (user, 2026-12-15): STANDBY / work in progress.** No further changes until the user resumes it. The 2026-12-14 run failed (field collapse, see `r_evals/mag2_field_20261214/diag/README.md`); the queued intent-loss-off probe (λ_int = 0) is measurement only and stays.

Requested by the user on 2026-12-14, after the Mag1 field analysis (`r_evals/mag1_field_20261214`) found two problems:
- Mag1's field did not represent the rewards (home ≈ 6 for a free agent);
- its residual overrode the field.

The user asked for:
- a **learned field based on the possible reward**: going home pays only when carrying;
- **no residual**;
- a field built from the agent's own observation, communication, map memory and consensus;
- the **usual A-QMIX head**, reading the action memory and the field gradients, so the field decides the action.

## The field of agent i
Options: the 8 map slots (home, 6 resources, invader) and 8 search sectors of the resource ring.

| Part | Fixed (environment rules / physics) | Learned |
|---|---|---|
| Value of an option | rule reward R: resource 10·skill when free, home 1 when carrying (**0 when free**), invader 8, sector 10·mean skill when free | gate: A = R · 2σ(f_A(features)) ∈ [0, 2R] |
| After a delivery | — | W = softplus(f_W) ≥ 0 |
| Distance | travel time T = 0.999·max(0, d − reach)/(0.1·speed) + 1.37 steps; invader intercept on its path home | — |
| Teammates (consensus) | home exempt | depletion D = min(1, Σ_j ρ_ij·P_i[j, e]), with ρ = σ(f_ρ(T_j − T_i, age, c_i, c_j)) |
| Unknown resources | sector centres | coverage memory (own disc + teammates' copies) feeds f_A |

**Option values:**
- resource: γ^T(x,e)·(A + γ^T(e,home)·W)·(1 − D);
- home (when carrying): γ^T·(A + W);
- invader: γ^t_catch·A·(1 − D);
- sector: γ^T·(A + γ^T(s,home)·W).

**Field:** V_i(x) = τ·log(1 + Σ exp(v/τ)), with τ learned.

**Own claim row** (sent by radio): v(p_i)/τ over the 8 slots. Consensus: Mag1's claim rows, importance copies, and now coverage copies, over K = 3 rounds. ψ = 62 numbers.

## Q-head
Q_i(a) = MLP_q([h_i ; φ_i(a)]): the same MLP for every action.
- **φ_i(a):** V(x_a^k) − V(x_0^k) for k = 1, 3, 6 steps of exact physics; the field slope along a; V(p)/10.
- **h_i:** the GRU memory.

The action's identity enters only through the field, so the field decides which action is taken. Mixed by the unchanged A-QMIX mixer.

## Losses
- **L_TD:** QMIX, unchanged.
- **0.1·L_field:** per-agent TD of V at the own position with the agent's own reward (pick-up 10·c, delivery 1, catch 4, from the env's `at` codes). This makes the field a value in reward units, comparable with `reality.py`.
- **0.1·L_int:** Mag1's intent grounding.

## Files
- `field2.py`: the fixed parts.
- `agent.py`: `Mag2Agent`, `mag2_losses`.
- `install.py`: config sections, `results_mag2/`, factory, recorder (intent labels, `r_ind`, float16 windows), losses.
- `reality.py`: the reference field from the true state, validated on the simulator (`r_evals/field_reality_20261214`).
- `config/defaults.yaml`, `config/mag2.yaml`.
- `tests/test_mag2.py`: 12 tests, including the CPU training smoke run.

## Commands (inside the container, `/root/marl-copa`)
```
python3 -B -m unittest discover -s dycon_mag2/tests -t .
python3 -B -m dycon_mag2.run_seeds --tag tr_A_mag2 --seeds 1001 1003 1005 --max_parallel 3
python3 -B r_evals/mag2_field_20261214/compare.py --tag tr_A_mag2 --seeds 1001 1003 1005   # learned vs reality
```
The 2026-12-14 sequence is `scripts/chain_20261214.sh`.

## Known limits (v1)
- Sectors are not claimed, so two searching agents can pick the same sector. Shared coverage reduces this.
- Reality's continuation W assumes an endless episode (145 steps in practice).
