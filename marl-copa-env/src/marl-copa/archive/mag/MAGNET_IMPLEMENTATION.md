# MAGNET: implementation proposal on the current DyCon code

*Archived 2026-12-18 (moved here from `docs/MAGNET_IMPLEMENTATION.md`): the DyCon_Mag1, Mag2 and Mag3 packages were removed on 2026-12-17 (still in git history); their result records go to `archive/mag/data/` and `archive/mag/media/` (`scripts/oneoff/reorganize_20261217_dryrun.txt`). Kept as the design record.*

**Status:** implemented on 2026-12-11 as DyCon_Mag1 (`dycon_mag1/`), **main arm only** (the scripted gate and the ablation arms are deferred); deviations are listed in the package README and in `docs/TECHNICAL_REPORT.md` §19–20. Original proposal (2026-12-09) below.
`MAGNET_PROMPTS.md` (27 Nov 2026, Parts A–C), checked against the code as it is today (DyCon v4 4.5.0, v5 package).
Where this document and the brief disagree, Section 3 says why.

**Readers:**
- the user, to decide whether and how far to build MAGNET;
- whoever implements it later. Every component lists its inputs, outputs, shapes and tests.

---

## 1. The method in one paragraph

Each agent keeps an explicit knowledge state (where the entities are and how old the information is), a private
**importance** value per entity, and a copy of everybody's **claims** (who is heading to which entity). Over the lossy
radio, the agents merge their knowledge exactly and average importances and claim rows with learned attention, for
K rounds. From the result each agent builds its own **potential field** `Φ_i(x)` over the arena, shaped by its
characteristics `c_i` and by what it carries. The Q-value of each of the 5 actions is mainly the field's descent along
that action, plus a small learned residual:

`Q_i(a) = −β·[Φ_i(p̃_i + δ_a) − Φ_i(p̃_i)] + γ·ρ(...)_a`

The utilities go into the unchanged A-QMIX mixer. What is learned is how the field is built. What is fixed is that
low potential attracts.

## 2. What already exists, and what is new

Since the brief was written, DyCon v4 and v5 have implemented about half of MAGNET. The table maps each piece of the
brief to the code.

| Brief | Today | Status for MAGNET |
|---|---|---|
| A.2 knowledge state (positions, status, age; exact freshest-wins merge; multi-hop relay; invader prediction) | `dycon4/tasks.py`: map `M[B,N,8,5] = (info, present, x, y, age)`; `observe`, `merge`, `advance_invader`, TTL expiry; ψ (46 numbers) carries the whole map in every round | **Reuse as is** |
| Teammate entries `K_i[agent j]` | consensus state `cpsi` (teammates' ψ, own position inside), `known`, ages, expiry `τ_exp = 3` | **Reuse** |
| A.3 claim matrix `L_i ∈ R^{N×E}` with proposals `g_θ` and per-row consensus | v5 entity-based (EB) plan: `L[B,N,N,8]`, one column per map slot; `V5Consensus` (rows, attention, warm start α = 0.7, K rounds) | **Reuse**; the own row becomes field-derived (new) |
| A.3 importance copies `u_i ∈ R^E` | — | **New** |
| A.4 personal field (kernel, amplitudes, claim repulsion) | — | **New** (`magnet/field.py`) |
| A.5 own claim from the field, every round | — | **New** (a hook in the round loop) |
| A.6 field readout `Q = −βΔΦ + residual` | v4/v5 Q-head = MLP([h; z; τ]) | **New** (replaces the Q-head) |
| A.7 learner (QMIX, windows, recomputed state) | DyCon learner: 5-step windows, carried state stored at the window start and re-run with gradients, COPA A-QMIX mixer unchanged | **Reuse**; add losses |
| Part C baselines: A-QMIX + knowledge, no-relay, no-mix | `v4.baseline: aq` + `aq_map` / `aq_comm` (`+AQMIX_memComm`); `v4.share_map: false`; `tr_A_v4_eps0` | **Reuse** existing runs and switches |

**Consequence:** MAGNET is a v5-EB variant with a new job-to-action path, not a new codebase. Most of the brief's
Prompts 1 and 3 are already done.

## 3. Facts from the code (the brief's Prompt 0) and disagreements

### 3.1 Facts the brief asked to check

| Question | Answer (file) |
|---|---|
| Stable entity indices? Respawn? | Yes: 8 landmark slots (0 home, 1–6 resources, colour `(k−1) mod 3`, 7 invader). A picked resource **respawns** at a new random position (`copa/environment/mpe84_change.py: post_step`). The invader respawns after a catch or breach. Evaluation sets `S5_inv2` / `S5_inv3` have more invaders; the map tracks only the nearest one. |
| Frames | Mode A: global sim units, own absolute position in `o[..., 2:4]`, velocity in `o[..., 0:2]`. Mode B needs `--ego`; lengths are divided by `L` there. |
| Actions | 5 discrete **forces**, not displacements: 0 none, 1 −x, 2 +x, 3 −y, 4 +y (`multiagent/environment.py`, lines 213–219). Dynamics: `dt = 0.1`, damping 0.25, acceleration `= 5 · speed attribute`. |
| Arena, radii | `L = 2` (positions in about [−1, 1]); view `ρ_o = 0.2`; radio `r_c = 0.8` (`dycon.config.derived`). |
| Invader constants | `v4.invader_speed: 0.05` and `v4.breach_radius: 0.12` (`dycon4/config/defaults.yaml`). The invader moves straight toward home. |
| Pay-off | Pick-up `10 · skill_i[colour]`, delivery +1, catch +4, breach −4 (`dycon/env/dynamic_env.py`). |
| Replay | Windows of 5 steps, pushed every 4 steps during the rollout. The carried agent state is stored at the window start; the learner re-runs K rounds with gradients over the window (`dycon/learner.py`, `dycon/rollout.py`). |
| Message size | `dycon.comm.message_bytes`: `4 · K · Σ_i (1 + d_c + d_ψ + m·|S_i|)`. |

### 3.2 Where the brief does not match the code, and the proposed choice

| # | Brief says | Code reality | Proposal |
|---|---|---|---|
| D1 | `taken` is absorbing within the episode | Resources respawn elsewhere | Keep v4's TTL rule: an "absent" fact lasts `ttl_absent` = 10 steps, then the slot is unknown. |
| D2 | `E = 8` entities, columns of the claim matrix | Same 8 map slots as v5 EB | Use v5 EB unchanged (`model.n_roles = 8`). |
| D3 | Unroll the carried state from the episode start | State stored at the window start, 5-step windows | Keep the v4 practice: it is truncated back-propagation, the same for every DyCon arm. |
| D4 | `L_int` label = entity reached **10–15 steps** later | A window has only 5 steps | Compute the label in the rollout, from the agent's own positions over the next `H` steps. Windows are pushed `H` steps late (Section 5.8). |
| D5 | Actions as displacements `δ_a` | Actions are forces with inertia | Read the field at `p̃ = p + v·t_look + ½·a_max·t_look²·u_a`, a short ballistic look-ahead per action (Section 5.6). |
| D6 | Up to 5 trainings at once; 5 seeds per arm | Memory note: about 10 GB RAM per v4 training, so at most 3 at once on 62 GB | 3 at once. Test runs: 6 seeds, 1 outlier removed. Confirmed runs: 12 seeds, 2 removed. |
| D7 | Invader slot = one invader | Same; several invaders are evaluation-only | Same limitation as v4 (to-do "multi-invader map", postponed). |

## 4. Package layout and configuration

MAGNET follows the v5 pattern: a patch layer that installs on top of `dycon5.install` (and so on top of `dycon4`).
**Nothing** in `dycon/`, `dycon4/`, `dycon5/`, `copa/` or `support/` is edited.

```
magnet/
  __init__.py
  install.py        # dycon5.install + 'magnet' config section + results_magnet/ + agent factory + child rewrite
  field.py          # kernel, amplitudes, field and its value at points (pure torch, differentiable)
  importance.py     # f_u proposal and per-entity importance consensus
  agent.py          # MagnetAgent(V5Agent): forward_step with negotiation + field readout
  losses.py         # L_res, L_int, the own-row agreement term
  labels.py         # intent labels H steps ahead (rollout side)
  scripted.py       # scripted-field policy (no learning), Milestone M0
  train.py  run_seeds.py  final_eval.py  evaluate.py  periodic_eval.py   # thin entry modules, as dycon5
  config/defaults.yaml  config/magnet.yaml  config/<arm>.yaml
  scripts/chain_magnet.sh
  tests/test_magnet.py  tests/test_field.py  tests/test_magnet_leak.py
  README.md  CHANGELOG.md
```

**Results root:** `results_magnet/` (git-ignored). `dycon4/compare.py` searches `results_v4`, `results_v5` and
`results`; add `results_magnet` to that list, a one-line change.

### 4.1 The `magnet:` configuration section (defaults: off, so other runs are unchanged)

| Key | Default in `magnet.yaml` | Meaning |
|---|---|---|
| `enabled` | true (false in `defaults.yaml`) | build `MagnetAgent` |
| `sigma1`, `sigma2` | 0.05, 0.30 (× arena half-size, 1 in mode A) | the two kernel scales |
| `eta_init` | 1e-3 | initial claim-repulsion weight `η = softplus(θ_η)` |
| `claim_form` | learned | `learned` (gate `ϱ_ij` from an MLP) or `congestion` (`ϱ ≡ 1`) |
| `claim_priority` | false | add a random priority `ξ_i ~ U(0, 1)` to the input of `f_ϱ` |
| `field_mix` | importance | `importance` (average `u`, then personalise) or `personal` (average the amplitudes) |
| `tau_f` | 0.5, learned | temperature of the own claim row `−Φ(p_e)/τ_f` |
| `beta_init` | 1.0 | `β = softplus(θ_β)` |
| `residual` | on | `on` / `off` (field-only policy) |
| `t_look` | 0.1 s (1 step) | look-ahead of the readout |
| `w_floor` | 0.0 | attention floor `λ_w` |
| `lambda_res` | 0.01 | residual penalty |
| `lambda_int` | 0.1 | intent grounding |
| `int_horizon` | 10 steps | `H` of the intent label |
| `r_reach` | 0.1 | an entity counts as reached within this distance |
| `lambda_acc` | 0.01 | agreement of claim-row copies (Jensen–Shannon, as v4) |
| `lambda_job` | 0.0 | v4's value-guided job loss on the own row. Off: the own row comes from the field. |

## 5. Component specifications

Shapes: `B` environments, `N` agent slots, `E = 8` entities, `A = 5` actions, `H = 128` hidden units.

### 5.1 Knowledge (reused)

- The state is `M[B,N,8,5]`, ψ and `cpsi`, all from `dycon4.tasks`.
- `observe` (own view) and `merge` (each round, freshest wins, delay added) are called exactly as in v4/v5.
- **One new helper,** `entity_features(M, own, hold, c) -> φ[B,N,E,F]`, with:
  - colour one-hot (4);
  - availability (info and present);
  - age / `age_scale`;
  - distance;
  - `τ_breach` for the invader slot (from `advance_invader`, clamped at 0);
  - `is_home`, `is_invader`.

  `F` is about 12. The helper reuses the EB feature code in `dycon5/jobs.py` where it can.

### 5.2 Importance copies `u` (new, carried state key `u[B,N,E]`)

- **Proposal:** `f_u(φ_ie)`, a 2-layer MLP (64 hidden), shared by all agents. It is not personalised: it answers "how
  much does entity e matter to the team".
- **Warm start:** `u⁽⁰⁾ = α·u_prev + (1−α)·f_u(φ)` with α = 0.7, the same α as the plan.
- **Round k, per entity e:**
  - `ū_i[e] = Σ_l w_il,e · u_l[e]`, over senders l whose received map has `info = 1` for e, plus i itself.
  - `w_il,e` = the existing per-sender attention weights of the round, masked to those senders and renormalised. No new
    attention parameters are needed.
  - Optional floor: `w ← (1−λ_w)·w + λ_w/|S|`.
  - Update: `u⁽ᵏ⁺¹⁾ = (1−ε)·u⁽ᵏ⁾ + ε·ū + ε_loc·[e in view]·(f_u(φ_ie) − u⁽ᵏ⁾)`, with ε = 0.5 and `ε_loc` = 0.5, as in
    the plan.
- **Mask:** entities with `info = 0` (unknown) have `u = 0` and do not contribute to the field.
- **Message:** + E numbers per round.

### 5.3 Claims `L` (reused v5-EB plan, own row changed)

- Rows `j ≠ i` are exactly v5 EB: proposals `g_θ` from the 15 entity features, per-row consensus with ages and expiry.
- The availability mask is EB's: a column is valid if the slot is known and present in i's map.
- **New:** the own row `L_i[i,·]` is no longer proposed and averaged. At every round it is set from the own field
  (Section 5.5, step 5). It is still sent, so the others' copies of row i track i's intention.

### 5.4 Personal field (new, `magnet/field.py`)

- **Kernel** (fixed, no parameters): `κ(d) = ½·[(1 + (d/σ₁)²)^(−½) + (1 + (d/σ₂)²)^(−½)]`.
  - Mode A: σ₁ = 0.05, σ₂ = 0.30.
  - Mode B: lengths are in units of `L`, so σ is divided by L as well. The tokens carry `p/L`.
- **Personal amplitude:** `a_ie = f_A(c_i, hold_i, colour_e, avail_e) · u_i[e]`.
  - `f_A` is an MLP with output `s·tanh`, s = 15 (above the largest pick-up value).
  - **Skip prior** added at initialisation and kept as an input feature:
    - `10·skill_i[colour_e] + 1` for a resource when the agent carries nothing;
    - `+1` for home when it carries;
    - 4 for the invader;
    - 0 otherwise.
- **Repulsion gate:** `ϱ_ij = sigmoid(f_ϱ(c_i, c_j, p_j − p_i, age_ij [, ξ_i]))`, or `ϱ ≡ 1` in the congestion form.
- **Field:**

  `Φ_i(x) = −Σ_e a_ie·κ(‖x − p_e‖) + η·Σ_{j≠i, known} ϱ_ij·Σ_e P_i[j,e]·κ(‖x − p_e‖)`

  where `P_i[j,·]` is the masked softmax of row j.
- **Cost:** the field is evaluated only at the A + 1 = 6 readout points and at the E entity positions. That is
  `B·N·(6 + 8)·E` kernel values per round, which is negligible.
- **API:** `field_at(points[B,N,P,2], ent_pos[B,N,E,2], amp[B,N,E], claim_mass[B,N,E], valid[B,N,E]) -> Φ[B,N,P]`.
  The claim mass is `η·Σ_j ϱ_ij·P_i[j,e]`, precomputed per entity, so the field is a sum over E only.

### 5.5 Negotiation rounds (where the new code enters the existing loop)

The v5 `forward_step` (`dycon5/agent.py`) already loops over K rounds:

```
message -> select_inbox -> round (rows) -> map merge -> psi
```

MAGNET adds, per round k:

1. The message gains `u` (E numbers). Rows and ψ are sent as today.
2. Importance consensus (Section 5.2), using the round's attention weights.
3. Row consensus for `j ≠ i`: unchanged.
4. Map merge: unchanged.
5. **Own row from the field:** build `Φ_i` from `u⁽ᵏ⁺¹⁾` and rows `j ≠ i`, then set `L_i[i,e] = −Φ_i(p_e)/τ_f` on
   valid entities (`−∞` elsewhere).

After K rounds, `Φ_i = Φ_i⁽ᴷ⁾`. The consensus-timing switches (`replan_every`, `replan_on_events`) keep working: a
non-replanning agent holds `u` and `L`, and still updates its map.

### 5.6 Readout and Q (new)

- **Look-ahead per action** (forces, not displacements):
  `p̃_i(a) = p_i + v_i·t + ½·a_max,i·t²·u_a`, with `t = t_look`, `a_max,i = 5·speed_i`, `u_a ∈ {0, −x̂, +x̂, −ŷ, +ŷ}`.
  The velocity is `o[..., 0:2]` in mode A. In mode B it comes from the ego track (to confirm).
- `ΔΦ_i(a) = Φ_i(p̃_i(a)) − Φ_i(p̃_i(0))`.
- `Q_i(a) = −β·ΔΦ_i(a) + γ·ρ([h_i; ΔΦ_i(·); c_i; hold_i; τ_breach,i])_a`.
  - `ρ` is a 2-layer MLP whose last layer starts at 0.
  - γ = 1 when `residual: on`, 0 when off.
- **GRU input:** `[e_i; onehot(a_prev); softmax(L_i[i,·])]`. The own-claim summary replaces v4's `z`.
- **Locality, the key property:** Q reads no message, no `cpsi` and no other agent's row directly. Teammates'
  information reaches the action only through `Φ`. A test enforces this (Section 6).

### 5.7 Carried state

- Add `u` to the state keys. `L`, `M`, `cpsi`, ages, `h`, `tstep` and the job seed are already carried.
- Joiners start with `u = 0` and an empty map, as v4.

### 5.8 Losses

`L = L_TD + λ_acc·L_acc + λ_res·L_res + λ_int·L_int`. `L_div` and `L_cap` stay off.

- `L_res = E[‖ρ‖²]`.
- `L_int = CE(softmin_e(Φ_i(p_e)/τ_f), e*_i)`, only where a label exists.
  - The label is `e*_i(t)` = the entity within `r_reach` of the agent's own position at `t + H`.
  - It comes from the global state at `t + H`, which a loss may use.
  - **Rollout change, in `magnet/labels.py`:**
    - keep a queue of pending windows;
    - when step `t + H` arrives, write the label into the window and push it;
    - at the episode end, push the rest with "no label".
  - The delay costs H steps of freshness in the buffer, which is negligible.
- The optional `lambda_job` (v4's value-guided job loss) is an alternative grounding of the own row. It stays off
  unless `L_int` fails.

### 5.9 Message size

Per agent and round:

`1 (id) + 4 (c) + 46 (ψ, the whole map) + 8 (u) + 8·|S_i| (rows)` numbers × 4 bytes.

For N = 5, K = 3, all 5 rows held: `3 · 5 · (59 + 40) · 4` = 5.9 kB per step.

| Method | Numbers per agent and round | Per step (N = 5, K = 3) |
|---|---|---|
| v4 | 1 + 4 + 46 + 5·5 = 76 | 4.6 kB |
| v5 EB | 1 + 4 + 46 + 8·5 = 91 | 5.5 kB |
| MAGNET | 91 + 8 (`u`) = 99 | 5.9 kB |

Report the measured `message_bytes` next to every result.

### 5.10 Initialisation

- `η ≈ 1e-3`.
- The residual's last layer is 0.
- `f_A` starts from the skip prior.

At the start, the policy is therefore "descend toward the most valuable known entity", a sensible scripted behaviour.

## 6. Tests (each must pass before the next milestone)

| Test | Pass criterion |
|---|---|
| Flags-off identity | With `magnet.enabled: false`, a fixed-seed v5 forward pass and one training step give bit-identical outputs and losses. |
| Field values | `Φ` at an isolated well equals `−a·κ(0)`; κ decreases monotonically; the descent action points toward the nearest well; `torch.autograd.gradcheck` passes on small inputs. |
| Look-ahead | With zero velocity, `p̃(a)` moves by `½·a_max·t²` along `u_a`; action 0 does not move. |
| Importance consensus | With ε = 0 and no messages, `u` equals its warm-started proposal. With a weight floor and a connected graph, the per-entity disagreement does not increase (property test on random graphs). |
| Own row | `L_i[i,·]` equals `−Φ_i(p_e)/τ_f` on valid entities and is masked elsewhere. |
| Permutation | Permuting agents permutes the outputs. Permuting resources of the same colour permutes the columns. |
| Locality / leak | Changing anything outside i's view and radio range does not change i's outputs. Perturbing a received row changes `Q_i` only through `Φ_i` (with Φ frozen, Q does not change). |
| Bytes | Measured `message_bytes` equals the formula of Section 5.9. |
| Labels | On a scripted trajectory, the delayed windows carry the right `e*` and windows at the episode end carry "no label". |
| Smoke training | 1 seed, about 1,500 steps on CPU: no crash, finite losses; gradients reach `f_u`, `f_A`, `f_ϱ`, `η`, `β`, `τ_f`, `g_θ`, the attention and the residual. |
| Speed | MagnetAgent's forward time is within 1.5× of v5 EB on CPU (as `test_speed_against_v4`). |

## 7. Milestones, with stop points

| M | Work | Deliverable | Go / no-go |
|---|---|---|---|
| **M0** | Scripted-field policy (`magnet/scripted.py`): skip-prior amplitudes, greedy claims, argmin of `ΔΦ`. Evaluated on S5, 200 episodes × 3 seeds, with (i) oracle knowledge and (ii) own map only. No training. | Table next to `+AQMIX_std` (113.0) and `+v4A_std` (134.1), plus where the scripted agent fails (local minima, oscillation with inertia, chasing the invader). | If the oracle-knowledge scripted field scores below about 100, the policy class is weak here. Fix the look-ahead or kernel before learning anything. |
| M1 | `field.py`, `importance.py`, entity features; their tests | Tests green | — |
| M2 | `MagnetAgent.forward_step` (negotiation + readout), losses, labels, install, entry modules | All Section 6 tests green, smoke training | Gradients reach every listed parameter |
| M3 | Test campaign: `tr_A_magnet`, 6 seeds, 1 outlier removed (as the v5 test) | S5 tier list vs `+v4A_std` and `tr_A_v5_eb` | Continue to M4 only if MAGNET is not significantly worse than v5 EB |
| M4 | Retrained ablations (Section 8), 6 seeds each | Tier lists, reading table | — |
| M5 | Confirmation: `+magnet_std`, 12 seeds, 2 outliers removed | Final table, all seeds as the main result | — |

**About M0:** it costs a few hours of CPU and no training, and it tells early whether "descend a potential" can work
with MPE's inertia.

## 8. Experiments (Part C of the brief, mapped to existing runs)

**Protocol:** S5, `best_val` checkpoint, 1000 episodes per seed. Welch's t-test against `+v4A_std`; all seeds as the
main result and trimmed as sensitivity; Holm correction over the arm family.

| Arm | Config / switch | Exists? | Purpose |
|---|---|---|---|
| A-QMIX | — | `+AQMIX_std` (12) | reference |
| A-QMIX + memory + radio | `v4.baseline: aq`, `aq_map`, `aq_comm` | `+AQMIX_memComm` (12) | communication without a plan |
| DyCon v4 | — | `+v4A_std` (12) | the current method |
| v5 EB (assignment over slots) | `dycon5/config/v5_eb.yaml` | `tr_A_v5_eb` (running) | the claim matrix without the field |
| **MAGNET** | `magnet.yaml` | new | full method |
| MAGNET no-mix | `consensus.eps: 0` (u and rows not averaged; maps still merged) | new | agreement at fixed information |
| MAGNET no-relay | `v4.share_map: false` | new | relay versus averaging |
| MAGNET no-claims | `η ≡ 0` | new | value of the negotiated repulsion |
| MAGNET congestion | `claim_form: congestion` | new | the potential-game form |
| MAGNET field-only | `residual: off` | new | how far the field alone goes |
| Direct Q-head | same inputs (`ΔΦ`, `u`, own row), plain MLP, no `−βΔΦ` term | new | value of the potential structure itself |

**Test-time switches** on every MAGNET checkpoint, through `dycon4.evaluate` / `dycon4.robustness`, which already
exist for v4:
- K = 0;
- ε = 0;
- shuffled messages;
- no map share;
- packet loss 0.3 / 0.6 / 0.9;
- plan noise (dose–response).

Two new switches: field-only and oracle claims (Hungarian assignment on the true state).

**Metrics:**
- the usual five: reward, caught, breaches, collected, delivered;
- assignment conflicts (two agents within `r_reach` of the same entity), double-claim rate;
- field adherence (share of steps where the action taken is the descent action);
- intent accuracy (argmax of the own row equals `e*`);
- per-round disagreement `D_e(k)` and the contraction `ρ̂`;
- `η`, the mean `ϱ_ij`;
- message bytes.

**How to read the results:** as in the brief, Part C. In short:
- MAGNET > no-mix (retrained) → agreement helps;
- no-mix ≈ MAGNET while no-relay is worse → the gain is information relay;
- MAGNET > direct Q-head → the potential structure helps;
- `η → 0` → repulsion is not needed here.

## 9. Cost estimates

| Item | Estimate |
|---|---|
| Implementation M0 | about 1 day of work (scripted agent + evaluation) |
| Implementation M1–M2 | 3–4 days, mostly the forward step, labels and tests |
| One 6-seed arm | 2 waves × about 4.7 h = about 10 h (3 at a time, as v4) |
| M3 + M4 (1 + 6 arms) | about 70 h of GPU time |
| M5 (12 seeds) | about 4 waves, about 20 h |
| RAM | about 10 GB per training (v4 class); 3 at once |
| Message size | about 5.9 kB per step, against 4.6 kB for v4 and 0.66 kB for COPA (formula, Section 5.9) |

## 10. Risks and open questions

1. **Inertia:**
   - MPE actions are forces. Descending the field at the current position can overshoot and oscillate around a well.
   - The look-ahead (D5) and the residual are the mitigations; M0 measures it.
2. **Interception:**
   - A static attraction to the invader's current position chases it from behind.
   - Placing the invader's well at the predicted intercept point is a design choice to compare in M0.
   - That point is where the agent's travel time equals the invader's time to the point.
3. **Few entities:**
   - With 8 slots and 5 agents, the field is shallow and may have flat regions far from known entities.
   - The wide kernel (σ₂ = 0.3) keeps a gradient, but scouting has no entity.
   - Option: add 4 "scout" anchor entities on v4's scout ring (radius 0.7) with a learned constant importance. The
     columns would become 12, which changes the claim matrix.
4. **Symmetry:** identical agents with identical inputs build identical fields. The claim repulsion only breaks ties
   after one agent's row differs; `claim_priority` is the fix to test (the brief's symmetric instances).
5. **Novelty:** not checked beyond the brief's short list:
   - learned artificial potential fields (arXiv 2306.07647; that PDF is in the documentation folder);
   - potential games for allocation (Marden et al. 2009);
   - CBBA (Choi, Brunet & How 2009).

   Check before any claim.
6. **Theory (brief A.8):** statements to prove, not results. The learned gate `ϱ` has no game-theoretic guarantee;
   only the congestion form does.

## 11. What this document does not decide

- **Whether to build MAGNET at all:** the user's to-do item 6 calls it an optional, personal-curiosity study, kept
  separate from the paper results.
- **The order of MAGNET and UMBRA.** UMBRA is in `docs/UMBRA_IMPLEMENTATION.md`. Both can reuse v5 EB as the
  "assignment" control.
