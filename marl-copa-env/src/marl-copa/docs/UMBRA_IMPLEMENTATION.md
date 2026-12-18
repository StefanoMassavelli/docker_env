# UMBRA: implementation proposal on the current DyCon code

**Status: FAILED BADLY, ABORTED** (user, 2026-12-15). Implemented on 2026-12-11 as DyCon_Umbra1, main arm (V0) only. The 6-seed run scored **S5 23.5 against v4's 134.1**: the policy collapsed after 0.5 M training steps and never recovered. The code (`dycon_umbra1/`) and the results (`results_umbra1/`) were **deleted on 2026-12-16** (user). This document keeps the theory (sections 1–16, the original proposal of 2026-12-09) and the execution record (**section 17**).

**Sources:**
- the user's brief `UMBRA_brief.md` (27 Nov 2026);
- to-do item 6.3 in `DYCON_TODO.md`: "implement UMBRA in the reduced form (scalar price per entity from the LP duals)
  in your environment".

**Scope:** this document specifies that **reduced form, UMBRA-lite**, in the current Resource Collection environment.
The parts of the brief that need its new grid environment are listed in Section 2 as dropped or deferred.

**Readers:** the user, to decide on scope; later, whoever implements it.

---

## 1. Thesis, and the controlled test it allows

DyCon (v4 / v5) agrees on an **assignment**: a plan row per agent, saying who does which job. UMBRA's thesis is that,
when agents compete for the same items, the better thing to agree on is the **dual** of the allocation: a **price**
per item. With prices, an agent best-responds to `Q_i(e) − λ(e)`. Small errors in the agreed prices cost little
(brief, Theorem 2, a bound linear in ε). Small errors in an agreed assignment can cost a whole item
(Proposition 3).

**The controlled test:** same backbone, same radio, same message budget. Only **what is agreed** changes:
- V0 agrees on prices;
- V1 agrees on claims (an assignment).

The v5 entity-based (EB) plan already agrees on an assignment over the 8 map slots, which makes it the natural
"assignment" side.

## 2. What is kept from the brief, adapted, or dropped

| Brief | UMBRA-lite | Why |
|---|---|---|
| New vectorised grid environment, 6–7 invaders, `N ∈ {2..6}` curriculum | **Dropped.** The current environment is used unchanged (MPE, 1 invader, N = 5, evaluation sets S3–S5, D3→5, D5→3, Dvar). | To-do 6.3 asks for "your environment"; comparisons with DyCon need the same environment. |
| Belief map `B_i` (L × L grid) with diff fusion, at most 3 hops | **v4 map** `M[B,N,8,5]`; freshest-wins merge every round; ψ relays the whole map | Already implemented and tested. Relay through ψ is unlimited store-and-forward, a superset of 3 hops. |
| 5-channel spatial price field `{R, G, B, explore, defend}` | **Scalar price per entity** (the brief's variant v4.2 latent) as the main form; the field is an optional Stage 2 (Section 12) | 8 fixed slots make per-entity prices exact. The field mainly serves undiscovered items and exploration in a big grid. |
| Frontier clusters as exploration targets | **4 scout anchors** on v4's scout ring (radius 0.7 around home), with no price | v4 already uses these points for its scout job. |
| Entity id = hash of position + type | **Map slot index** (global and stable: slot k is the same resource for every agent) | Stable slots exist here; see `dycon4/tasks.py`. |
| Hindsight LP duals | **Kept**, on snapshots of the current state (Section 6) | — |
| Price-Teacher (centralised), Price-Student (per agent) + gossip consensus | **Kept**, per entity | — |
| One-round claim protocol | **Kept**, on the radio model (Section 8) | — |
| Lagrangian monotonic mixer | **Kept:** COPA's A-QMIX mixer **unchanged**, fed price-adjusted utilities | No edits in `copa/`. |
| Option-level actions + scripted navigator | **Kept**, with a navigator for MPE forces (Section 4) | Prices act on target choices, not on primitive moves. |
| CBBA / greedy baselines, COPA team-view coach | Greedy and oracle-price heuristics **kept** (U0); CBBA optional; team-view coach **dropped** | Scope. |

## 3. Package layout

UMBRA-lite is a patch layer over `dycon5.install` (and so over `dycon4`), like v5. **Nothing** in `dycon/`, `dycon4/`,
`dycon5/`, `copa/` or `support/` is edited.

```
umbra/
  install.py        # dycon5.install + 'umbra' config section + results_umbra/ + factory + option-level rollout hook
  candidates.py     # the E_max = 12 candidate targets, masks, features (from the v4 map)
  navigator.py      # target -> one of the 5 force actions (MPE dynamics, invader lead pursuit)
  agent.py          # UmbraAgent: encoder + GRU (reused), entity pointer Q, Price-Student, price consensus
  teacher.py        # Price-Teacher (training only, global state)
  oracle.py         # hindsight LP + duals (scipy.optimize.linprog, method "highs")
  claim.py          # one-round claim protocol
  learner.py        # option-level TD with price-adjusted utilities into the unchanged COPA mixer; L_dual, L_distill
  scripted.py       # U0 heuristics: greedy, oracle-price best response
  train.py run_seeds.py final_eval.py evaluate.py periodic_eval.py
  config/defaults.yaml  config/umbra.yaml  config/<variant>.yaml
  scripts/chain_umbra.sh
  tests/test_oracle.py  test_theorem2.py  test_igm.py  test_claim.py  test_navigator.py  test_umbra_leak.py
  README.md  CHANGELOG.md  NOTES.md (written if any part of the theory or design turns out infeasible)
```

**Results root:** `results_umbra/`. Add it to the list of folders `dycon4/compare.py` searches.
**Dependency:** `scipy` 1.10.1 is present in the training container, not on the host.

## 4. Option-level action space and navigator

### 4.1 Candidates (`E_max = 12`, the same for every agent)

| Index | Candidate | Valid when (in agent i's own map) | Priced? |
|---|---|---|---|
| 0 | home | the agent carries a resource | no (λ = 0) |
| 1–6 | resource slots | known, present, and the agent carries nothing | yes |
| 7 | invader | known (an intercept point exists, see 4.3) | yes |
| 8–11 | scout anchors (4 points on the radius-0.7 ring) | always | no |

**Features per candidate e for agent i:**
- type one-hot (4);
- colour one-hot (4);
- relative position (2) and distance;
- ETA `= distance / v_∞,i`;
- skill match `10·skill_i[colour]`;
- age / `age_scale`;
- the price `λ̂_i(e)`;
- for the invader, `τ_breach`.

That is about 16 numbers.

### 4.2 Navigator (deterministic, no parameters)

MPE actions are forces (0 none, 1 −x, 2 +x, 3 −y, 4 +y), with `dt = 0.1`, damping 0.25 and acceleration
`a_max = 5·speed`.

- **Terminal speed:** `v_∞,i = a_max·dt/damping`, per step; capped by `agent.max_speed` if the scenario sets it (to
  check).
- **Desired velocity:** `v* = v_∞ · (g − p)/max(‖g − p‖, r_slow) · min(1, ‖g − p‖/r_slow)`, with `r_slow = 0.1`.
- **Action:** `a = argmax_a u_a · (v* − v)`, with `u_0 = 0`. Action 0 is chosen when the best alignment is ≤ 0.
- **Ties:** fixed order 1 < 2 < 3 < 4.

### 4.3 Invader target (lead pursuit)

- The intercept point `g` is the earliest point on the invader's straight path to home (speed 0.05 per step, from the
  map's last sighting and `advance_invader`) that agent i can reach first:
  `‖p_inv(t) − p_i‖ ≤ v_∞,i·t`.
- It is solved in closed form (a quadratic in t) or on a grid of t ≤ 30 steps.
- If no such point exists before the breach, the invader is not valid for i.

### 4.4 Rollout and replay change (in `umbra/install.py`)

**Acting:**
1. The agent outputs `ũ[B,N,12]` and the mask.
2. ε-greedy (the existing schedule) picks a **target index**.
3. The claim protocol may change it (Section 8).
4. The navigator converts the executed target into the primitive action sent to the environment.

**Storage:**
- The buffer stores the **executed (post-claim) target** as the agent's action, for TD.
- It also stores the primitive action and the claim-round links, for the TD target (Section 9).

Re-deciding every step is standard per-step QMIX; the GRU gives persistence.

## 5. Agent network (UMBRA-lite, shared parameters)

- **Reused:** v4/v5 `LocalEncoder` (`e_i`, 128 hidden) and GRU (`h_i`); the v4 map, observe and merge.
- **Entity pointer Q:** `Q_i(e) = ⟨W_q[h_i; c_i], W_k·f(φ_ie)⟩ / √d + b(φ_ie)`, with `d = 64` and `f`, `b` small MLPs,
  masked to valid candidates.
- **Price-adjusted utility:** `ũ_i(e) = Q_i(e) − λ̂_i(e)`, with `λ̂ = 0` for unpriced candidates.
- **Price-Student:** `λ̂_i⁽⁰⁾(e) = S_ψ(φ_ie, h_i)`, a per-entity MLP with a softplus output (prices ≥ 0, as LP duals).
  It is N-invariant by construction. Only priced and known entities get a price.

## 6. Hindsight dual oracle (`umbra/oracle.py`)

**When:** at every window push (every 4 steps), for the **first step** of the window, for each of the 8
environments: 8 small LPs per push. That matches the brief's snapshot every 5 steps. The global state of that step is
already in the window.

**Items:** resources present at t (all six, seen or not: privileged information is allowed in a loss), plus the
invader if alive.

**Agents:** active agents that carry nothing. A carrier's only option is home, which is uncontested.

**Utilities (in reward units):**

| Item | `u_ij` |
|---|---|
| resource j | `10·skill_i[colour_j] + 1 − β_t·(T_ij + T_j,home)`, with `T` the steps at `v_∞,i`. Dropped if `t + T_ij + T_j,home > 145`. |
| invader | `R_def = 4 + 4 = 8` (catch + breach avoided) if i reaches the intercept point before the breach, else dropped |

- `β_t` is the time cost: a running mean of the team reward per step per agent, updated from the rollouts.
- `R_def = 8` and the form of `β_t` are design assumptions; each gets a config key.

**LP:** `max Σ u_ij·x_ij` subject to `Σ_i x_ij ≤ 1` per item, `Σ_j x_ij ≤ 1` per agent, `x ≥ 0`.
- Solved with `scipy.optimize.linprog(-u, A_ub, b_ub, bounds=(0, None), method="highs")`.
- Item prices: `p*_j = −res.ineqlin.marginals[item rows]`.
- Do **not** use `linear_sum_assignment`: it returns no duals.
- The constraint matrix is totally unimodular, so the LP solution is an assignment.

**Storage:** `dual[8]` (0 for unpriced slots) and `dual_mask[8]`, stored with the window.

**Note:** the snapshot LP is myopic. Resources respawn and carrying takes several steps, so the duals are a
**target signal for the teacher**, not the true values of a sequential game. Theorem 2 applies to the snapshot
assignment only (Section 13).

## 7. Price-Teacher and price consensus

### 7.1 Teacher (training only)

- `λ_s(e) = T_φ(global state)`.
- Architecture: one attention layer over entity tokens (true positions, colours) and agent tokens (positions, skills,
  carried), then a per-entity softplus head.
- Its inputs are the global state the mixer already receives in the learner (`b['e']`, observations, `c`).
- It is never called at execution; a test asserts that.

### 7.2 Student consensus (execution and training), K rounds on the radio links of `dycon.comm`

- **Per round and per entity e:** `λ̂_i ← Σ_{j ∈ N_e(i) ∪ {i}} W_ij·λ̂_j`.
  - `N_e(i)` = senders linked to i in this round **and** holding entity e (`info = 1`).
  - Metropolis–Hastings weights on that per-entity graph: `W_ij = 1/(1 + max(deg_i, deg_j))`,
    `W_ii = 1 − Σ_j W_ij`. They are doubly stochastic, so the average is preserved on a static connected graph.
- The map is merged in the same rounds, as v4.
- **Optional dual-ascent correction:** `+ η·(demand_i(e) − 1)`, where `demand_i(e)` is the number of teammates in
  i's belief whose best target is e. Default η = 0 (brief).
- Loss, delay (0–2 steps) and range are exactly `comm.py`'s.

## 8. Claim protocol (`umbra/claim.py`, one extra radio round)

1. Each agent computes `e_i* = argmax_e ũ_i(e)`, or an ε-greedy random target during training, and broadcasts
   `(slot index, ũ_i(e_i*))`.
2. **Contested candidates** are resources and the invader. Scout anchors count as contested only if two agents are
   within `ρ_o` of the anchor.
3. On a conflict the higher `ũ` keeps the target; ties go to the lower agent index.
4. Each loser takes its best **non-conflicting** candidate among the claims it heard.
5. **One round only:**
   - a second-choice conflict is accepted and counted as a duplicate;
   - claims lost to packet loss are not heard, so duplicates are possible and measured.
6. **Radio:** the claim round uses link matrix `K + 1` (request `K + 1` rounds from `comm.links`). It costs
   2 numbers per agent.

## 9. Lagrangian mixer and TD (`umbra/learner.py`)

- **Mixer input:** `Q_tot = Mix(ũ_1(e_1), …, ũ_n(e_n); s)`, using **COPA's A-QMIX mixer unchanged**. Its weights are
  non-negative (hypernetworks with absolute values), so `∂Q_tot/∂ũ_i ≥ 0`. It accepts any N.
- **Price source per batch:** the teacher `λ_s` with probability `1 − α`, the student `λ̂` with probability α.
  α anneals 0 → 1 over the first 50% of training. At execution only the student is used.
- **TD target at t + 1:**
  - the target network's `ũ` with the same price source;
  - the joint action is the **post-claim** choice, obtained by replaying the claim protocol on the stored round-`K+1`
    links.

  So the target policy is the policy that is executed. Plain QMIX `max` would ignore conflicts.
- **Losses:**
  `L = L_TD + β_dual·Σ‖λ_s − p*‖²_mask + γ_distill·Σ_i Σ_e c_i(e)·(λ̂_i(e) − sg(λ_s(e)))² + δ_cs·L_cs`
  - Defaults: `β_dual = 1`, `γ_distill = 1`, `δ_cs = 0`.
  - `c_i(e)` = 1 if the entity is known in i's map with age < 20, else 0.1.
  - `L_cs` is the optional complementary-slackness penalty of the brief.
- **Optimiser, schedule, windows, target updates:** exactly the DyCon learner's (RMSprop, lr 3e-4, batch 256, target
  every 200 updates, 5-step windows). The brief's EPyMARL defaults are not used, so that the comparison with DyCon is
  fair.

## 10. Variants (same backbone, same budget)

| ID | Name | Agreed content | Config |
|---|---|---|---|
| **V0** | UMBRA-lite | scalar prices (7 priced slots) + claim round | `umbra.yaml` |
| V1 | UMBRA-Claims | the own claim row over the 12 candidates (v5-EB-style consensus), used as an additive bias on `Q_i`; claim round kept | `umbra_v1.yaml` |
| V2 | UMBRA-NoPrice | nothing (λ ≡ 0); maps still merged | `umbra_v2.yaml` |
| V3 | UMBRA-NoHindsight | teacher trained by TD only (`β_dual = 0`) | `umbra_v3.yaml` |
| V4a | UMBRA-NoAveraging | price rounds off; maps merged (agreement removed at fixed information) | `umbra_v4a.yaml` |
| V4b | UMBRA-K0 | no messages at all | `umbra_v4b.yaml` |
| V5 | UMBRA-NoClaim | claim protocol off | `umbra_v5.yaml` |

**Same-budget rule:**
- V0 sends `7` prices + ψ + `c` + id per round, plus 2 numbers in the claim round.
- V1 sends **its own row only**, 12 numbers instead of 7. That is the closest budget. Log `message_bytes` for both.
- Assert in a test that the difference is at most 5 numbers per agent and round, and report it.
- Sending all rows (as v5 EB does) would give V1 about 7× the budget.

**External references (existing runs, different backbone):**
- `+v4A_std`;
- `tr_A_v5_eb` (running now, assignment consensus with primitive actions);
- `+AQMIX_std`;
- `+AQMIX_memComm`.

## 11. Tests

| Test | Pass criterion |
|---|---|
| `test_oracle` | On random instances with ≤ 4 agents and ≤ 5 items, the LP value equals brute-force enumeration; the duals satisfy complementary slackness; dropped pairs never get assigned. |
| `test_theorem2` | Synthetic assignment instances: perturb `p*` by ε (sup norm), best-respond, run the claim protocol, check `W ≥ W* − 2ε·min(N, |J|)`. **If it fails, report it in `NOTES.md` and do not change the protocol to make it pass.** A failure would mean the claim protocol does not give ε-CS assignments. |
| `test_igm` | For random inputs and fixed prices, the joint argmax of `Q_tot` equals the tuple of per-agent argmaxes of `ũ_i`. |
| `test_claim` | Deterministic; ties broken by index; one round; with all links up, no duplicate on contested candidates when every agent has a free second choice. |
| `test_navigator` | From rest, the chosen force moves the agent toward the goal; it reaches a static goal within the ETA bound; the intercept point lies on the invader path and is reachable first. |
| `test_umbra_leak` | Changing anything outside i's view and radio range does not change i's `λ̂`, `ũ` or action; the teacher is never called by the acting code. |
| Consensus | With MH weights on a static connected graph, the per-entity price mean is preserved and the disagreement contracts. |
| Bytes | Measured equals formula; the V0 / V1 budget assertion. |
| Smoke training | 1 seed, about 1,500 steps on CPU, each of V0, V1, V2: finite losses; gradients reach the pointer Q, student, teacher and mixer. |
| Identity | With `umbra.enabled: false`, v5 runs are bit-identical. |

## 12. Milestones, with stop points

| M | Work | Go / no-go |
|---|---|---|
| **U0** | No training. Oracle, `test_theorem2`, navigator, claim protocol, and three scripted policies on S5 (200 episodes × 3 seeds): (a) greedy with true positions; (b) oracle-price best response + claim; (c) greedy from the own map + radio. | Gate: the navigator must make (a) competitive. If (a) is far below `+AQMIX_std` (113.0), the option-level action space loses control (interception, inertia); fix the navigator before learning. |
| U1 | Backbone at option level = **V2** (no prices); 6 seeds | Must reach at least `+AQMIX_std`. Otherwise the problem is the option layer, not the prices. |
| U2 | Teacher + Lagrangian mixer with teacher prices only (α = 0); `test_igm` | Teacher error on held-out snapshots decreases; TD stable |
| U3 | Student + consensus + claim = **V0**; test campaign, 6 seeds, 1 outlier removed | S5 tier list against V2, `tr_A_v5_eb`, `+v4A_std` |
| U4 | V1, V3, V4a, V4b, V5, 6 seeds each; robustness sweeps (Section 13) | — |
| U5 | Confirmation of the best form, 12 seeds, 2 outliers removed | — |
| (Stage 2) | 5-channel spatial price field (the brief's form) on a 16×16 grid, only if V0 > V2 and the scalar form looks limited by exploration | — |

## 13. Experiments (the brief's E1–E6, adapted)

| ID | Question | Protocol here | Falsified if |
|---|---|---|---|
| E1 | Main performance | S5, 6 seeds (test) / 12 (confirmed), 1000 episodes per seed, all seeds main + trimmed | — |
| E2 | Robustness to consensus quality (core) | Sweeps on trained V0 and V1 checkpoints: K ∈ {0, 1, 2, 3, 5}; packet loss {0, 0.3, 0.6, 0.9} (`dycon4.robustness`); Gaussian noise σ on the agreed content (prices for V0, rows for V1); radio range if configurable at evaluation (to check) | V0 degrades as sharply (threshold-like) as V1 |
| E3 | Margin | Per decision, the margin Δ = gap between best and second-best `ũ` (teacher prices), against duplicates and misses | V1 failures are not concentrated at low Δ |
| E4 | Dual fidelity | Per episode, `‖λ̂ − p*‖` (oracle run during evaluation, global state used only for this metric) against return | No negative correlation |
| E5 | Dynamic composition | D3→5, D5→3, Dvar (existing sets) | V0 not faster to recover than V1 |
| E6 | Generalisation | N = 3, 4 (sets S3, S4) with the N = 5 checkpoints | — |

**Metrics:**
- the usual five;
- duplicate-target rate, missed-invader rate;
- specialisation index (share of pick-up points from the agent's best colour);
- price disagreement `mean ‖λ̂_i − λ̂_j‖` over linked pairs;
- dual error;
- bytes per message;
- gap to the oracle-price scripted policy.

**Signature figure:** an animated episode with the price of each slot drawn as a bar or ring next to the entity.

## 14. Cost estimates

| Item | Estimate |
|---|---|
| U0 (oracle, tests, navigator, scripted policies) | about 2 days of work, CPU only |
| U1–U3 implementation | about 5 days (rollout hook, pointer Q, learner, teacher, student, claim) |
| LP cost | 8 tiny LPs (≤ 5 × 7 variables) per window push; well under 1% of the rollout time |
| One 6-seed arm | about 10 h (2 waves of 3); the option layer may be a little faster than v4 |
| U1 + U3 + U4 | 7 arms, about 70 h of GPU time |
| RAM | as v4, about 10 GB per training; at most 3 at once |

## 15. Risks and open questions

1. **Control loss at the option level:** v4 and A-QMIX choose forces directly; UMBRA delegates motion to a scripted
   navigator. Interception with inertia is the hardest case. U0 measures it before any training.
2. **Myopic duals:** the snapshot LP ignores respawns, carrying time and the invader's respawn. The prices are a
   shaped signal, not exact values, and Theorem 2 covers only the snapshot.
3. **Few priced items:**
   - with 5 agents and at most 7 priced items, many items stay unassigned in the LP, so their dual is 0;
   - prices will be informative mostly for the high-skill colours and the invader;
   - V2 against V0 tells whether this is enough.
4. **Target-policy mismatch:** solved by replaying the claim protocol in the TD target (Section 9). It needs the
   round-`K+1` links stored in the window.
5. **Scale of `ũ`:** subtracting prices of 10–15 reward units shifts the utilities fed to the mixer. Watch the TD
   stability in U2. The fallback is a learned scale on λ in the mixer only.
6. **Theory status:** Theorem 2 and Proposition 3 are the brief's statements; `test_theorem2` is a numerical check,
   not a proof. Novelty is unchecked beyond the brief's list:
   - Bertsekas' auction and ε-complementary slackness;
   - CBBA (Choi, Brunet & How 2009);
   - the price-based MARL literature.

## 16. What this document does not decide

- **Whether to build UMBRA-lite:** to-do item 6 calls it optional and separate from the paper.
- **The order relative to MAGNET** (`archive/mag/MAGNET_IMPLEMENTATION.md`). Both reuse the v4 map and radio and can share
  `tr_A_v5_eb` as the assignment reference.
- **Whether the full brief (new grid environment, spatial field, N curriculum) is wanted later.** That would be a
  separate project.

## 17. Execution record and result: a brutal failure (2026-12-11 to 2026-12-16)

### 17.1 What was built (DyCon_Umbra1, variant V0)
The implementation was a patch layer over `dycon5`, with results in `results_umbra1/`. It followed sections 3–11 of this document.

| Part | What it did |
|---|---|
| Candidates | 12 targets: home (when carrying), the 6 resources, the invader's earliest reachable intercept point, 4 scout anchors on the ring r = 0.7; 16 features each |
| Navigator | Scripted velocity matching at $v_\infty$ = speed; turns the chosen target into one of the 5 forces (no parameters) |
| Agent | Encoder, v4 map, GRU on [e; previous target], entity-pointer $Q_i(e)$ |
| Student prices | $\lambda_i^{(0)}(k)=\mathrm{softplus}(S([\phi_{ik};e_i]))$ on 7 priced slots; K = 3 radio rounds average each slot's price over the heard holders; prices travel in ψ ($d_\psi$ = 54), no plan rows |
| Acting | $\tilde u_i(e)=Q_i(e)-\lambda_i(e)$; ε-greedy over valid targets, then a one-round claim protocol (the higher $\tilde u$ keeps a contested target), then the navigator |
| Oracle | Hindsight assignment LP on the true state of every window start (scipy HiGHS); its duals are the item prices $p^\star$ |
| Teacher | Attention over the global state (training only), fitted with $L_{dual}=\lVert\lambda_s-p^\star\rVert^2$ and distilled into the student with $L_{distill}$; teacher prices used online with probability $1-\alpha$, α annealed 0 → 1 over the first half of training |
| Mixer and TD | The unchanged COPA mixer on $\tilde u$; TD target = the target network's $\tilde u$ of the post-claim greedy choice |

**Deviations from this design:**
- prices averaged with equal weights instead of Metropolis–Hastings (the senders' degrees are not in the message);
- the claim round reused the last consensus round's links instead of an extra (K+1)-th round;
- the reconnection rule was off (it steers primitive actions);
- the LP time cost β_t was a running mean of the reward per step per agent;
- the U0 gate and the variants V1–V5 were never built.

**Tests:** 10 passed. They covered:
- the LP against brute force, plus complementary slackness;
- the claim protocol;
- the navigator against the real physics;
- the intercept point;
- the factory, and that the run is unchanged when the flags are off;
- that price consensus contracts;
- that the teacher is never called when acting;
- that the mixer is monotone;
- message bytes;
- a smoke run of training plus evaluation.

**Theorem 2, numerical check (not a proof):** with ε = 0.3 price noise, 7 of 60 synthetic instances (3 agents, 4 items) ended below $W^\star-2\varepsilon\min(N,J)$ with the one-round claim protocol. One claim round does not give an ε-complementary-slackness assignment: a clash on the second choice stays a duplicate. The protocol was deliberately not changed to make the check pass.

### 17.2 Result
The run `tr_A_umbra1` used 6 seeds (1001–1011) and 7.5 M steps each, in mode A at radius 0.1 L. It was evaluated on S5 (1000 scenarios per seed).

| | Umbra1 | v4 (`+v4A_std`) |
|---|---|---|
| S5 reward, all seeds | **23.5 ± 10.3** (6 seeds) | 134.1 ± 14.7 (12) |
| S5 reward, 1 outlier removed (seed 1007) | 20.4 ± 7.7 | 138.3 ± 12.0 (10) |
| Invaders caught / breaches per episode | 2.2 / 3.3 | 4.6 / 1.5 |
| Resources collected / delivered | 4.4 / 3.7 | 20.5 / 18.6 |

- **Gap:** −110.5 against v4 (95 % CI −123 to −98, p < 0.0001, Welch) and −111.5 against v5 EB (an agreed assignment).
- **Per seed (S5):** 20.7, 31.1, 11.4, 39.1, 15.1, 23.9.
- **Training curves (validation reward):** every seed peaked early, at 7.9–28.2 between 0.2 M and 0.6 M steps. Then they fell, to between −9.5 and −0.1 at 7.5 M steps. v4 reaches about 100 on the same validation set. The policy did not merely learn slowly: it **unlearned**, and the agents ended up collecting almost nothing. The cause was never diagnosed before the abort. The decline starts at about 0.5 M steps, while α is still small, so the hand-over of prices from the teacher to the student alone does not explain it.

### 17.3 Decision
- The user aborted Umbra on 2026-12-15, with no further work planned.
- The user deleted the code and the results on 2026-12-16.
- The code remains in git history: commit `87f2a4b` contains `marl-copa-env/src/marl-copa/dycon_umbra1/`. The results folder was git-ignored, so it is gone; the numbers above are all that is kept.
- Also kept: the workflow diagram `docs/figures/workflow_umbra1.{png,svg,html}`, `docs/TECHNICAL_REPORT.md` Research log §20 and §22 (Appendix A), and `docs/ALGORITHMS.md` §12.
