# How a DyCon agent sees the scene

This page traces, through the code, what agent *i* knows when it acts. Paths are relative to `src/marl-copa/`.

Figure: `docs/figures/perception_two_agents.png` (see the end of this page). It is made with
`bash scripts/dycon_render_perception.sh`.

---

## 1. The raw per-step observation (both modes)

`dycon/env/dynamic_env.py` → `DynamicResourceEnv.observe()` returns one dict per environment step. It holds
both local and global arrays, and the agent is only allowed to see some of them.

| Key | Shape | Content | Seen by the agent? |
|---|---|---|---|
| `o` | [N, 14] | COPA `Scenario.observation()` (`copa/environment/mpe84.py`): velocity (2), **position (2)**, held colour one-hot (4), touched-event one-hot (6) | mode A, through the mask |
| `e` | [8, 7] | landmarks (home, 6 resources, invader): **position (2)** + type one-hot [home, red, green, blue, invader] (5) | mode A, through the mask |
| `c` | [N, 4] | characteristics: skill for red / green / blue + speed | own row always; other rows in mode A through the mask |
| `m` | [N, N+8] | **M_i**, local visibility mask (row i = what agent i sees) | yes (mode A) |
| `ms` | [N, N+8] | **M\***, "exists" mask, used by the mixer only | **no** |
| `pos`, `G`, `since_event`, `join`/`leave`, `vel`, `hold`, `at`, `lm_alive` | | physical state, graph, readout-only keys | **no** |
| `links` [K,N,N], `delay` | | which messages arrive in each round | only as *which messages arrive*; the radio's output, not knowledge |
| `ob_self`, `ob_tok`, `ob_mask` | | mode-B sensor output (§4) | yes (mode B) |

**The gate.** `dycon/modules/agent.py` defines `LOCAL_KEYS`:
- mode A: `{o, e, m, c, alive, links, delay}`;
- mode B: `{ob_self, ob_tok, ob_mask, c, alive, links, delay}`.

`DyConAgent.forward_step()` raises an error if any other key is passed. `dycon/rollout.py` → `local_view()`
strips the dict before every call. `tests/test_dycon_leak.py` perturbs every global-only key at every step
and checks that the actions, plans and colour-head outputs stay bit-identical.

---

## 2. Mode A (nominal): which entities enter agent i's input

**The mask M_i.** `copa/environment/mpe84.py` → `Scenario.fill_observability_mask()`, called by COPA's
`post_step` and by `reset_world`:
- **agent j** is visible to i if both are alive and `|p_i − p_j| ≤ rho_o`;
- **landmark k** is visible if it is alive and `|p_i − p_k| ≤ rho_o + size_k`. Home has size 0.08, resources 0.05,
  the invader 0.03, so a landmark counts as visible when its *edge* is in range.
- **i itself** is always visible (distance 0).

`rho_o = 0.2` sim units = 0.1 L. It is computed by `dycon/config.py` → `derived()` and written to
`world.observable_range` in `DynamicResourceEnv.__init__`.

**`--obs-radius <FRAC|inf>`** (2026-11-19) sets `env.rho_o_frac` for every method; `inf` = no masking (M_i = M*).
The tensors keep their fixed size [N, N + L], so no padding changes. `aqmix_full` always uses M* and is not affected.

**Tokens and features.** `dycon/modules/encoder.py` → `LocalEncoder.forward()`, mode A, identical to COPA's agent encoder:
- one **agent token** per slot l: `[o_l ; c_l − 0.5 ; onehot(a_prev_l)]` → `agent_encode` (Linear);
- one **entity token** per landmark k: `e_k` → `other_encode` (Linear);
- COPA's unmodified `MHA` (`copa/modules/attention.py`):
  - agent i's own token asks the query;
  - all N + 8 tokens give keys and values;
  - the softmax weights are multiplied by `m[i]` and renormalised.

  **Invisible tokens get exactly zero weight**, so `e_i` depends only on visible entities.
- `personal` (2-layer MLP) → `e_i` [hidden = 128].

So in mode A, agent i sees:
- **for every visible agent:** its velocity, absolute position, held colour, last task event, its
  characteristics and its previous action;
- **for every visible landmark:** its absolute position and its type;
- **for itself:** the same agent features.

**Frame: global.** All positions (`o[:, 2:4]`, `e[:, :2]`) are absolute world coordinates in [−1, 1]², with
home at the origin. There is no egocentric transform in mode A. Only mode B is egocentric.

---

## 3. From the input to h_i, the messages and the Q-value

`dycon/modules/agent.py` → `DyConAgent.forward_step()`, one decision step:

1. **Encode.** `e_i = LocalEncoder(...)` (above). `psi_i = W_psi · e_i` (`PlanConsensus.W_psi`, size
   d_psi = 8): a compact summary of what i observes, computed once per step.
2. **Messages.** `dycon/modules/consensus.py` → `PlanConsensus.message()`. In each of the K = 3 rounds,
   agent i broadcasts:
   - **id** (its slot index);
   - **c_i** (characteristics);
   - **psi_i**;
   - **L_i**, its full plan copy (agents × 3 role logits) for the rows it knows (`known`);
   - the **age** of each row (flagged `row_expiry = relay_age`).

   Who receives what is `links[k]`: the communication graph G_t (radius r_c = 0.4 L) minus lost messages,
   from `dycon/comm.py` → `Channel.links()`. Delays are handled by `PlanConsensus.select_inbox()`.
   - **What is in a message:** no positions and no raw observations, only psi.
3. **Consensus.** `PlanConsensus.initial_plan()` and K × `PlanConsensus.round()`. The attention query is
   e_i; the key is [c_l; psi_l] of each sender.
4. **h_i.** `h_i = GRU(h_prev_i, [e_i ; onehot(a_prev_i) ; z_prev_i])` (`DyConAgent.rnn`). A joiner starts
   from `phi_w(Σ_l w_l psi_l)` (`PlanConsensus.join_hidden`).
5. **Plan and role.** `PlanConsensus.plan()`: `P_i = softmax_row(L_i^(K) / T_r)` and `z_i = P_i[i, :]`.
6. **Q-head.** `q_i = MLP([h_i ; z_i ; c_i − 0.5])` (`DyConAgent.q_head`).

**The Q-head never receives:**
- the global state s_t (all agents' o / e / c);
- the global mask M\* (`ms`);
- the graph G_t or positions `pos`;
- the other agents' hidden states h_l.

Teammates reach agent i only through the messages (c, psi, L) and, in mode A, through the visible
agent tokens. The global state and M\* are used **only** by the A-QMIX mixer during training
(`dycon/learner.py` → `DyConLearner._mix()`).

The read-only colour head (`TargetHead`, see `dycon/readout.py`) reads `stopgrad([h_i; z_i; c_i])`. It does
not feed back into anything.

---

## 4. Mode B (onboard sensing)

`dycon/env/sensing.py` → `OnboardSensing.observe()`. All per-episode values are stored in the scenario
(`scenario['modeB']`).

- **Heading θ_i.** The direction of the velocity. It is held while the speed is ≤
  `assumptions.modeB_heading_min_speed` (0.05 sim units/s), and is 0 at the start.
- **FOV cone.** An entity can be detected if `|p_j − p_i| ≤ R + size_j` **and** `|bearing| ≤ φ/2`.
  - φ = 120° (`obs.fov_deg`, CLI `--fov-deg`).
  - R = `obs.fov_range_m`. The default `null` gives a constant area equal to mode A's 0.65 m disc: R = √(2·1.327 m² / φ), so 1.126 m at 120°, 1.300 m at 90°, 1.592 m at 60° and 2.252 m at 30°. Set it explicitly with `--cone-range` (alias `--fov-range-m`). It is converted with the map side L = 6.5 m (0.346 sim units at 120°).
- **p_d.** Each visible entity is detected with probability p_d ~ U(0.7, 1) per episode
  (`assumptions.modeB_p_d_range`). Random numbers are drawn with a fixed shape every step, so the detection
  stream does not depend on the policy.
- **sigma.** The relative position gets N(0, σ²I) noise, with σ ~ U(0, 0.05 L) per episode
  (`assumptions.modeB_sigma_frac_range`).
- **Delay.** Detections arrive d_p ∈ {1, 2} steps late (per episode, `obs.perception_delay_values`), via the
  `pending` queue.
- **Token features** (10): `[R(−θ)(p_j − p_i) (2, egocentric) ; type one-hot over [agent, home, red, green,
  blue, invader] (6) ; q (1) ; age (1)]`. q = 1 if a perceived agent carries a resource, and 1 for
  landmarks (`assumptions.modeB_q`).
- **Own token.** `ob_self = [own velocity in own frame (2) ; held one-hot (4) ; touched one-hot (6)]`.
  **Absolute positions never appear in mode B.**
- **Age.** The number of steps since the detection was made, including the perception delay.
- **Encoder.** In `LocalEncoder.forward()`, mode B gives every agent its own token set: the own token plus
  its tracks (`ob_mask`).
- **Heading flip rate (diagnostic).** The share of agent-steps whose heading turned by more than 90° since the previous step (agents active at both steps).
  - Logged in training (`heading_flip_rate`) and evaluation (`episodes.csv`, `eval.json`).

### 4b. `--ego`: the same perception, expressed in one global frame

> **Assumption.** `--ego` assumes that **each robot knows its own pose (position and heading) in a common frame shared by all robots**: for example motion capture on the robot's own pose, or a shared onboard localisation (a common map).
> - Without such a pose estimate, this mode cannot run on the real robots.
> - Only the robot's **own** pose is used. It never receives the true positions of other entities.

- **Detection: unchanged.** Same cone, range, heading, p_d, σ noise and delay. An entity is seen only if it is inside the agent's cone.
- **Conversion.** The measured position in the robot frame `r_ij` (with its σ noise) is moved to the global frame with the agent's own pose:
  `p_j_global = p̂_i + R(θ̂_i) · r_ij`.
  - `p̂_i = p_i + N(0, pose_σ²)` and `θ̂_i = θ_i + N(0, heading_σ²)`.
  - The pose comes from the simulator state. `--pose-sigma` (m) and `--heading-sigma` (deg) are noise stubs, default 0, applied **only** to the pose used in this conversion. They are drawn from a separate generator, so the detections do not change.
- **Token features (10):** `[p_j_global / L (2) ; type (6) ; q (1) ; age (1)]`, with L the arena side (2 sim units). The mask M_i is unchanged.
- **Own token (18):** the 12 values above + `[p_i / L (2) ; cos θ_i, sin θ_i (2) ; p_home / L (2)]`. The home (centre) position is a known constant of the task.
- **Messages.** No new content. ψ_j is computed from the agent's encoding, which is now built from global-frame features, so the embeddings of different agents are comparable. The radio graph (radius r_c) is unchanged.
- **Unchanged:** mode A (`--ego` is ignored there, with one notice line and `ego: false` in the run config), and mode B without `--ego` (bit-for-bit: `tests/test_dycon_ego.py`).
- **Stored with every checkpoint:** `obs_mode`, `ego`, `fov_deg` and `fov_range_m` (`checkpoint_meta.json`). Loading with a different value fails with a clear error.
- **Baselines B2 and B3 must be trained with the same flags for any comparison in mode B.** Mode B is still implemented for DyCon only.

---

## 5. What happens when an entity leaves the radius

- **Mode A: forgotten at once.** The next step's mask bit `m[i, j]` is 0, the token gets zero attention, and
  the entity is no longer part of e_i.
  - The only trace is implicit: whatever the GRU state h_i retained.
  - Teammates' messages carry psi (their summaries), never the entity itself.
- **Mode B: kept as a track with an age.** The last detection stays in `track_feat` with its frozen
  egocentric position, and `age` grows by 1 every step.
  - The track is dropped when `age > modeB_track_ttl` (5 steps).
  - It is dropped immediately if the entity is an agent that left the team.
  - The stored position is not updated, so after the agent moves the track points to where the entity
    *was*, relative to where the agent *was*.

---

## 6. The figure

```bash
bash scripts/dycon_render_perception.sh --set val35 --scenario 0 --step 40 --agent 0 --agent 2 \
     --checkpoint results/TAG/dycon/seed1001/best_val --output docs/figures/perception_two_agents.png
```

- The whole map is faded.
- Mode A draws the observation radius; mode B (`--obs_mode B`) draws the FOV cone.
- **Only the entities in the agent's input are drawn at full strength** (taken from `m[i]` in mode A, from
  `ob_mask[i]` in mode B, with the track age printed).
- With two `--agent` flags, the two views are placed side by side.

Mode A: val35 #0, step 40, agents 0 and 1, driven by the T_run1 policy. Each agent's input holds only what is inside its circle.

![two agents, mode A](figures/perception_two_agents.png)

Mode B: same scenario, step 25, agents 1 and 2, random actions.
- **FOV cones:** only the entities inside the cone, and only those still tracked, count.
- **Ages:** printed next to each tracked entity.
- **Crosses:** where the stored tracks place the entities, seen from the agent's current pose. They lag
  behind when the agent or the entity has moved.

![two agents, mode B](figures/perception_two_agents_modeB.png)
