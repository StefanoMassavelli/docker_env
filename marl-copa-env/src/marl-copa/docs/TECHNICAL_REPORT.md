# DyCon vs COPA vs A-QMIX: technical report

*State of the project on 2026-11-24; sections 15–23 updated up to 2026-12-15. Every formula is taken from the code (file and function given). Every number
is recomputed from `results/` at the time of writing. Paths are relative to `src/marl-copa/`.*

---

## 0. Summary

> **Update 2026-12-15: DyCon v4.2 is the best DyCon version on the same seeds (§23).** It keeps v4's jobs and map, and replaces the averaged
> plan with per-agent claims fused by maximum certainty (3 rounds), with the teammates' intentions in the critic.
> - S5, 6 seeds: 150.7 ± 6.0, defence 80.4 %, against v4 143.2 on the same seeds (+7.5, paired p = 0.23) and 134.1 on
>   v4's 12 seeds (p = 0.004).
> - At radius 0.2 L (6 seeds): 155.8 against v4's 155.3 on the same seeds (paired p = 0.85): equal.
> - **12 seeds (2026-12-16):** 144.6 ± 10.2 against v4's 134.1 on the same 12 seeds (paired +10.6, p = 0.023); trimmed
>   (2 of 12 removed) 147.9 against 138.3 (Welch p = 0.049). v4.2 does not beat COPA (169.4).
> - The v4 ablations repeated on v4.2 (consensus and coefficient arms) and Magnet3 run in the 2026-12-17 campaign (§23.7).
> - The tables below are the original 3-seed state of 2026-11-24.

**Task.** A team of 3–5 robots (up to 6 in the dynamic sets) shares a 6.5 m × 6.5 m arena. They collect coloured
resources, carry them home, and intercept an invader that walks towards home. Each robot has its own skill per
colour and its own speed. The team reward is COPA's, unchanged (§2).

**Methods compared.** All of them are trained centrally (CTDE) with the same monotonic A-QMIX mixer, which
sees the global state during training only.

| Method | What an agent knows when it acts | Communication |
|---|---|---|
| **A-QMIX** | its own local view (radius 0.65 m) | none |
| **A-QMIX-full** | the whole map (every entity) | none (full observability is an oracle) |
| **COPA** | its own local view + a strategy vector from an **omniscient coach** every 4 steps | coach → agents downlink |
| **DyCon** (this work) | its own local view + what its neighbours tell it: K = 3 rounds of **decentralised consensus** on an agent × role plan, plus an 8-number observation summary ψ | agent ↔ agent radio, radius 2.6 m, lossy, delayed |

**Headline results (test set S5: 5 agents, unseen characteristics, 1000 stored episodes, mean ± std over 3 seeds, mode A).**

| Method | Reward | Defence success | Resources | Comm. bytes / step |
|---|---|---|---|---|
| COPA | **168.2 ± 16.9** | 0.88 | 19.9 | 658 (downlink) |
| A-QMIX-full | 154.4 ± 18.0 | 0.75 | 19.7 | 0 |
| DyCon, new training | 126.9 ± 4.3 | 0.70 | 18.1 | 1638 |
| DyCon, old training + invader in ψ | 120.0 ± 10.7 | 0.70 | 15.9 | 1887 |
| DyCon, old training | 117.7 ± 5.3 | 0.66 | 16.9 | 1646 |
| A-QMIX | 115.4 ± 15.2 | 0.66 | 16.3 | 0 |

**Main findings.**
1. **DyCon is above A-QMIX but not yet significantly.** The new training is +11.4 reward (+10 %) above A-QMIX,
   but with 3 seeds and A-QMIX's large seed spread this is not significant (Welch p = 0.32). The old training is
   level with A-QMIX (+2.3, p = 0.83).
2. **In the new training the role consensus is idle.** In every seed and in both modes the plan rows stay
   uniform for the whole run: the role entropy stays at ln 3 ≈ 1.10, so every agent's role input is
   z_i ≈ (⅓, ⅓, ⅓) and carries no information. In the old training the plans do sharpen (entropy 0.07), but the
   roles are not spread across the team, and that training is no better than A-QMIX. So **the gain of the new
   training cannot come from role agreement**. The candidates are the ψ read in the Q-head, the coherence reset,
   and the plan losses' side effects (§10.4).
3. **The gap to COPA / A-QMIX-full is an information gap.** The global methods pick resources that match the
   agent's skill (mean skill per pick-up 0.63–0.65 against 0.55–0.56) and almost never let an unseen invader
   through (0.0–0.17 unseen breaches per episode against 0.70–0.88). Neither is what the current consensus
   shares (§10.5).
4. **DyCon is much more stable across seeds.** Its seed std is 4–5 reward points against 15–18 for every
   baseline. The exception is old + invader-in-ψ, where one seed out of three (1003) learned a distinct
   defending strategy (§12.3).
5. **Mode B (onboard cone + global frame) is flat at about 121–124 for every DyCon variant.** Invaders are
   almost always seen there, but are caught only about half the time: the 1–2 step perception delay is the
   bottleneck, not the knowledge (§9.3).

**Open leads (§14):** more seeds; frozen schedules (ε and T_r end at 5M); a larger observation area; and,
added by this report, two ablations that isolate the consensus itself (`--K 0`, and the new training without
plan losses or without the ψ read).

---

## 1. Notation

| Symbol | Meaning | Value |
|---|---|---|
| $N$ | agent slots in the world | 6 |
| $n_t$ | active agents at step $t$ | 3–5 training, 5 in S5 |
| $\mathcal{A}$ | actions: no-op, −x, +x, −y, +y | $\lvert\mathcal A\rvert = 5$ |
| $m$ | latent roles (meant as collect / defend / deliver) | 3 |
| $K$ | consensus rounds per step | 3 |
| $H$ | hidden size (encoder, GRU, MLPs) | 128 |
| $d_c$ | characteristics $c_i = [c_{i,r}, c_{i,g}, c_{i,b}, v_i]$ | 4 |
| $d_\psi$ | size of the observation summary ψ | 8 (+4 with `--invader-psi`) |
| $\rho_o$ | observation radius (mode A) | 0.1 L = 0.2 sim = 0.65 m |
| $r_c$ | communication radius | 0.4 L = 0.8 sim = 2.6 m |
| $T_r$ | role temperature | 1.0 → 0.3 |
| $\alpha,\ \varepsilon,\ \varepsilon_{loc}$ | consensus memory, step size, local weight | 0.7, 0.5, 0.5 |
| $\tau_{exp}$ | row expiry (steps without news) | 3 |
| $\gamma$ | discount | 0.99 |
| $M_i$, $M^{\ast}$ | local visibility mask of agent $i$; global "exists" mask | – |

Distances are in simulator units (sim): the arena is $[-1, 1]^2$, so $L = 2$ sim = 6.5 m and 1 sim = 3.25 m.

---

## 2. Environment

Code: `copa/environment/mpe84.py` (COPA's scenario, unmodified), wrapped by `dycon/env/dynamic_env.py`
(team changes, event log), `dycon/env/scenario.py` (episode sampling) and `dycon/comm.py` (radio).

### 2.1 Entities

| Entity | Count | Size (radius, sim) | Behaviour |
|---|---|---|---|
| agent | 6 slots, $n_t$ active | 0.04 | moves with the 5 discrete actions |
| home | 1, at the origin | 0.08 | fixed |
| resource | 6 = 2 red, 2 green, 2 blue | 0.05 | respawns at once after a pick-up, uniformly in the ring $0.4 \le \lVert p\rVert < 0.95$, at least 0.1 from the other resources |
| invader | 1 | 0.03 | spawns at $\mathrm{clip}(1.42(\cos\theta, \sin\theta), \pm 0.99)$, $\theta \sim U[0, 2\pi)$, so at a radius between 0.99 and 1.40; walks **0.05 sim per step straight to home**; after it is caught or breaches, respawns after $U\{1..10\}$ steps |

An invader that nobody stops reaches home in $(r_0 - 0.12)/0.05 \approx 17$–26 steps, so an episode of 145
steps sees about 5–7 invaders. A collision ("touch") is $\lVert p_a - p_b\rVert \le s_a + s_b + 0.01$.

### 2.2 Dynamics (`copa/multiagent-particle-envs/multiagent/core.py`)

Action $a \in \{0, \dots, 4\}$ gives a unit direction $u_a \in \{0, -e_x, +e_x, -e_y, +e_y\}$. With the agent's
speed characteristic $v_i$, mass 1, $\Delta t = 0.1$ and damping 0.25:

$$
\mathbf v \leftarrow 0.75\,\mathbf v + 5 v_i\, u_a\, \Delta t,\qquad
\mathbf v \leftarrow \mathbf v \cdot \min\!\Big(1, \frac{v_i}{\lVert \mathbf v\rVert}\Big),\qquad
\mathbf p \leftarrow \mathbf p + \mathbf v\, \Delta t .
$$

So $v_i$ sets both the acceleration ($5 v_i$) and the top speed ($v_i$ sim/s).

### 2.3 Characteristics (`dycon/env/scenario.py: sample_chars`)

| | Skills $c_{i,r}, c_{i,g}, c_{i,b}$ | Speed $v_i$ |
|---|---|---|
| Training and Val | each from $\{0.1, 0.5, 0.9\}$ | from $\{0.3, 0.5, 0.7\}$ |
| Test sets (S3, S4, S5, D…) | each $\sim U[0.1, 0.9]$ | $\sim U[0.2, 0.8]$ |

The test characteristics are never seen in training: S5 measures generalisation to new robots.

### 2.4 Reward (`mpe84.Scenario.reward`, unmodified)

Per agent $i$ and step, evaluated in agent order. The **first matching branch returns**:

1. **Breach.** If the invader is alive and touches home: $r^i \mathrel{-}= 4$, the invader dies. Only the first
   agent evaluated in that step is charged, so a breach costs the team exactly −4.
2. **Catch.** If the invader is alive and touches agent $i$: $r^i = +4$, the invader dies.
3. **Pick-up.** If agent $i$ holds nothing and touches a resource of colour $k$: $r^i = 10\, c_{i,k}$, and it
   now holds $k$.
4. **Delivery.** If agent $i$ holds a resource and touches home: $r^i = +1$.

$$
r_t = \sum_{i=1}^{N} r_t^i, \qquad \text{M1 (episode reward)} = \sum_{t=0}^{144} r_t .
$$

**Consequences.**
- **Pick-ups dominate.** One pick-up is worth 1–9 points, on average about 5.5 for DyCon. In S5 about 80 % of
  the return is pick-ups (§10.5).
- **Choosing the colour matters.** Picking the colour of one's best skill instead of a random one is worth up to
  $10\,(\max_k c_{i,k} - \bar c_i)$ per pick-up, about +2 on average with test skills.
- **A defence is a swing of 8.** A catch (+4) instead of a breach (−4).
- **Deliveries are cheap (+1).** But an agent must deliver before it can pick up again, so they gate the
  pick-up rate.

### 2.5 Episodes and team composition

| | Team | Events (join / leave) | Characteristics |
|---|---|---|---|
| Training (user choice) | fixed per episode, $n \sim U\{3,4,5\}$ | none | train |
| Val = `val35` (checkpoint choice) | fixed, 3–5 | none | train |
| S3 / S4 / S5 | fixed 3 / 4 / 5 | none | test |
| D3→5 / D5→3 | starts 3 / 5 | joins / leaves every $\nu \sim U\{8..12\}$ steps | test |
| Dvar | starts 4, kept in 2–6 | mixed 50/50 | test |

- Every episode lasts **145 steps**.
- Agents start evenly spaced on a circle of radius 0.12 around home.
- A joiner gets the least recently freed slot and a uniform position in $[-0.95, 0.95]^2$. A leaver is chosen
  uniformly at random and drops what it holds.
- All test sets are generated once, stored with SHA-256 hashes (`dycon/scenarios/`), and shared by every method.

### 2.6 Radio channel (`dycon/comm.py`), DyCon only

- **Graph:** $G_t[i,l] = 1 \iff i \ne l$, both active and $\lVert p_i - p_l\rVert \le r_c = 0.8$ sim (2.6 m).
- **Loss:** per episode $p \sim U(0, 0.3)$. Every directed message (receiver, sender, round) is dropped
  independently with probability $p$:
  $\mathrm{link}^{(k)}_t[i,l] = G_t[i,l]\cdot \mathbb 1[u^{(k)}_{il} \ge p]$.
- **Delay:** per episode $d \in \{0, 1, 2\}$ steps. Every message of the episode arrives $d$ steps late. The
  range is checked when the message is received.
- **Test averages (S5):** $\bar p = 0.149$, $\bar d = 1.01$.

The baselines do not use the radio. COPA's coach broadcasts with no loss and no range limit: it is omniscient
by design.

---

## 3. Observations

### 3.1 Raw arrays (`dycon/env/dynamic_env.py: observe`)

| Key | Shape | Content | Who may use it |
|---|---|---|---|
| `o` | $[N, 14]$ | per agent: velocity (2), **absolute position** (2), held colour one-hot (4: none, r, g, b), last touched one-hot (6) | agents, through their mask (mode A) |
| `e` | $[8, 7]$ | per landmark (home, 6 resources, invader): position (2) + type one-hot (5) | agents, through their mask (mode A) |
| `c` | $[N, 4]$ | characteristics $[c_r, c_g, c_b, v]$ | own row always; other rows through the mask |
| `m` = $M_i$ | $[N, N+8]$ | local visibility | the agent (mode A) |
| `ms` = $M^{\ast}$ | $[N, N+8]$ | "exists / alive" mask | **mixer, coach and A-QMIX-full only** |
| `links`, `delay` | $[K, N, N]$, scalar | which messages arrive | DyCon (it is the radio's output, not knowledge) |
| `ob_self`, `ob_tok`, `ob_mask` | | mode-B sensor output | the agent (mode B) |

### 3.2 Mode A: visibility disc (`mpe84.fill_observability_mask`)

$$
M_i[j] = \mathbb 1\big[\text{$i$, $j$ alive}\ \wedge\ \lVert p_i - p_j\rVert \le \rho_o\big]\ \ (\text{agents}),\qquad
M_i[k] = \mathbb 1\big[\text{$k$ alive}\ \wedge\ \lVert p_i - p_k\rVert \le \rho_o + s_k\big]\ \ (\text{landmarks}),
$$

with $\rho_o = 0.2$ sim (0.65 m). The frame is **global** (absolute coordinates). An invader moving at 0.05/step
enters a standing agent's disc (radius 0.23 for it) only about 4–5 steps before reaching that agent.

### 3.3 Mode B: onboard cone (`dycon/env/sensing.py`, DyCon only)

- **Cone:** aperture $\varphi = 120°$, length $R = \sqrt{2A/\varphi}$ with $A = \pi(0.1L)^2 = 1.327\ \text{m}^2$
  (the same area as mode A's disc), so $R = 1.126$ m = 0.346 sim. No occlusion.
- **Heading:** $\theta_i$ = direction of the velocity, held while the speed is ≤ 0.05 sim/s.
- **Detection:** entity $j$ is detectable iff $\lVert p_j - p_i\rVert \le R + s_j$ and
  $\lvert \text{bearing}\rvert \le \varphi/2$. It is then detected with probability $p_d \sim U(0.7, 1)$ (per
  episode), with position noise $\mathcal N(0, \sigma^2 I)$, $\sigma \sim U(0, 0.05L)$ (per episode), and
  delivered $d_p \in \{1, 2\}$ steps late.
- **Tracks:** a detection stays as a track with a growing age for up to 5 steps after the last detection.
  Its position is frozen.
- **Token (10 numbers):** $[\,\text{position}\ (2);\ \text{type over \{agent, home, r, g, b, invader\}}\ (6);\ q\ (1);\ \text{age}\ (1)\,]$,
  where $q$ = 1 if a perceived agent carries something, and 1 for landmarks.
  - **Plain B (egocentric):** position $= R(-\theta_i)(p_j - p_i)$.
  - **B + `--ego` (used in every B run here):** position $= (\hat p_i + R(\hat\theta_i)\,r_{ij})/L$, in the global
    frame, using the agent's **own** pose.
- **Own token:** 12 numbers (own velocity in its own frame, held one-hot, touched one-hot). With `--ego`,
  6 more: $p_i/L$, $\cos\theta_i$, $\sin\theta_i$, $p_\text{home}/L$, so 18.

`--ego` assumes each robot knows its own pose in a common frame (motion capture or shared localisation). It
never receives another entity's true position.

### 3.4 What each method sees when it acts

| | Own state | Others within range | Outside range | Teammates' information |
|---|---|---|---|---|
| A-QMIX | ✓ | ✓ ($M_i$) | ✗ | ✗ |
| A-QMIX-full | ✓ | ✓ | ✓ ($M^{\ast}$) | (sees them directly) |
| COPA | ✓ | ✓ ($M_i$) | ✗ directly; implicitly through $z_i$ | coach strategy $z_i$, computed from the **full state** every 4 steps |
| DyCon A | ✓ | ✓ ($M_i$) | ✗ | neighbours' $c_l$, $\psi_l$, plan rows $L_l[\cdot]$ (radio, ≤ K hops per step) |
| DyCon B + ego | ✓ (+ own pose) | cone tracks | ✗ | same as DyCon A |

**DyCon locality is enforced.** `DyConAgent.forward_step` refuses any input key outside
`LOCAL_KEYS = {o, e, m, c, alive, links, delay}` (mode A) or `{ob_self, ob_tok, ob_mask, c, alive, links, delay}`
(mode B). `tests/test_dycon_leak.py` perturbs every global key and checks that actions, plans and heads stay
bit-identical.

---

## 4. Shared building blocks

### 4.1 COPA's masked multi-head attention encoder (`copa/modules/attention.py: MHA`)

Used by every agent network (DyCon, A-QMIX, COPA), by COPA's coach and VI network, and by the mixer's
hypernetworks.

**Tokens (mode A).**

$$
x_l = W_a\,[\,o_l;\ c_l - 0.5;\ \mathrm{onehot}(a^{prev}_l)\,]\quad (l = 1..N),\qquad
x_{N+k} = W_e\, e_k\quad (k = 1..8).
$$

**Attention of agent $i$**, with $\tilde x = W_{enc}\,\mathrm{LeakyReLU}(x)$ and $n_h = 4$ heads, each with its
own $W_Q^h, W_K^h, W_V^h \in \mathbb R^{H\times H}$:

$$
\beta^h_{i\cdot} = \frac{\mathrm{softmax}\big(\tilde x_i W_Q^h (\tilde x W_K^h)^\top / \sqrt H\big)\odot M_i}
{\big\lVert \mathrm{softmax}(\cdot)\odot M_i \big\rVert_1},\qquad
\bar x_i = \frac1{n_h}\sum_h \beta^h_{i\cdot}\, \tilde x W_V^h,\qquad
e_i = \mathrm{MLP}_{personal}(\bar x_i)\in\mathbb R^{H}.
$$

Masking then renormalising equals a softmax restricted to the visible tokens. **Invisible tokens get exactly zero
weight**, so $e_i$ depends only on what $i$ sees. A-QMIX-full uses $M^{\ast}$ instead of $M_i$, so every token
counts.

**Mode B (DyCon).** Each agent has its own token set: its own token plus its 14 track tokens, with the own token
always visible. The same MHA then runs over a batch of size $B\cdot N$.

### 4.2 Monotonic mixer (A-QMIX mixer, `copa/modules/mixer.py: Mixer.forward`)

Used, unchanged, by **DyCon, A-QMIX and A-QMIX-full**. COPA uses the same mixing formula but with weights from
its coach (§6).

Four hypernetworks ($W_1, b_1, w_2, b_2$), each an MHA over the **global state** $(o, e, c)$ with mask $M^{\ast}$
followed by an MLP, output one row $\in\mathbb R^{128}$ per agent. With $\mathcal I$ the active agents and
$q_i = Q_i(\tau_i, a_i)$ the chosen agents' values:

$$
W_1[i] = \mathrm{softmax}(\eta^{W_1}_i),\quad
w_2 = \frac1{|\mathcal I|}\sum_{i\in\mathcal I}\mathrm{softmax}(\eta^{w_2}_i),\quad
b_1 = \frac1{|\mathcal I|}\sum_{i\in\mathcal I}\eta^{b_1}_i,\quad
b_2 = \frac1{128\,|\mathcal I|}\sum_{i\in\mathcal I}\mathbf 1^\top\eta^{b_2}_i,
$$

$$
Q_{tot} = w_2^\top\,\mathrm{ELU}\Big(\sum_{i\in\mathcal I} q_i\, W_1[i] + b_1\Big) + b_2 .
$$

The softmax makes $W_1, w_2 \ge 0$, so $\partial Q_{tot}/\partial q_i \ge 0$ (**monotonic**): each agent can act
greedily on its own $Q_i$. The averaging over active agents makes the mixer independent of the team size.

### 4.3 TD learning (`dycon/learner.py: loss_terms`, `copa/modules/q_learner.py: update`)

- **Replay:** windows of $T+1 = 5$ consecutive steps, pushed every 4 steps per environment, FIFO buffer of
  $10^5$ windows.
- **Target:** one-step, from target networks refreshed every 200 updates (no double-Q, no terminal mask; windows
  never cross an episode end):

$$
y_t = r_t + \gamma\, \bar Q_{tot}\big(s_{t+1},\ \{\max_a \bar Q_i(\tau_{i,t+1}, a)\}_i\big),\qquad
\mathcal L_{TD} = \frac1{BT}\sum_{b}\sum_{t=0}^{T-1}\big(Q_{tot}(s_t, \mathbf a_t) - y_t\big)^2 .
$$

- **Optimiser:** RMSprop, lr $3\cdot10^{-4}$, $\alpha = 0.99$, $\epsilon = 10^{-5}$, gradient norm clipped at 10.
  Batch 256 windows (COPA: $256\cdot 8/4 = 512$, its own rule).
- **Exploration:** ε-greedy per agent, exponential with horizon $H_s$ (= total steps, or
  `--freeze-schedules-at`):

$$
\varepsilon(t) = \max\big(0.05,\ 0.05^{\,t/H_s}\big)\qquad(1.0 \to 0.05).
$$

- **Training loop:** 8 parallel environments; about one update per 100 environment steps (72 100 updates in
  7.5M steps). Checkpoint and Val every 100k steps.

### 4.4 The two learners: stock COPA `QLearner` vs DyCon learner (added 2026-12-02)

**Which learner trains what:**
- **Stock COPA `QLearner`** (`copa/modules/q_learner.py`, unmodified, driven by `dycon/baselines.py`): the stock baselines A-QMIX, A-QMIX-full and COPA (`tr_AQMIX*`, `tr_AQF*`, `tr_COPA*`, `+AQMIX_std`, `+COPA_std`).
- **DyCon learner** (`dycon/learner.py`): every DyCon version, and the fair A-QMIX baselines with carried memory (`dycon4/aqmix_comm.py`: `tr_AQ_*`, `tr_AQF_*`, `+AQMIX_memComm`).

**The same in both:**

| What | Value |
|---|---|
| Environment loop, scenarios, joins / leaves, metrics | DyCon's (`dycon/train.py`, `dycon/env/`) |
| Replay | COPA's FIFO buffer, $10^5$ windows of $T+1 = 5$ steps; windows never cross an episode end |
| Target | one-step TD $r_t + \gamma\,\max \bar Q_{tot}(t+1)$, $\gamma = 0.99$, no terminal mask, no double-Q |
| Target networks | refreshed every 200 updates |
| Optimiser | RMSprop, lr $3\cdot10^{-4}$, $\alpha = 0.99$, $\epsilon = 10^{-5}$, gradient norm clipped at 10 |
| Update cadence | one update per 100 environment steps (8 environments), 7.5M steps |
| Exploration | ε-greedy 1.0 → 0.05, exponential over the schedule horizon |
| Mixer | COPA's A-QMIX mixer (hypernetworks on the global state and $M^\ast$) |

**What differs:**

| | Stock `QLearner` | DyCon learner |
|---|---|---|
| **Memory during training** | Every sampled window starts from $h = 0$ (`init_hidden`). `Agent.q` returns the attention feature $e_t$ as the next "hidden state", so the GRU output only feeds the current Q-head: **a one-step memory**. | The carried agent state (GRU $h$, map, plan, ...) at the window start is **stored** in the buffer and **replayed**, so training sees the real episode-long memory. |
| **What is re-run per window step** | The agents (and, for COPA, the coach at the window start and at $T$). | The agent **and all K consensus rounds** with the messages of the window, including delayed ones (the two steps before it are stored). |
| **Batch** | A-QMIX: 256 windows; COPA: $256\cdot 8/4 = 512$ (its own rule, `assumptions.copa_batch_adjustment`). | 256 windows. |
| **Losses** | $\mathcal L_{TD}$; COPA adds its VI term and trains the coach through the TD loss. | $\mathcal L_{TD}$ + the plan losses ($\mathcal L_{acc}$, $\mathcal L_{MI}$, $\mathcal L_{coh}$, v4's $\mathcal L_{job}$, ...); for the fair A-QMIX baselines all of them are off: $\mathcal L = \mathcal L_{TD}$. |
| **Optimisers** | One for agents + mixer; COPA a second one for the coach. | One for everything. |
| **Why both exist** | The stock baselines must stay exactly COPA's code. | Only it can train a carried memory and the consensus. |

**Measured effect on A-QMIX (S5).** The same A-QMIX network, with the memory carried, in the DyCon learner (`tr_AQ_gru`: 109.1 ± 5.1, 5 seeds), against stock A-QMIX in its own learner (`tr_AQMIX1`: 113.8 ± 14.0, 10 seeds):
- the difference is −4.6, p = 0.37 (Welch);
- **the learner changes A-QMIX's result by less than the seed noise**, so comparisons across the two learners are fair at the current precision;
- the stock baselines are still trained in their own learner, as asked ("standard A-QMIX in the standard A-QMIX trainer").

---

## 5. A-QMIX and A-QMIX-full (baselines)

Code: COPA's `Agent` + `QLearner` (method strings `aqmix`, `aqmix+full`), run through `dycon/baselines.py`.

$$
e_i = \mathrm{MHA}(x, M_i)\ \ (\text{A-QMIX})\quad\text{or}\quad \mathrm{MHA}(x, M^{\ast})\ \ (\text{A-QMIX-full}),\qquad
g_i = \mathrm{GRU}(e_i,\ \hat g_i),\qquad
Q_i(\cdot) = \mathrm{MLP}(g_i)\in\mathbb R^{5}.
$$

- **Loss:** $\mathcal L_{TD}$ only (§4.3), with the A-QMIX mixer (§4.2).
- **No communication.** A-QMIX-full has no communication either, but it sees every entity, which makes it an
  **observability oracle**: the upper bound for "same network, perfect information".
- **Memory detail (upstream COPA).** `Agent.q()` returns the attention feature, not the GRU output, as the next
  hidden state. So $\hat g_i = e_{i,t-1}$: the GRU input carries **one step of memory**, and the window unroll in
  training starts from zero. DyCon carries its real GRU state (§7.4). This is a difference between DyCon and
  A-QMIX that is not the consensus (§10.2).
- **Size:** agent 383k parameters, mixer 998k.

---

## 6. COPA (coach-player baseline)

Code: `copa/modules/coach.py`, `q_learner.py`, method string `aqmix+coach+vi`.

**Coach** (sees the full state with $M^{\ast}$, tokens $[o_j; c_j]$ and $e_k$):

$$
h^c_i = \mathrm{MHA}_{coach}(x, M^{\ast})_i,\qquad
\mu_i = W_\mu h^c_i,\quad \log\sigma_i^2 = \mathrm{clip}(W_\sigma h^c_i, -10, 0),\qquad
z_i \sim \mathcal N(\mu_i, \sigma_i^2)\in\mathbb R^{128}.
$$

- **Schedule:** $z$ is recomputed **every 4 steps** and broadcast to all active agents. Training samples $z$;
  evaluation uses $z_i = \mu_i$.
- **Agent:** $Q_i = \mathrm{MLP}([\,g_i;\ z_i\,])$, with $g_i$ as in A-QMIX (local view $M_i$).
- **Mixer:** the mixing formula of §4.2, but the four weight rows are MLPs of the coach features $h^c_i$
  (`Mixer.coach_forward`) instead of the HyperNet MHA.

**VI regulariser.** A posterior $q_\xi(z\mid\tau_i)$, Gaussian, from agent $i$'s own observations and actions over
the window (the first step uses the full mask), must recover the strategy it was given:

$$
\mathcal L_{VI} = -\,\mathbb E_i \sum_{t=0}^{T-2}\log q_{\xi,t}(z_{i,t_0}\mid\tau_{i,0..t}),\qquad
\mathcal L_{COPA} = \mathcal L_{TD} + \lambda_{VI}\,\mathcal L_{VI} - \frac{\lambda_{VI}}{10}\, \mathcal H\big(\mathcal N(\mu, \sigma^2)\big),
\quad \lambda_{VI} = 10^{-3}.
$$

- **Optimisers:** two RMSprop optimisers (agent + mixer; coach + VI), each clipped at 10.
- **Communication (M7):** the coach downlink is $n_t(1 + 128)$ floats every 4 steps, measured at 658 bytes/step
  on S5.
- **Size:** agent 399k, mixer 132k, coach 250k, VI 283k parameters.

COPA is the **centralised-information upper bound**: the coach knows where every resource and the invader are,
and every agent's skills, and it tells each agent what to do every 4 steps.

---

## 7. DyCon (decentralised consensus)

Code: `dycon/modules/agent.py: DyConAgent.forward_step`, `dycon/modules/consensus.py: PlanConsensus`.
One call is one decision step of all agents. Parameters are shared by all agents.

### 7.1 The idea

Each agent $i$ keeps **its own copy** of the whole plan matrix

$$
L_i \in \mathbb R^{N\times m}, \qquad \text{row } j = \text{agent $i$'s belief about agent $j$'s role logits}.
$$

The agents exchange their copies with their radio neighbours for $K = 3$ rounds per step and average them with
learned attention weights. Copies of the **same row** held by different agents converge; different rows stay
different, because each row describes a different agent. Agent $i$ then acts on its own row, the role
distribution $z_i = \mathrm{softmax}(L_i[i]/T_r)$.

This replaces COPA's coach: no agent ever sees the global state.

### 7.2 Step 1: encode and summarise

$$
e_i = \mathrm{MHA}(x, M_i)\ \ (\S 4.1),\qquad \psi_i = W_\psi\, e_i \in \mathbb R^{8}.
$$

$\psi_i$ is a learned 8-number summary of what $i$ observes. It is the only observation content that is ever sent.

With **`--invader-psi`** (OPM runs), $\psi_i$ is extended with an invader report
$r_i = (\text{seen},\ x,\ y,\ \text{age}/10)$:

$$
\psi_i = [\,W_\psi e_i;\ r_i\,]\in\mathbb R^{12}.
$$

- **Mode A:** seen $= M_i[N{+}7]$, $(x, y)$ the invader's position, age 0.
- **Mode B + ego:** taken from the invader track, with its age.
- **Relay:** in each round the agent adopts the freshest report received directly (age + delay/10) if it is
  fresher than its own, so the report travels up to $K$ hops per step.
- **No memory across steps.**

### 7.3 Step 2: messages, channel and bookkeeping

In every round $k$, agent $l$ broadcasts

$$
\mu^{(k)}_l = \big(\, l,\ c_l,\ \psi_l,\ \{L^{(k)}_l[j],\ \mathrm{age}_l[j] : j\in S_l\},\ \mathrm{alive}_l\,\big),
$$

where $S_l$ is the set of rows $l$ currently holds. Agent $i$ receives $\mu^{(k)}_l$ from step $t-d$ iff
$\mathrm{link}^{(k)}[i,l] = 1$ and $l$ was active when sending (`select_inbox`).

At the start of the step (`prepare`):
- the ages of all held rows grow by 1;
- the own row is always held with age 0, and the own $(c_i, \psi_i)$ is cached;
- an agent that just joined, or left, starts from an empty copy.

### 7.4 Step 3: initial plan (`initial_plan`)

For every row $j$ whose $(c_j, \psi_j)$ agent $i$ has received **directly** (cached), the plan mixes the previous
step's result with a fresh learned proposal:

$$
L^{(0)}_i[j] = \alpha\, L^{(K,\,t-1)}_i[j] + (1-\alpha)\, g_\theta\big(e_i,\ c_j,\ \psi_j\big),\qquad \alpha = 0.7 .
$$

Rows known only through relays keep their previous logits. $g_\theta$ is a 2-layer MLP,
$\mathbb R^{128+4+8}\to\mathbb R^{3}$.

### 7.5 Step 4: K consensus rounds (`round`)

**Attention of receiver $i$ over sender $l$** (query from what $i$ sees, key from what $l$ reports; 4 heads,
$d_k = 32$):

$$
s^h_{il} = \frac{(W^h_q e_i)^\top\, W^h_k [c_l; \psi_l]}{\sqrt{d_k}},\qquad
\mathcal M_{ilj} = \mathrm{link}^{(k)}[i,l]\cdot \mathrm{alive}_l \cdot \mathbb 1[j\in S_l],
$$

$$
w_{ilj} = \frac1{n_h}\sum_h \frac{\exp(s^h_{il})\,\mathcal M_{ilj}}{\sum_{l'}\exp(s^h_{il'})\,\mathcal M_{il'j}},\qquad
\bar L_i[j] = \sum_l w_{ilj}\, L^{(k)}_l[j].
$$

The weights are renormalised **per row** over the neighbours that hold row $j$.

**Update of every row $j$ that somebody sent** ($h_{ij} = 1$):

$$
L^{(k+1)}_i[j] = (1-\varepsilon)\, B_i[j] + \varepsilon\, \bar L_i[j],\qquad
B_i[j] =
\begin{cases}
L^{(k)}_i[j] & \text{row already held}\\
0 & \text{new row, heard directly from $j$ (null logits, brief)}\\
\bar L_i[j] & \text{new row, heard only through a relay (weighted average)}
\end{cases}
$$

Rows nobody sent are unchanged. Then the **own row** gets local evidence in every round:

$$
L^{(k+1)}_i[i] \mathrel{+}= \varepsilon_{loc}\, f_{loc}(e_i),\qquad \varepsilon = \varepsilon_{loc} = 0.5 .
$$

**Ages and expiry.**
- A direct message from $j$ resets $\mathrm{age}_i[j] = 0$.
- A relayed copy gives $\mathrm{age}_i[j] = \min(\mathrm{age}_i[j],\ \min_l \mathrm{age}_l[j] + 1)$.
- After the K rounds, a row with $\mathrm{age} > \tau_{exp} = 3$ is dropped (`expire`). This is how a leaver
  disappears.

**Joiner.** A new agent starts its GRU from its neighbours' summaries (`join_hidden`), using the round-0
attention weights:

$$
h^0_i = \phi_w\Big(\sum_l w_{il}\,\psi_l\Big).
$$

**Everything is differentiable.** The TD gradient flows through all K rounds into $W_q, W_k, g_\theta, f_{loc}$,
$W_\psi$ and the encoder, both the receiver's and, through $\psi_l$ and $L_l$, the sender's.

### 7.6 Step 5: plan, role, memory and action

$$
P_i[j] = \mathrm{softmax}\big(L^{(K)}_i[j]\,/\,T_r\big),\qquad z_i = P_i[i]\in\Delta^{m},\qquad
T_r(t) = 1.0 - 0.7\,\min(1, t/H_s),
$$

$$
h_i = \mathrm{GRU}\big(h^{prev}_i,\ [\,e_i;\ \mathrm{onehot}(a^{prev}_i);\ z^{prev}_i\,]\big)\quad(\text{carried across steps}),
$$

$$
Q_i(\cdot) = W_2\,\mathrm{ReLU}\Big(W_1[\,h_i;\ z_i;\ c_i - 0.5\,] + b_1\ \underbrace{+\ W_{ctx}\,\kappa_i}_{\text{q-read-}\psi}\ \underbrace{+\ W_{inv}\,u_i}_{\text{invader-}\psi}\Big) + b_2 .
$$

- **ψ read** (`--q-read-psi`, on in the new training, `dycon/modules/inbox_read.py`). An attention from $h_i$
  over the senders heard this step:
  $\kappa_i = \sum_l \beta_{il}\, W_v[c_l;\psi_l]$, with $\beta$ = masked softmax of
  $(W_q h_i)^\top W_k[c_l;\psi_l]$, 4 heads, $\kappa_i\in\mathbb R^{32}$, and $\kappa_i = 0$ if nobody was heard.
  **This lets a teammate's observation summary reach the action directly**, not only as a change of role.
- **Invader term** (`--invader-psi`): $u_i = [\,\text{seen};\ (x,y) - p_i;\ \text{age}\,]$, with no bias, so an
  agent with no report gets the plain Q-head.
- **Reconnection rule** (default `rule`, execution only, mode A only). If agent $i$ has heard nothing for more
  than 3 steps:
  $Q_i(a) \mathrel{+}= 0.5\,(\max Q_i - \min Q_i)\cos\angle(u_a,\ -p_i)$, i.e. it is steered home.

**Size:** agent 443k (old) / 452k (new) parameters, mixer 998k (the same A-QMIX mixer), role posterior 350k.

### 7.7 Loss (`dycon/learner.py`, `dycon/modules/losses.py`)

The learner re-runs **all K rounds of every step of the window** from the stored state at the window start
(plan copies, ages, caches, $h$, $z^{prev}$) and the stored messages of the 2 previous steps (for the delay).

$$
\boxed{\ \mathcal L = \mathcal L_{TD} + \lambda_a \mathcal L_{acc} + \lambda_m \mathcal L_{MI} + \lambda_c \mathcal L_{coh}
+ \lambda_{bal}\mathcal L_{bal}
+ w(t)\big(\lambda_{div}\mathcal L_{div} + \lambda_{cap}\mathcal L_{cap}\big)\ }
\qquad(+\ \lambda_t \mathcal L_{target},\ \text{diagnostic head only})
$$

| Term | Definition | Weight | Old | New |
|---|---|---|---|---|
| $\mathcal L_{TD}$ | §4.3, with the A-QMIX mixer on the global state | 1 | ✓ | ✓ |
| $\mathcal L_{acc}$ (agreement) | mean over connected pairs $(i,l)\in G_t$ and rows $j$ held by both of $\mathrm{JS}(P_i[j]\,\Vert\,P_l[j])$ | $\lambda_a = 0.01$ | ✓ | ✓ |
| $\mathcal L_{MI}$ (role ↔ behaviour) | $-\log q_\phi(\hat z_i\mid o_{i,t+1..t+4}, a_{i,t+1..t+4}) - \eta_H\,\mathcal H(z_i)$, with $\hat z_i$ = straight-through Gumbel one-hot of $L_i[i]/T_r$; $q_\phi$ = MHA + GRU on $i$'s own window; $\eta_H = 0.1$ | $\lambda_m = 0.001$ | ✓ | ✓ |
| $\mathcal L_{coh}$ (role stability) | mean of $(1-\chi_{i,t})\,\mathrm{KL}(z_{i,t}\Vert z_{i,t-1})$; $\chi = 1$ for 4 steps after a join/leave (**new:** also at the step $i$ picks up or delivers) | $\lambda_c = 0.01$ | ✓ | ✓ (+ reset) |
| $\mathcal L_{bal}$ (team spread) | $-\mathcal H\big(\tfrac1{n}\sum_i z_i\big)$ at the window start | $\lambda_{bal} = 0.01$ | ✓ | ✓ |
| $\mathcal L_{div}$ (complementarity) | $\operatorname{mean}_{i,\,j\neq l}\max(0, \langle R_i[j], R_i[l]\rangle - \tau)$, with $R = \mathrm{onehot}(\arg\max P) - \mathrm{sg}(P) + P$ (straight-through), $\tau = 0$; only at steps with an active invader | $\lambda_{div} = 0.087$ (A) / 0.10 (B) | – | ✓ |
| $\mathcal L_{cap}$ (capacity) | $\operatorname{mean}_i\sum_r \max\big(0,\ \sum_j R_i[j,r] - \lceil 0.5\, n_i\rceil\big)^2$, same gate | $\lambda_{cap} = 0.024$ (A) / 0.029 (B) | – | ✓ |
| $w(t)$ | warm-up $\min(1,\ t/(0.25\cdot\text{total steps}))$ | | – | ✓ |
| $\mathcal L_{target}$ | cross-entropy of a read-only colour head on $\mathrm{sg}([h_i; z_i; c_i])$ | $\lambda_t = 0.01$ | ✓ | ✓ |

$\mathcal L_{MI} + \mathcal L_{bal}$ together form the mutual information
$\mathcal H(\text{role}) - \mathcal H(\text{role}\mid\text{trajectory})$. The invader gate uses the global
mask $M^{\ast}$, inside the loss only (CTDE).

### 7.8 Communication cost (metric M7, `dycon/comm.py: message_bytes`)

$$
\text{M7} = 4\ \text{bytes}\cdot K\cdot \sum_{i\in\mathcal I}\big(1 + d_c + d_\psi + m\,\lvert S_i\rvert\big)\quad(+\ 1\ \text{byte per row for the relayed age}).
$$

With 5 agents each holding 5 rows: $4\cdot 3\cdot 5\cdot(1+4+8+15) = 1680$ B/step. Measured on S5: **1638 B/step**
(+72 B of ages), and 1887 B/step with the invader report. That is 15 messages per step, against COPA's 658 B/step
downlink and A-QMIX's 0.

---

## 8. Old vs new DyCon training

Both use the same agent architecture (§7), the same environment, 7.5M steps, the same schedules and the same
defaults otherwise. `--legacy` (`scripts/dycon_train_old.sh`, `dycon/config.py: apply_legacy`) gives the old
training.

| | **Old** (`--legacy`) | **New** (default since 2026-11-21) |
|---|---|---|
| $\mathcal L_{div}$, $\mathcal L_{cap}$ (sharp, invader-gated, warmed up) | off (not computed) | on, weights calibrated per mode |
| $\mathcal L_{ent}$ | off | off (weight 0) |
| ψ read by the Q-head (`q_read_psi`) | **off** | **on** |
| Coherence reset at pick-up / delivery | off | on |
| Role statistics, gradient ratios, plan guard | not computed | logged |
| $\mathcal L_{TD}, \mathcal L_{acc}, \mathcal L_{MI}, \mathcal L_{coh}, \mathcal L_{bal}, \mathcal L_{target}$, reconnection rule | on | on |
| Speed (6 seeds at once) | ≈ 410 steps/s per seed | ≈ 270 steps/s per seed |

**Variants built on top:**
- **`--invader-psi`** (old + invader in ψ = `scripts/dycon_train_OPM.sh`, "OPM"): §7.2 and §7.6.
- **`--freeze-schedules-at S`**: ε and $T_r$ reach their final values at $S$ and stay there. In the new
  training, the plan-loss warm-up still follows the total steps.

---

## 9. Mode A vs mode B

### 9.1 Differences

| | Mode A | Mode B + ego |
|---|---|---|
| Sensor | disc, radius 0.65 m, 360°, exact, instant | cone 120° × 1.126 m (same area), heading = velocity |
| Noise | none | $p_d \sim U(0.7,1)$, $\sigma\sim U(0, 0.33\ \text{m})$, delay 1–2 steps (per episode) |
| Memory in the input | none (forgotten as soon as out of range) | tracks with an age, up to 5 steps |
| Frame | global | global, through the agent's own pose |
| Consensus and ψ | identical | identical (ψ comparable across agents thanks to ego) |
| Reconnection rule | active | inactive (`D_rally_frac` = 0) |
| Baselines | A-QMIX, A-QMIX-full, COPA | **none** (COPA's encoder is mode A only) |

### 9.2 Mode B results (S5, mean ± std over 3 seeds)

| DyCon variant | Reward | Defence success | Defences won / lost | Resources | Deliveries |
|---|---|---|---|---|---|
| new (`tr_Bego2`) | 124.3 ± 1.5 | 0.546 | 3.27 / 2.56 | 18.57 | 16.72 |
| old (`tr_Bego_old`) | 123.6 ± 3.2 | 0.520 | 3.06 / 2.69 | 18.65 | 16.85 |
| old + invader ψ (`tr_Bego_old2_OPM`) | 121.1 ± 2.4 | 0.532 | 3.10 / 2.61 | 18.66 | 16.81 |

All three are within noise of each other (new vs old p = 0.76; OPM vs old p = 0.33).

### 9.3 Why mode B defends badly

| Failed defences per episode | Unseen | Seen, nobody chased | Seen and chased |
|---|---|---|---|
| Mode A, DyCon new | 0.70 | 0.004 | 1.09 |
| Mode B, DyCon new | **0.09** | 0.012 | **2.46** |

In mode B the invader is almost always sensed: the cone is longer than the disc (0.35 vs 0.2 sim) and sweeps as
the agent moves. But after it is sensed it is caught only 55 % of the time, against 79 % in mode A. The likely
reason is the 1–2 step perception delay. The invader moves 0.05 sim per step, so the reported position lags by
0.05–0.10, which is the size of the catch distance (0.08). On top of that come the frozen track positions and
the heading flips (3.5 % of steps). Mode B compensates with slightly more collection (18.6 vs 18.1 resources), so
its reward ends up level with mode A's.

---

## 10. The role of the consensus (focus)

### 10.1 Information flow

| | Global state at execution | Who decides "who does what" | How a teammate's knowledge reaches me | Bandwidth |
|---|---|---|---|---|
| A-QMIX | ✗ | each agent alone, from its own view | not at all (only if I see the teammate) | 0 |
| A-QMIX-full | ✓ (oracle) | each agent alone, seeing everything | I see it myself | 0 |
| COPA | coach only | the coach, every 4 steps, from the full state | through the coach's $z_i$ | 658 B/step, one-way, perfect radio |
| DyCon | ✗ | **agreed by the team**: K rounds of attention-weighted averaging of plan copies | $\psi_l$ (8 numbers) and plan rows, ≤ K hops/step, lossy, delayed; read by the plan (old) or by the plan and the Q-head (new) | 1638 B/step, two-way, lossy |

The consensus is meant to deliver what COPA's coach delivers, a coordinated assignment, without anyone holding
the global state.

### 10.2 DyCon vs A-QMIX: the controlled comparison

A-QMIX is DyCon's natural reference. Both use the **same encoder** (COPA's MHA with the local mask, identical in
mode A), the **same mixer class** with the global state during training, the same TD target, the same replay
windows, optimiser, batch size, environment, scenarios and seeds. A-QMIX has **no communication**.

But DyCon differs from A-QMIX in more than the consensus:

| Difference | Belongs to the consensus? |
|---|---|
| plan copies, K rounds, $z_i$ in the Q-head; $\mathcal L_{acc}$, $\mathcal L_{MI}$, $\mathcal L_{coh}$, $\mathcal L_{bal}$ (+ $\mathcal L_{div}$, $\mathcal L_{cap}$ in the new training) | yes |
| ψ sent; ψ read by the Q-head (new) | it is communication, but not consensus |
| real GRU state carried across steps and from the stored window start (A-QMIX: one step of memory, §5) | **no** |
| reconnection rule (steer home when isolated) | **no** |
| colour diagnostic head | no (read-only, no effect on the policy) |

So "DyCon − A-QMIX" measures the whole package, not the consensus alone. The clean ablation, DyCon with
`--K 0` (no messages, no rounds; everything else equal), has **not been run yet** (§14.4).

### 10.3 What the S5 numbers say (mode A)

| | A-QMIX | DyCon old | DyCon old + inv. ψ | DyCon new |
|---|---|---|---|---|
| Reward | 115.4 ± 15.2 | 117.7 ± 5.3 | 120.0 ± 10.7 | **126.9 ± 4.3** |
| vs A-QMIX (Welch p) | – | +2.3 (0.83) | +4.6 (0.69) | **+11.4 (0.32)** |
| Resources collected | 16.32 | 16.86 | 15.85 | **18.11** |
| Mean skill per pick-up | 0.564 | 0.560 | **0.600** | 0.554 |
| Deliveries | 14.82 | 15.20 | 14.43 | **16.43** |
| Defences won / lost | 4.09 / 1.96 | 4.03 / 2.00 | 4.34 / 1.74 | 4.31 / 1.79 |
| Defence success | 0.664 | 0.657 | 0.702 | 0.695 |
| Breaches never seen | 0.85 | 0.88 | 0.66 | 0.70 |
| Success once seen | 0.775 | 0.771 | 0.790 | 0.788 |
| Seed std of reward | **15.2** | 5.3 | 10.7 | **4.3** |

**Reading it.**
- **Where the new training gains over A-QMIX:** mostly **throughput**. It collects +1.8 resources and makes
  +1.6 deliveries per episode, at the same skill per pick-up, so it is more efficient, not more selective. On
  top of that come fewer unseen breaches (−0.15) and slightly more catches.
- **What the old training changes:** almost nothing on average.
- **What the invader-in-ψ changes:** it raises the skill per pick-up and the defence (one seed, §12.3) but
  collects less.
- **Once an invader is seen, all four catch it equally well** (0.77–0.79). The consensus does not make the
  chase better; the differences come from what happens before.
- **Stability:** every DyCon variant has 1.4–3.5× less seed spread than A-QMIX.

### 10.4 The key observation: in the new training the role plan is uniform

Mean over the last 1M training steps (`metrics.csv`) and over S5:

| | Role entropy $\mathcal H(z_i)$ (max ln 3 = 1.099) | Plan entropy / ln 3 | Team role entropy | $\mathcal L_{acc}$ (JS) | M3 conflicts (S5) | Role spread (Val) |
|---|---|---|---|---|---|---|
| DyCon old A | **0.075** | – | 0.575 | 0.065 | 0.126 | 0.56 |
| DyCon old + ψ A | 0.070 | – | 0.551 | 0.057 | 0.093 | 0.53 |
| DyCon new A | **1.09** | **0.996** | 1.10 | 0.0006 | 0.046 | 0.26 |
| DyCon new + ψ, frozen at 5M, A | 1.08 | 0.993 | 1.09 | 0.001 | – | 0.34 |
| DyCon new B + ego | 1.10 | 1.00 | 1.10 | ≈ 0 | 0.019 | 0.11 |
| DyCon old B + ego | 0.176 | – | 0.888 | 0.038 | 0.116 | 0.82 |

Per seed and over time, in 1.5M-step bins, the role entropy is:
- **new A, B and new + ψ:** 1.10 in every bin and every seed (best case 1.05, seed 1003 of new + ψ);
- **old:** 1.0 → 0.4 → 0.2 → 0.1 → 0.07.

**What this means.**
1. **In the new training, $z_i \approx (\tfrac13,\tfrac13,\tfrac13)$ for every agent at every step.** The role
   input of the Q-head is a constant, $\mathcal L_{acc}$ is trivially 0 because uniform copies always agree,
   $\mathcal L_{MI}$ sits at its trivial value ($\ln 3 - 0.1\ln 3 = 0.989$, logged 0.989), and $\mathcal L_{bal}$ is
   at its minimum ($-\ln 3$). **The plan consensus runs but carries no information.**
2. **Yet the new training is the best DyCon in mode A** (+9.2 over old, p = 0.085). Its gain must come from what
   still flows: **ψ through the Q-head read** (a teammate's 8-number summary reaches the action), plus the other
   new pieces (coherence reset, the plan losses' gradient on the shared encoder through $g_\theta$ and $f_{loc}$).
   These are not separated yet (§14.4).
3. **In the old training the plans are sharp, but the roles are similar across the team** (team entropy 0.58 of
   1.10, M3 conflicts 13 %), and the result equals A-QMIX. A sharp but uncoordinated role is a per-agent mode
   switch, not a division of labour.
4. **Possible reasons for the collapse** (hypotheses, not tested):
   - several terms are minimised by uniform rows: $\mathcal L_{bal}$ (maximal team entropy), the $-\eta_H \mathcal H$
     part of $\mathcal L_{MI}$, and $\mathcal L_{acc}$ (agreement is free);
   - the sharp $\mathcal L_{div}$ / $\mathcal L_{cap}$ have per-unit gradients 280–6700 × that of $\mathcal L_{TD}$ on
     the plan head (calibration notes in `dycon.yaml`), so they dominate any TD signal there, and their
     straight-through gradient around a uniform row has no preferred direction;
   - with the ψ read, the Q-head has a direct channel for teammate information, so the TD loss no longer needs the
     plan.

**Conclusion so far: no run yet shows a benefit from role agreement itself.** The benefit DyCon shows over
A-QMIX in the new training is consistent with **communicating observation summaries (ψ)**. The consensus
machinery is what carries ψ (in the messages and in the attention keys), but its output, the plan, is unused.

### 10.5 What separates DyCon from COPA / A-QMIX-full

Reward decomposition on S5 (pick-up reward = reward − deliveries − 4·(caught − breached)):

| | Reward | Pick-up reward | Resources | **Skill / pick-up** | Defence net | **Unseen breaches** | Success once seen |
|---|---|---|---|---|---|---|---|
| COPA | 168.2 | 130.0 | 19.95 | **0.651** | +20.3 | **0.17** | **0.907** |
| A-QMIX-full | 154.4 | 124.1 | 19.72 | **0.629** | +12.7 | **0.00** | 0.750 |
| DyCon new | 126.9 | 100.3 | 18.11 | 0.554 | +10.1 | 0.70 | 0.788 |
| A-QMIX | 115.4 | 92.1 | 16.32 | 0.564 | +8.5 | 0.85 | 0.775 |

The gap DyCon → COPA (+41, p = 0.044) breaks down as:
- **choosing the right colour, about +18.** With the same number of pick-ups, a mean skill of 0.65 instead of
  0.55 is worth +1 point per pick-up. The global methods see every resource and every skill, so they send each
  robot to the colour it is good at. A local agent picks what is nearby.
- **more pick-ups, about +12** (19.9 vs 18.1, at 6.5 points each).
- **deliveries, about +1.5.**
- **defence, about +10.** COPA's coach sees the invader the moment it spawns and sends someone, so only 0.17
  breaches per episode were never seen, against 0.70. A-QMIX-full sees it too (0 unseen) but chases worse
  (0.75 success), because it has no coordinator.

Both levers are **information about things nobody on the team is looking at**: resource positions and colours
far away, and the invader at the edge of the map. DyCon's messages can carry this only if $\psi$ learns to encode
it in 8 numbers. Its coverage is also limited by where the agents are: the invader appears at radius ≈ 1–1.4
while the agents work in the resource ring (0.4–0.95).

---

## 11. Evaluation protocol

| | Val (`val35`) | Test (S3, S4, **S5**, D3→5, D5→3, Dvar) |
|---|---|---|
| Purpose | choose the checkpoint (`best_val`) | report |
| Episodes | 200 stored | 1000 stored per set |
| Teams | 3–5 fixed | see §2.5 |
| Characteristics | training values | unseen test ranges |
| When | every 100k steps, background process | once, after training |
| Policy | greedy (ε = 0), $T_r = 0.3$, COPA with $z = \mu$ | same |

- **Metrics** (`docs/eval_metrics.md`):
  - reward M1;
  - defences succeeded / failed;
  - defence success rate (per episode; pooled also stored);
  - resources collected; deliveries;
  - the failed-defence split (unseen / seen but not chased / seen and chased) and the success rate once seen.
- **Per-seed statistics:** mean, std, standard error (≈ 1 reward point with 1000 episodes), median, min, max,
  and a 95 % bootstrap CI (10 000 resamples, seed 0).
- **Over seeds:** mean ± std (ddof 1) of the per-seed means. Seed-to-seed variation (std 4–18) is far larger than
  the per-seed error (≈ 1), so **the number of seeds is what limits every comparison**.
- **Val vs S5.** Val has smaller teams (3–5) and the discrete training skills, so its rewards are lower (≈ 100
  vs ≈ 125). The rankings also differ. For example, old + ψ in mode A is the best on Val (115.7 at the end) but
  third on S5 (120.0, behind new 126.9). Only S5 should be reported.
- Only S5 has been evaluated so far. The dynamic sets (D3→5, D5→3, Dvar), where team changes test the join /
  leave protocol, have not been run on the current models.

---

## 12. Current results

### 12.1 S5, mode A (best-on-Val checkpoint, 3 seeds: 1001 / 1003 / 1005)

| Run | Method | Reward per seed | Mean ± std | Defence success | Resources | Deliveries |
|---|---|---|---|---|---|---|
| `tr_COPA1` | COPA | 164.3 / 153.6 / 186.7 | **168.2 ± 16.9** | 0.882 | 19.95 | 17.96 |
| `tr_AQF1` | A-QMIX-full | 172.5 / 154.4 / 136.5 | 154.4 ± 18.0 | 0.750 | 19.72 | 17.67 |
| `tr_A2` | DyCon new | 123.3 / 131.7 / 125.6 | 126.9 ± 4.3 | 0.695 | 18.11 | 16.43 |
| `tr_A_old2_OPM` | DyCon old + inv. ψ | 112.5 / 132.3 / 115.4 | 120.0 ± 10.7 | 0.702 | 15.85 | 14.43 |
| `tr_A_old1` | DyCon old | 115.7 / 123.7 / 113.7 | 117.7 ± 5.3 | 0.657 | 16.86 | 15.20 |
| `tr_AQMIX1` | A-QMIX | 129.4 / 117.6 / 99.2 | 115.4 ± 15.2 | 0.664 | 16.32 | 14.82 |

Significance (Welch, 3 vs 3 seeds):

| Comparison | Difference | p |
|---|---|---|
| A-QMIX-full − A-QMIX (value of full observation) | +39.0 | 0.047 |
| COPA − DyCon new | +41.4 | 0.044 |
| A-QMIX-full − DyCon new | +27.6 | 0.11 |
| DyCon new − DyCon old | +9.2 | 0.085 |
| DyCon new − A-QMIX | +11.4 | 0.32 |
| DyCon old + ψ − DyCon old | +2.3 | 0.76 |

### 12.2 Val curves (mean over seeds; ±300k window around each point)

| Run | 1M | 2.5M | 5M | 6M | 7M | 7.5M | Best per seed |
|---|---|---|---|---|---|---|---|
| COPA | 50.0 | 106.5 | 145.0 | 151.8 | 155.1 | 155.9 | 162 / 147 / 173 |
| A-QMIX-full | 5.5 | 59.3 | 121.3 | 130.4 | 134.5 | 137.3 | 160 / 142 / 126 |
| A-QMIX | 27.0 | 65.7 | 85.4 | 86.5 | 92.6 | 94.4 | 118 / 98 / 82 |
| DyCon new A | 38.3 | 75.5 | 96.7 | 100.4 | 105.1 | 106.2 | 104 / 115 / 107 |
| DyCon old A | 29.3 | 65.7 | 88.9 | 94.0 | 98.6 | 98.6 | 99 / 114 / 99 |
| DyCon old + ψ A | 30.5 | 70.2 | 94.7 | 105.5 | 113.7 | 115.7 | 95 / 139 / 121 |
| DyCon new + ψ, frozen 5M, A | 37.0 | 80.2 | 100.6 | 104.8 | 109.4 | 111.1 | 106 / 138 / 103 |
| DyCon old, frozen 5M, A (running) | 39.7 | 72.9 | – | – | – | – | at 3.1M |
| DyCon new B | 8.9 | 81.5 | 99.7 | 101.9 | 103.1 | 105.2 | 108 / 107 / 111 |
| DyCon old B | 5.0 | 77.5 | 100.0 | 100.9 | 102.2 | 103.8 | 110 / 103 / 107 |
| DyCon old + ψ B | 11.3 | 66.3 | 93.6 | 96.8 | 99.0 | 99.5 | 106 / 102 / 104 |
| DyCon new + ψ, frozen 5M, B (seed 1005 running) | 10.2 | 72.6 | 97.7 | 99.5 | 99.8 | 100.8 | 107 / 103 / (106) |

**Observations.**
- Most runs are still rising at 7.5M. Old + ψ (A) gains the most after 5M (+21).
- DyCon learns fastest early among the decentralised methods. At 1M it is far ahead of A-QMIX-full (38 vs 5.5),
  and at 2.5M it is still ahead of A-QMIX (75.5 vs 65.7) and A-QMIX-full (59.3). A-QMIX-full overtakes it
  before 5M.
- In mode B, every variant is ≈ 100–105 from 5M on.
- The best seed in mode A is 1003 for every DyCon variant (but not for COPA).

### 12.3 The seed-1003 effect in old + invader ψ

| Seed | Reward | Defence success | Won / lost | Unseen breaches | Success once seen | Resources |
|---|---|---|---|---|---|---|
| 1001 | 112.5 | 0.640 | 3.89 / 2.08 | 0.87 | 0.753 | 16.54 |
| **1003** | **132.3** | **0.800** | **5.13 / 1.21** | **0.38** | **0.853** | 15.77 |
| 1005 | 115.4 | 0.666 | 4.00 / 1.92 | 0.74 | 0.763 | 15.25 |

- Seed 1003 learned a **defending team**. It lost 30–40 % fewer invaders than any other DyCon model (1.21 per
  episode against 1.76–2.08), and its
  unseen breaches halved, which means agents positioned themselves to spot the invader. It gave up about one
  delivery per episode to do this.
- The other two seeds behave like the old training.
- All three seeds weight the invader input strongly: the norms of the Q-head's invader columns are 3–4, against
  a mean input column norm of 1.2–1.6. So the difference is in the strategy found, not in whether the input is
  used.
- The defending strategy requires several agents to move together. It appears in only one of three seeds, so its
  discovery is the bottleneck.
- Seed 1003 is the best seed of every DyCon variant (not of COPA). So part of the effect is the seed itself
  (initialisation and training-scenario stream).

### 12.4 Frozen schedules (ε and $T_r$ end at 5M, total 7.5M)

- **New + ψ (`tr_A_f5Mpsi`, mode A):**
  - Val at 7.5M: 111.1 (seeds 105.9 / 137.5 / 102.8 best), against 106.2 for `tr_A2`.
  - It changes two things at once (freeze + invader ψ), and the gain is carried by seed 1003 alone.
  - The plan stays uniform (§10.4).
  - Not evaluated on S5 yet.
- **New + ψ, mode B (`tr_Bego_f5Mpsi`):** 100.8 at 7.5M against 105.2. Seed 1005 is still training.
- **Old, mode A (`tr_A_old_f5M`):** at 3.1M. Val at 2.5M is 72.9, against 65.7 for the unfrozen old run, as
  expected with lower ε earlier. Its decisive phase (5M → 7.5M at final ε) is still to come.

---

## 13. Training cost

**Hardware:** one RTX 5090 (32 GB), 20 CPU threads, 62 GB RAM + 1 GB swap. All seeds of a launch train in
parallel on the GPU under NVIDIA MPS.

| Run (seeds running at the same time) | Steps/s per seed | Time for 7.5M |
|---|---|---|
| COPA (3) | 865 | 2.4 h |
| A-QMIX + A-QMIX-full (6) | 512 | 4.1 h |
| DyCon old A + B (6) | 400–415 | 5.0–5.2 h |
| DyCon old + ψ A + B (6, then 5) | 294–300 | 6.9–7.1 h |
| DyCon new A + B (6) | 268–275 | 7.6–7.8 h |
| DyCon new + ψ frozen, A + B (5) | 397–410 | 5.1–5.3 h |
| DyCon old frozen A + 1 B seed (4) | 482–499 | ≈ 4.3 h (projected) |
| DyCon old + ψ B, 1 seed alone (1) | 564 | 3.7 h |

- **Throughput depends on how many runs share the machine.** Running alone is about 1.9× faster per seed than
  running with 5 others, but the total throughput is higher with more seeds.
- **DyCon is slower than A-QMIX at equal load (6 seeds): 1.25× for the old training, 1.9× for the new.** Every
  update re-runs the K consensus rounds over a 5-step window, and the new training adds the plan losses and
  statistics.
- **RAM:** about 10 GB per DyCon seed (trainer 6.9 GB in A, 8.5 GB in B, plus environment and Val workers).
  **At most 5 DyCon seeds fit at once.** With 6, one seed was killed by the kernel (OOM) on 2026-11-23. A DyCon
  replay window is ≈ 20 kB, so the full buffer ($10^5$ windows) is ≈ 2 GB in mode A.
- **Evaluation (S5, 1000 episodes per seed, all seeds in parallel):** 100 s for the baselines, 160–270 s for
  DyCon.
- **Parameters:**

  | | Agent | Mixer | Other |
  |---|---|---|---|
  | DyCon | 443–453k | 998k | posterior 350k |
  | A-QMIX / A-QMIX-full | 383k | 998k | – |
  | COPA | 399k | 132k | coach 250k, VI 283k |

---

## 14. Investigation leads

### 14.1 More seeds

The seed-to-seed std dominates every comparison. Seeds needed per arm for 80 % power at α = 0.05 (two-sided,
normal approximation):

| Comparison | Std (a, b) | Difference to detect | Seeds per arm |
|---|---|---|---|
| DyCon new vs A-QMIX | 4.3, 15.2 | 11.4 | **16** |
| DyCon new vs old | 4.3, 5.3 | 9.2 | 5 |
| old + ψ vs old | 10.7, 5.3 | 10 | 12 |
| two DyCon variants | 5, 5 | 5 | 16 |

- **Plan:** add seeds 1007 and 1009 to the method of interest first. That brings DyCon new vs old to the 5
  needed.
- **A-QMIX is the expensive arm** (std 15). Its runs are cheap (4 h for 6 seeds), so add A-QMIX seeds in
  parallel.
- **Command:** `bash scripts/dycon_train.sh --tag <TAG> --seeds 1007 1009` (add `--methods aqmix` for the
  baseline).
- **Memory:** stay at 5 seeds at a time.

### 14.2 Frozen schedules (`--freeze-schedules-at 5000000`)

- **Hypothesis.** With the schedules stretched to 7.5M, the network never trains at its final settings (ε = 0.05,
  $T_r = 0.3$) before the end. Freezing at 5M gives it 2.5M steps there. The run that grows most after 5M (old + ψ,
  +21) should gain most.
- **Status.**
  - New + ψ frozen: Val +5 over new, but confounded and carried by one seed.
  - Old frozen: running.
- **Next.**
  1. Evaluate `tr_A_f5Mpsi` and, when done, `tr_A_old_f5M` on S5.
  2. Run **new frozen without ψ** to separate the two changes.
- **Decision rule:** keep the freeze if it beats the unfrozen run of the same method on S5 by more than the seed
  noise (≈ 10 with 3 seeds). It keeps the same 7.5M budget as the baselines, so no baseline rerun is needed.

### 14.3 Larger observation area

- **Evidence.** Full observation is the single largest effect measured: A-QMIX-full − A-QMIX = +39 (p = 0.047).
  It works through skill-matched pick-ups and zero unseen breaches (§10.5).
- **Hypothesis.** A larger $\rho_o$ helps every method. For DyCon it can go either way relative to A-QMIX: there
  is less to share, but ψ summarises a richer view.
- **Commands** (same value for every method, which A-QMIX-full ignores):

  ```bash
  bash scripts/dycon_train.sh --tag A_r015 --obs-radius 0.15                  # DyCon, 0.98 m
  bash scripts/dycon_train.sh --tag AQ_r015 --obs-radius 0.15 --methods aqmix  # baseline, same radius
  ```

  In mode B the cone follows `--cone-range <m>`, not `--obs-radius`.
- **Decision rule.** The interesting quantity is the **DyCon − A-QMIX gap as a function of $\rho_o$**. If it
  grows, communication is more valuable with richer local views. If it shrinks, DyCon mainly compensates for
  blindness.

### 14.4 Isolating the consensus (new, recommended first)

The data cannot yet attribute DyCon's gain (§10.2, §10.4). Three ablations, each cheap (one config flag) and
3–5 seeds:

| Ablation | Command | What it isolates |
|---|---|---|
| **No communication** | `dycon_train.sh --tag A_K0 --K 0` | DyCon's own architecture (carried GRU, losses, reconnection) without any message: compared with A-QMIX it gives the non-communication part; compared with DyCon new, the value of communication |
| **No ψ read** | `dycon_train.sh --tag A_noread --no-q-read-psi` | whether the new training's gain is the ψ read (a plan-free channel) |
| **No plan losses** | `dycon_train.sh --tag A_noplan --lambda-div 0 --lambda-cap 0` | whether $\mathcal L_{div}$ / $\mathcal L_{cap}$ cause the uniform plans |

**Monitor `role_entropy` / `plan_entropy_frac` in every run.** A DyCon whose plan stays at ln 3 is not using the
consensus, whatever its reward.

### 14.5 Invader information in ψ

- **Mode A:** one seed in three learned a clearly better defending strategy (§12.3).
- **Mode B:** no gain, because the bottleneck there is catching, not knowing (§9.3).
- **Next.**
  - Combine with the frozen schedule and more seeds, to measure how often the defending strategy appears.
  - In mode B, address the stale position, e.g. by predicting the invader's position $d_p$ steps ahead from its
    known straight path to home. This is not implemented.

---

## 15. Twelve-seed results and the validity of the claims (2026-12-07)

**Protocol:** S5 test set (5 agents, 1 invader), 1000 fixed scenarios per seed, greedy policy, best-on-Val checkpoint per seed; mean ± std over the seed means; Welch's t-test against `+v4A_std`.

**Runs:** the `+` runs (`chain_seeds12.sh`) each have 12 seeds: the original seeds were copied (same code; the DyCon4 learner is not bitwise deterministic on the GPU, the stock code is), and the new seeds are 1011–1023. The 2 seeds farthest from the median were then removed per run (`dycon4/outliers.py`, rule fixed before training).

**All 12 seeds (main result):**

| Rank | Run | What | Reward | vs `+v4A_std` |
|---|---|---|---|---|
| 1 | `+COPA_std` | COPA (omniscient coach) | 164.9 ± 14.6 | +30.8 (p < 0.001) |
| 2 | `+v4A_obs02` | v4, radius 0.2 L | 154.8 ± 3.2 | +20.7 (p < 0.001) |
| 3 | `+v4A_std` | v4, radius 0.1 L | 134.1 ± 14.7 | — |
| 4 | `+v4A_noCons` | v4 without consensus (ε = 0) | 130.0 ± 11.2 | −4.1 (p = 0.45) |
| 5 | `+AQMIX_memComm` | A-QMIX + memory + map + radio | 125.3 ± 6.7 | −8.8 (p = 0.079) |
| 6 | `+AQMIX_std` | A-QMIX | 113.0 ± 13.0 | −21.1 (p = 0.001) |

**2 outliers removed (sensitivity check):**

| Rank | Run | Reward | vs `+v4A_std` |
|---|---|---|---|
| 1 | `+COPA_std` | 169.4 ± 10.7 | +31.1 (p < 0.001) |
| 2 | `+v4A_obs02` | 155.7 ± 2.6 | +17.5 (p = 0.001) |
| 3 | `+v4A_std` | 138.3 ± 12.0 | — |
| 4 | `+AQMIX_memComm` | 127.5 ± 4.7 | −10.8 (p = 0.022) |
| 5 | `+v4A_noCons` | 126.2 ± 7.6 | −12.1 (p = 0.017) |
| 6 | `+AQMIX_std` | 108.3 ± 7.0 | −30.0 (p < 0.001) |

**Validity of the claims:**

| Claim | Verdict |
|---|---|
| A wider view (0.2 L) helps v4 (and makes training consistent: ± 3 against ± 15) | **solid** |
| v4 beats A-QMIX | **solid** |
| COPA beats v4 | **solid** (COPA's coach sees the whole state) |
| v4's plan layer beats the same information without it | **borderline**: significant only after the trimming |
| Consensus itself helps | **not established**: the trimming removed v4's two worst seeds and the no-consensus run's two best; on all seeds the difference is −4.1 (p = 0.45) |

**Reading:** perception is the main lever; consensus adds a small, unproven gain on reward, and a small gain on defence (caught 4.6 against 4.2, breaches 1.5 against 1.8). The 3–5-seed ablations of §12 and §14 remain hints.

**Running (`dycon4/scripts/chain_v4abl.sh`, started 2026-12-07):**
- `+v4B_std`: 12-seed mode B + ego;
- deployment-memory ablation: GRU reset every 73 and every 37 steps (60 s = 600 steps > 100; the map is not reset);
- consensus timing: K = 3 rounds every 4 steps, or only when someone observes something new;
- 6 seeds each for the ablations, 1 outlier removed. Tables: `results_v4/v4abl_compare_S5.txt`.

## 16. DyCon v5: no task-specific job rules (implemented 2026-12-07, trained 2026-12-10)

### 16.1 How v5 differs from v4

v4's job layer is hand-coded for this task. v5 (`dycon5/`) replaces **exactly** that layer and keeps everything else:
- the encoder;
- the rule-based map and ψ (46);
- the consensus (warm start α = 0.7, K = 3 rounds of attention averaging);
- the GRU, and the Q-head on `[h; z; τ]`;
- `L_job`, job exploration, and the timing and memory switches.

| Piece | v4 | v5 entity-based (EB) | v5 fully latent (FL) |
|---|---|---|---|
| Job set (plan columns) | 5 named jobs: harvest R / G / B, intercept, scout | m = 8: "serve map slot k" (home included) | m = 5 unnamed jobs |
| Availability $a_{ijt}$ | per-job rules (a present resource of colour t, invader known, ...) | slot k known and present in i's map | always 1 |
| Proposal features $f_{ijt}$ | 12 hand-built per job | 15 generic: $\lVert p_j-x_k\rVert$, age, present, slot one-hot (8), j's held item (4) | job one-hot (m), j's held item (4), j's position (2) |
| Decoding job → target | `decode_targets`: **greedy nearest-pair matching** among the agents agreed on the same harvest colour; intercept = invader 1 step ahead; scout = evenly spaced ring points | target = the chosen slot's position $x_k$ in i's map | pointer $s_{itk} = W_q[e_i; \mathrm{emb}_t]\cdot W_k[\text{entry}_k]/\sqrt d$, hard argmax (straight-through in training) |
| Coupling of the agents' targets | yes (matching on the agreed plan copy) | none | none |

Unchanged in all three:
- the plan $P_i[j]=\mathrm{softmax}\big((L_i[j]-\infty(1-a_{ij}))/T_r\big)$ with $z_i=P_i[i]$;
- the target features $\tau_i=[x^\star-p_i,\ \lVert x^\star-p_i\rVert,\ \text{known},\ \text{age}/10]$;
- $Q_i(a)=\mathrm{MLP}([h_i;z_i;\tau_i])$;
- the loss $L=L_{TD}+0.01L_{acc}+0.001L_{MI}+0.01L_{coh}+0.1L_{job}$ ($+0.01L_{target}$, diagnostic), with
  $L_{job}=\mathrm{CE}\big(P_i[i],\ \mathrm{softmax}_t\max_a Q_i([h;z;\tau_t])\big)$.

### 16.2 Results (S5, best_val; Welch against `+v4A_std`)

| Run | Seeds | All seeds | Outliers removed | vs v4 (all seeds) |
|---|---|---|---|---|
| `+v5A_fl` (FL) | 12 | 140.2 ± 15.4 | 145.1 ± 11.1 | +6.1 (p = 0.33) |
| `tr_A_v5_eb` (EB) | 6 | 135.1 ± 10.3 | 137.9 | +1.0 (p = 0.87) |
| `+v4A_std` (v4) | 12 | 134.1 ± 14.7 | 138.3 ± 12.0 | — |

v5 matches v4 without the task-specific job layer. No difference is significant; with 6 against 12 seeds only gaps of about 17 points are detectable at 80 % power.

### 16.3 Plan knockouts at test time (`r_evals/plan_knockout_20261210/`; paired over the same 6 checkpoints)

| Knockout | v5 FL | v4 |
|---|---|---|
| τ = 0 | −3.6 (p = 0.03) | −4.9 (p = 0.03) |
| z uniform | −2.5 (p = 0.02) | −0.1 (p = 0.70) |
| both | −6.5 (p = 0.004) | −5.2 (p = 0.04) |

The trained policies keep about 95 % of their reward without the plan channel, so most of the reward sits in the encoder + GRU core.

### 16.4 Homogeneous targets (open problem 3; `r_evals/plan_homogeneity_20261210/`)

Greedy replays, first 10 S5 scenarios, every seed. Pairs of **non-carrying** agents heading to the same target:
- v4 0.18 and `obs02` 0.17;
- **v5 FL 0.62 and v5 EB 0.53** (Welch on per-seed fractions: p < 1e-4).

Job labels are shared about equally often in all four runs (0.47–0.53 of pairs). v4's complementarity therefore comes from the hand-coded matching in `decode_targets`, not from the consensus.

**The problem is kept open on purpose (user, 2026-12-11):** it shows that an explicit job allocation (as in v4) is needed. A learned assignment decoder was proposed and rejected as too close to UMBRA.

## 17. Is the plan needed as an input? `tr_A_v4_noplanQ` (2026-12-10)

**The arm** (`dycon4/agent_noplan.py`, `v4.plan_to_q: false`):
- $Q=\mathrm{MLP}(h)$ and GRU input $[e;a_{prev}]$;
- the own map enters the encoder as 8 tokens;
- $c$ is in the encoder and $L_{job}$ is off;
- the plan is still computed and trained by $L_{acc}, L_{MI}, L_{coh}$.

The plan collapsed to "scout" within 0.4M steps (entropy 0.007).

| Run | Seeds | All seeds | Outliers removed | Delivered |
|---|---|---|---|---|
| `+v4A_std` | 12 | 134.1 | 138.3 | 18.6 |
| `+AQMIX_memComm` | 12 | 125.3 | 127.5 | 15.4 |
| `tr_A_v4_noplanQ` | 6 | 114.7 ± 21.4 | 122.5 | 14.1 |
| `+AQMIX_std` | 12 | 113.0 | 108.3 | 14.5 |

- **Against v4:** −19.4 (p = 0.08) on all seeds, −15.7 (p = 0.03) with outliers removed, −28.6 (p = 0.02) on the same 6 seeds.
- **Reading:** without a working plan v4 falls to the level of the A-QMIX memory baselines; the loss is in deliveries. Knocking the plan out of a *trained* v4 costs only about 5 %, so the plan matters mainly **during training**.
- **Open (problem 1):** this arm cannot tell whether the gain comes from the agents *seeing* the targets while they learn, or from the training signal (`L_job`). Its plan collapsed.

## 18. Problem 1 arm: auxiliary plan-aware critic `tr_A_v4_auxQ` (2026-12-11, training)

`dycon4/agent_auxq.py`, `v4.aux_q: true`. The agent **acts exactly like noplanQ**, and adds two things:
- $q^{aux}_i=\mathrm{MLP}([h_i;z_i;\tau_i])$ (v4's Q-head), trained by TD through its **own** COPA mixer $\big(\mathrm{Mix}^{aux}(q^{aux}_{1..n}[a])$ against $r+\gamma\,\mathrm{Mix}^{aux\prime}(\max_a q^{aux\prime})\big)$, and never used for acting;
- v4's $L_{job}$ computed on $q^{aux}$ (λ = 0.1).

$L = L_{TD}+L^{aux}_{TD}+0.1L_{job}+$ v4's plan losses. The auxiliary gradient reaches the shared encoder and GRU.

**Reading the result:**
- auxQ ≈ v4: the training signal alone restores the gain;
- auxQ ≈ noplanQ (114.7): the agents must see the targets as input while they learn.

6 seeds, `dycon4/scripts/chain_auxq.sh` → `results_v4/auxq_compare_S5.txt`.

## 19. DyCon_Mag1: MAGNET implemented (`dycon_mag1/`, 2026-12-11)

**Design:** `docs/MAGNET_IMPLEMENTATION.md`. This is the main arm only; the M0 scripted gate and the ablation arms are deferred. The package is a patch layer over `dycon5` (v5 EB claim matrix); no other package is edited. Per step and agent $i$:

1. **Importance copies:** $u_i[e]$ is carried. The proposal is $f_u(\phi_{ie})=1+\tanh(\mathrm{MLP})$, the warm start $0.7u_{prev}+0.3f_u$, and per round
   $u\leftarrow(1-\varepsilon)u+\varepsilon\sum_l w_{il,e}u_l[e]+\varepsilon_{loc}[e\in\text{view}](f_u-u)$,
   over the senders that hold $e$, with the round's attention weights. $u$ travels in ψ ($d_\psi$ = 46 + 8 = 54).
2. **Field:** $\Phi_i(x)=\sum_e(\text{claim}_{ie}-a_{ie})\,\kappa(\lVert x-p_e\rVert)$, with:
   - $\kappa(d)=\tfrac12[(1+(d/0.05)^2)^{-1/2}+(1+(d/0.3)^2)^{-1/2}]$;
   - $a_{ie}=(\text{prior}_{ie}+15\tanh f_A)\,u_{ie}$, where the prior is $10\,\text{skill}+1$ for a resource with free hands, 1 for home when carrying, and 4 for the invader;
   - $\text{claim}_{ie}=\eta\sum_{j\neq i}\varrho_{ij}P_i[j,e]$ and $\varrho_{ij}=\sigma(f_\varrho(c_i,c_j,p_j-p_i,\text{age}))$.
3. **Own claim row from the field**, after every round: $L_i[i,e]=-\Phi_i(p_e)/\tau_f$.
4. **Readout:** $Q_i(a)=-\beta[\Phi_i(\tilde p(a))-\Phi_i(\tilde p(0))]+\rho([h;\Delta\Phi;c;\text{hold};t_{breach}])_a$, with the look-ahead $\tilde p=p+vt+\tfrac12a_{max}t^2u_a$ ($t$ = 1 step, $a_{max}=5\cdot$speed). Q reads no message.
5. **Losses:** $L=L_{TD}+0.01L_{acc}+0.01L_{res}+0.1L_{int}$. $L_{int}$ is the CE of the own row against the slot reached 12 steps later; replay windows are pushed 8 steps late to label them.

**Deviations from the design:**
- the intent horizon is 12 steps (the delay must be a multiple of the window);
- `L_job` is off and job exploration is off;
- the consensus-timing switches are refused.

**Tests:** 11 tests pass (`dycon_mag1/tests`): the kernel and an isolated well, the descent direction, gradcheck, the skip prior, the factory and flags-off identity (v5 unchanged), the own row, importance with ε = 0, Q depending on teammates only through Φ, gradients reaching every part, message bytes, speed, delayed-window labels, and a CPU smoke training.

## 20. DyCon_Umbra1: UMBRA-lite V0 implemented (2026-12-11) — FAILED BADLY, code and results deleted

**Status: failed badly.** S5 23.5 ± 10.3 against v4's 134.1 (6 seeds, p < 0.0001); validation peaked at 8–28 around 0.2–0.6 M steps, then fell to between −10 and 0 by 7.5 M. Aborted (user, 2026-12-15); `dycon_umbra1/` and `results_umbra1/` deleted (user, 2026-12-16). The code is still in git history (commit `87f2a4b`). The full execution record and the numbers are in `docs/UMBRA_IMPLEMENTATION.md` §17.

**Design:** `docs/UMBRA_IMPLEMENTATION.md`. This is variant V0 only; the U0 gate and V1–V5 are deferred. Agents agree on a **price per contested entity** (6 resources + invader) instead of an assignment.

- **Candidates** (12): home (if carrying), the 6 resources (known, present, free hands), the invader's earliest reachable **intercept point** before the breach, and 4 scout anchors on the ring r = 0.7.
- **Prices:**
  - the Price-Student gives $\lambda_i^{(0)}(k)=\mathrm{softplus}(S([\phi_{ik};e_i]))$;
  - K = 3 radio rounds average each slot's price over $i$ and the heard senders holding it, with **equal weights** (the senders' degrees are not in the message, so the design's Metropolis–Hastings weights are replaced);
  - prices travel in ψ ($d_\psi$ = 54); the message carries no plan rows.
- **Utility:** $\tilde u_i(e)=Q_i(e)-\lambda_i(e)$, where $Q_i(e)=\langle W_q[h;c],W_kf(\phi_{ie})\rangle/\sqrt{d}+b(\phi_{ie})$ is an entity pointer over 16 features per candidate.
- **Acting:**
  1. ε-greedy over valid targets;
  2. a **one-round claim protocol** on the last round's links (the higher $\tilde u$ keeps a contested target; the loser takes its best target that no heard claimant holds);
  3. a scripted **navigator** (velocity matching at $v_\infty$ = speed) turns the target into one of the 5 forces.
- **Training:**
  - a hindsight **assignment LP** on the true state of every window start (scipy HiGHS) gives item prices $p^\star$ (duals);
  - the **Price-Teacher** (attention over the global state) is fitted with $L_{dual}=\lVert\lambda_s-p^\star\rVert^2$ and distilled into the student, $L_{distill}=\sum c_i(e)(\lambda_i-\mathrm{sg}\,\lambda_s)^2$;
  - the online unroll uses teacher prices with probability $1-\alpha$, with α going 0 → 1 over the first half of training;
  - the **unchanged COPA mixer** mixes $\tilde u$;
  - the TD target is the target network's $\tilde u$ of the **post-claim** greedy choice (the claim protocol is replayed).
- **Other deviations:** the reconnection rule is off (it steers primitive actions), and the claim round reuses the last consensus round's links instead of an extra (K+1)-th round.
- **Theorem 2, numerical check:** with ε = 0.3 price noise, 7 of 60 synthetic instances end below $W^\star-2\varepsilon\min(N,J)$ with the one-round protocol. This is recorded in `docs/UMBRA_IMPLEMENTATION.md` §17.1; the protocol was not changed.
- **Tests:** 10 tests pass: LP against brute force plus complementary slackness, Theorem 2, the claim protocol, the navigator (including the MPE physics), intercept, the factory and flags-off identity, price-consensus contraction, the teacher never called when acting, the monotone mixer (IGM), message bytes, and smoke training plus evaluation.

## 21. Open problems (2026-12-11, updated 2026-12-15)

| # | Problem | Status |
|---|---|---|
| 1 | Does the plan help training through *seeing the targets* or through *`L_job`*? | **answered (2026-12-12): through seeing the targets.** `tr_A_v4_auxQ` (plan seen only by an auxiliary critic trained with `L_job`) scores 117.4 ± 3.7 (6 seeds), the same as `tr_A_v4_noplanQ` (114.7, p = 0.77) and 16.6 below v4 (p = 0.003): `L_job` alone does not recover v4 |
| 3 | v5 targets are homogeneous (53–62 % same-target pairs, against 18 % in v4) | **kept open on purpose**: evidence that explicit job allocation is needed. v4.2 latent (latent jobs, `dycon42/`) **failed** the gate (0.47 > 0.25 after 3 seeds; S5 132.9). v4.2 (explicit jobs) scores best but shares resource targets more than v4 (0.29 against 0.17, §23.4) |
| — | K sweep of the consensus schedule | open |
| — | **v4.2: the v4 ablations repeated** (user, 2026-12-15): 15 tests, §23.7 | 12 seeds and radius 0.2 done; consensus batch and coefficient arms in the 2026-12-17 campaign |
| — | v4.2: why free agents share resource targets more than in v4 (§23.4) | open |
| — | Magnet2 (`dycon_mag2/`): the learned field collapses flat in the first 100k steps and the agents idle (S5 15.2); `r_evals/mag2_field_20261214/diag/` | **standby / work in progress** (user, 2026-12-15); one diagnostic run (intent loss off) is queued |
| — | DyCon_Umbra1 (S5 23.5) | **failed badly, aborted** (user, 2026-12-15); code and results deleted 2026-12-16; record in `docs/UMBRA_IMPLEMENTATION.md` §17 |
| — | Multi-invader map, mode B with several invaders | postponed |
| — | **Agents are penetrable in training** (user, 2026-12-12: make them non-penetrable). The MPE contact is soft (`copa/multiagent-particle-envs/multiagent/core.py: get_collision_force`, `contact_force` 1e2, `contact_margin` 1e-3): a penalty force, so agents can overlap | open |

## 22. Campaign 2026-12-11: auxQ, Mag1, Umbra1 (results)

*Filled in automatically by `scripts/chain_final.sh` from the chain tables (S5, best_val; Welch). Folder: `r_evals/final_compare_20261213`.*

### auxQ (problem 1)

```
### tr_A_v4_auxQ - outliers removed (+ runs: 2 of 12; 6-seed arms: 1) - tier list, Welch vs +v4A_std
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                  10     138.3 +/- 12.0        4.7 +/- 0.8        1.5 +/- 0.5       21.0 +/- 2.0       19.1 +/- 1.9
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2
                                   EXCLUDED seed 1013 (114.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 114.7)
                                   EXCLUDED seed 1023 (111.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 111.5)
   2 +AQMIX_memComm            10      127.5 +/- 4.7        4.3 +/- 0.2        1.8 +/- 0.1       17.4 +/- 0.8       15.8 +/- 0.7   -10.8 (p = 0.022)
                                   per seed: 1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
                                   EXCLUDED seed 1001 (113.1): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 113.1)
                                   EXCLUDED seed 1013 (115.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 115.7)
   3 +v4A_noCons               10      126.2 +/- 7.6        4.1 +/- 0.1        1.9 +/- 0.1       19.0 +/- 1.2       17.2 +/- 1.0   -12.1 (p = 0.017)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1009: 124.8  1011: 137.6  1015: 125.9  1017: 119.7  1019: 141.0  1021: 124.9  1023: 120.8
                                   EXCLUDED seed 1007 (151.3): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 125.4, reward 151.3)
                                   EXCLUDED seed 1013 (146.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 125.4, reward 146.7)
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   -15.3 (p = 0.211)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_noplanQ            5     122.5 +/- 10.5        4.1 +/- 0.5        2.0 +/- 0.3       16.6 +/- 0.7       15.0 +/- 0.7   -15.7 (p = 0.028)
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2
                                   EXCLUDED seed 1011 (75.3): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 119.2, reward 75.3)
   6 tr_A_v4_auxQ               5      118.6 +/- 2.5        3.7 +/- 0.1        2.2 +/- 0.1       16.6 +/- 0.9       14.9 +/- 0.8   -19.6 (p = 0.001)
                                   per seed: 1001: 122.3  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
                                   EXCLUDED seed 1003 (111.5): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 117.3, reward 111.5)
   7 +AQMIX_std                10      108.3 +/- 7.0        3.9 +/- 0.2        2.1 +/- 0.2       15.7 +/- 1.0       14.1 +/- 1.0   -30.0 (p = 0.000)
                                   per seed: 1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1021: 113.4  1023: 104.6
                                   EXCLUDED seed 1001 (129.4): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 129.4)
                                   EXCLUDED seed 1019 (143.2): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 143.2)

### All seeds (no removal)
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   2 +v4A_noCons               12     130.0 +/- 11.2        4.2 +/- 0.4        1.8 +/- 0.3       19.6 +/- 1.8       17.8 +/- 1.6   -4.1 (p = 0.453)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1007: 151.3  1009: 124.8  1011: 137.6  1013: 146.7  1015: 125.9  1017: 119.7  1019: 141.0  1021: 124.9  1023: 120.8
   3 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -8.8 (p = 0.079)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   -11.1 (p = 0.350)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_auxQ               6      117.4 +/- 3.7        3.8 +/- 0.1        2.2 +/- 0.1       16.5 +/- 0.8       14.8 +/- 0.8   -16.6 (p = 0.003)
                                   per seed: 1001: 122.3  1003: 111.5  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
   6 tr_A_v4_noplanQ            6     114.7 +/- 21.4        3.9 +/- 0.6        2.0 +/- 0.4       15.5 +/- 2.7       14.1 +/- 2.4   -19.4 (p = 0.083)
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2  1011: 75.3
   7 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -21.1 (p = 0.001)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6

### Same 6 seeds (1001 1003 1005 1007 1009 1011), all seeds kept
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                   6     143.2 +/- 10.3        4.9 +/- 0.7        1.3 +/- 0.5       21.7 +/- 1.6       19.8 +/- 1.4
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6
   2 +v4A_noCons                6     130.1 +/- 12.3        4.2 +/- 0.2        1.8 +/- 0.2       19.6 +/- 2.1       17.7 +/- 1.8   -13.1 (p = 0.075)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1007: 151.3  1009: 124.8  1011: 137.6
   3 +AQMIX_memComm             6      124.0 +/- 7.2        4.2 +/- 0.1        1.8 +/- 0.1       16.8 +/- 1.4       15.2 +/- 1.3   -19.2 (p = 0.005)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   -20.3 (p = 0.117)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_auxQ               6      117.4 +/- 3.7        3.8 +/- 0.1        2.2 +/- 0.1       16.5 +/- 0.8       14.8 +/- 0.8   -25.8 (p = 0.001)
                                   per seed: 1001: 122.3  1003: 111.5  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
   6 tr_A_v4_noplanQ            6     114.7 +/- 21.4        3.9 +/- 0.6        2.0 +/- 0.4       15.5 +/- 2.7       14.1 +/- 2.4   -28.6 (p = 0.021)
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2  1011: 75.3
   7 +AQMIX_std                 6     109.2 +/- 12.0        4.0 +/- 0.3        2.0 +/- 0.2       15.6 +/- 1.3       14.0 +/- 1.3   -34.0 (p = 0.000)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8

### All seeds, Welch vs tr_A_v4_noplanQ
rank run                    seeds             reward             caught           breaches          collected          delivered   vs tr_A_v4_noplanQ
-----------------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   +19.4 (p = 0.083)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   2 +v4A_noCons               12     130.0 +/- 11.2        4.2 +/- 0.4        1.8 +/- 0.3       19.6 +/- 1.8       17.8 +/- 1.6   +15.3 (p = 0.148)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1007: 151.3  1009: 124.8  1011: 137.6  1013: 146.7  1015: 125.9  1017: 119.7  1019: 141.0  1021: 124.9  1023: 120.8
   3 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   +10.7 (p = 0.283)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   +8.3 (p = 0.551)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_auxQ               6      117.4 +/- 3.7        3.8 +/- 0.1        2.2 +/- 0.1       16.5 +/- 0.8       14.8 +/- 0.8   +2.8 (p = 0.767)
                                   per seed: 1001: 122.3  1003: 111.5  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
   6 tr_A_v4_noplanQ            6     114.7 +/- 21.4        3.9 +/- 0.6        2.0 +/- 0.4       15.5 +/- 2.7       14.1 +/- 2.4
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2  1011: 75.3
   7 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -1.7 (p = 0.865)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6

### All seeds, Welch vs +AQMIX_memComm
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +AQMIX_memComm
----------------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   +8.8 (p = 0.079)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   2 +v4A_noCons               12     130.0 +/- 11.2        4.2 +/- 0.4        1.8 +/- 0.3       19.6 +/- 1.8       17.8 +/- 1.6   +4.7 (p = 0.231)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1007: 151.3  1009: 124.8  1011: 137.6  1013: 146.7  1015: 125.9  1017: 119.7  1019: 141.0  1021: 124.9  1023: 120.8
   3 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   -2.4 (p = 0.827)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_auxQ               6      117.4 +/- 3.7        3.8 +/- 0.1        2.2 +/- 0.1       16.5 +/- 0.8       14.8 +/- 0.8   -7.9 (p = 0.005)
                                   per seed: 1001: 122.3  1003: 111.5  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
   6 tr_A_v4_noplanQ            6     114.7 +/- 21.4        3.9 +/- 0.6        2.0 +/- 0.4       15.5 +/- 2.7       14.1 +/- 2.4   -10.7 (p = 0.283)
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2  1011: 75.3
   7 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -12.3 (p = 0.010)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
```

### DyCon_Mag1

```
### tr_A_mag1 - outliers removed (+ runs: 2 of 12; 6-seed arms: 1) - tier list, Welch vs +v4A_std
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v5A_fl                   10     145.1 +/- 11.1        5.1 +/- 0.8        1.2 +/- 0.5       22.1 +/- 1.1       20.0 +/- 1.0   +6.8 (p = 0.205)
                                   per seed: 1001: 145.3  1003: 162.9  1007: 133.1  1009: 157.9  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
                                   EXCLUDED seed 1005 (121.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 121.7)
                                   EXCLUDED seed 1011 (109.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 109.7)
   2 tr_A_mag1                  5      141.8 +/- 8.9        4.2 +/- 0.2        1.9 +/- 0.1       19.8 +/- 1.5       17.8 +/- 1.4   +3.5 (p = 0.536)
                                   per seed: 1001: 136.0  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
                                   EXCLUDED seed 1003 (163.1): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 140.1, reward 163.1)
   3 +v4A_std                  10     138.3 +/- 12.0        4.7 +/- 0.8        1.5 +/- 0.5       21.0 +/- 2.0       19.1 +/- 1.9
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2
                                   EXCLUDED seed 1013 (114.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 114.7)
                                   EXCLUDED seed 1023 (111.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 111.5)
   4 tr_A_v5_eb                 5      137.9 +/- 8.4        4.5 +/- 0.5        1.6 +/- 0.3       21.4 +/- 1.0       19.4 +/- 0.8   -0.3 (p = 0.953)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4
                                   EXCLUDED seed 1011 (120.8): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 136.0, reward 120.8)
   5 +AQMIX_memComm            10      127.5 +/- 4.7        4.3 +/- 0.2        1.8 +/- 0.1       17.4 +/- 0.8       15.8 +/- 0.7   -10.8 (p = 0.022)
                                   per seed: 1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
                                   EXCLUDED seed 1001 (113.1): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 113.1)
                                   EXCLUDED seed 1013 (115.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 115.7)
   6 +AQMIX_std                10      108.3 +/- 7.0        3.9 +/- 0.2        2.1 +/- 0.2       15.7 +/- 1.0       14.1 +/- 1.0   -30.0 (p = 0.000)
                                   per seed: 1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1021: 113.4  1023: 104.6
                                   EXCLUDED seed 1001 (129.4): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 129.4)
                                   EXCLUDED seed 1019 (143.2): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 143.2)

### All seeds (no removal)
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +11.3 (p = 0.103)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +6.1 (p = 0.332)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   3 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   +1.0 (p = 0.867)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   4 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   5 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -8.8 (p = 0.079)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   6 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -21.1 (p = 0.001)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6

### Same 6 seeds (1001 1003 1005 1007 1009 1011), all seeds kept
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +2.1 (p = 0.748)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v4A_std                   6     143.2 +/- 10.3        4.9 +/- 0.7        1.3 +/- 0.5       21.7 +/- 1.6       19.8 +/- 1.4
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6
   3 +v5A_fl                    6     138.4 +/- 20.8        4.8 +/- 1.0        1.4 +/- 0.7       21.3 +/- 2.5       19.3 +/- 2.3   -4.8 (p = 0.628)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7
   4 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   -8.1 (p = 0.201)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   5 +AQMIX_memComm             6      124.0 +/- 7.2        4.2 +/- 0.1        1.8 +/- 0.1       16.8 +/- 1.4       15.2 +/- 1.3   -19.2 (p = 0.005)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9
   6 +AQMIX_std                 6     109.2 +/- 12.0        4.0 +/- 0.3        2.0 +/- 0.2       15.6 +/- 1.3       14.0 +/- 1.3   -34.0 (p = 0.000)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8

### All seeds, Welch vs tr_A_v5_eb
rank run                    seeds             reward             caught           breaches          collected          delivered   vs tr_A_v5_eb
------------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +10.3 (p = 0.140)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +5.1 (p = 0.419)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   3 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   4 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   -1.0 (p = 0.867)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   5 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -9.8 (p = 0.071)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   6 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -22.1 (p = 0.002)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
```

### DyCon_Umbra1

```
### tr_A_umbra1 - outliers removed (+ runs: 2 of 12; 6-seed arms: 1) - tier list, Welch vs +v4A_std
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v5A_fl                   10     145.1 +/- 11.1        5.1 +/- 0.8        1.2 +/- 0.5       22.1 +/- 1.1       20.0 +/- 1.0   +6.8 (p = 0.205)
                                   per seed: 1001: 145.3  1003: 162.9  1007: 133.1  1009: 157.9  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
                                   EXCLUDED seed 1005 (121.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 121.7)
                                   EXCLUDED seed 1011 (109.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 109.7)
   2 tr_A_mag1                  5      141.8 +/- 8.9        4.2 +/- 0.2        1.9 +/- 0.1       19.8 +/- 1.5       17.8 +/- 1.4   +3.5 (p = 0.536)
                                   per seed: 1001: 136.0  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
                                   EXCLUDED seed 1003 (163.1): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 140.1, reward 163.1)
   3 +v4A_std                  10     138.3 +/- 12.0        4.7 +/- 0.8        1.5 +/- 0.5       21.0 +/- 2.0       19.1 +/- 1.9
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2
                                   EXCLUDED seed 1013 (114.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 114.7)
                                   EXCLUDED seed 1023 (111.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 111.5)
   4 tr_A_v5_eb                 5      137.9 +/- 8.4        4.5 +/- 0.5        1.6 +/- 0.3       21.4 +/- 1.0       19.4 +/- 0.8   -0.3 (p = 0.953)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4
                                   EXCLUDED seed 1011 (120.8): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 136.0, reward 120.8)
   5 +AQMIX_memComm            10      127.5 +/- 4.7        4.3 +/- 0.2        1.8 +/- 0.1       17.4 +/- 0.8       15.8 +/- 0.7   -10.8 (p = 0.022)
                                   per seed: 1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
                                   EXCLUDED seed 1001 (113.1): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 113.1)
                                   EXCLUDED seed 1013 (115.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 115.7)
   6 +AQMIX_std                10      108.3 +/- 7.0        3.9 +/- 0.2        2.1 +/- 0.2       15.7 +/- 1.0       14.1 +/- 1.0   -30.0 (p = 0.000)
                                   per seed: 1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1021: 113.4  1023: 104.6
                                   EXCLUDED seed 1001 (129.4): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 129.4)
                                   EXCLUDED seed 1019 (143.2): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 143.2)
   7 tr_A_umbra1                5       20.4 +/- 7.7        2.1 +/- 0.2        3.3 +/- 0.2        4.1 +/- 1.4        3.4 +/- 1.1   -117.8 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1009: 15.1  1011: 23.9
                                   EXCLUDED seed 1007 (39.1): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 22.3, reward 39.1)

### All seeds (no removal)
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +11.3 (p = 0.103)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +6.1 (p = 0.332)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   3 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   +1.0 (p = 0.867)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   4 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   5 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -8.8 (p = 0.079)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   6 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -21.1 (p = 0.001)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
   7 tr_A_umbra1                6      23.5 +/- 10.3        2.2 +/- 0.2        3.3 +/- 0.2        4.4 +/- 1.5        3.7 +/- 1.3   -110.5 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1007: 39.1  1009: 15.1  1011: 23.9

### Same 6 seeds (1001 1003 1005 1007 1009 1011), all seeds kept
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +2.1 (p = 0.748)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v4A_std                   6     143.2 +/- 10.3        4.9 +/- 0.7        1.3 +/- 0.5       21.7 +/- 1.6       19.8 +/- 1.4
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6
   3 +v5A_fl                    6     138.4 +/- 20.8        4.8 +/- 1.0        1.4 +/- 0.7       21.3 +/- 2.5       19.3 +/- 2.3   -4.8 (p = 0.628)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7
   4 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   -8.1 (p = 0.201)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   5 +AQMIX_memComm             6      124.0 +/- 7.2        4.2 +/- 0.1        1.8 +/- 0.1       16.8 +/- 1.4       15.2 +/- 1.3   -19.2 (p = 0.005)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9
   6 +AQMIX_std                 6     109.2 +/- 12.0        4.0 +/- 0.3        2.0 +/- 0.2       15.6 +/- 1.3       14.0 +/- 1.3   -34.0 (p = 0.000)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8
   7 tr_A_umbra1                6      23.5 +/- 10.3        2.2 +/- 0.2        3.3 +/- 0.2        4.4 +/- 1.5        3.7 +/- 1.3   -119.7 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1007: 39.1  1009: 15.1  1011: 23.9

### All seeds, Welch vs tr_A_v5_eb
rank run                    seeds             reward             caught           breaches          collected          delivered   vs tr_A_v5_eb
------------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +10.3 (p = 0.140)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +5.1 (p = 0.419)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   3 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   4 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   -1.0 (p = 0.867)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   5 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -9.8 (p = 0.071)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   6 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -22.1 (p = 0.002)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
   7 tr_A_umbra1                6      23.5 +/- 10.3        2.2 +/- 0.2        3.3 +/- 0.2        4.4 +/- 1.5        3.7 +/- 1.3   -111.5 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1007: 39.1  1009: 15.1  1011: 23.9
```

### Findings sorted by p-value (`FINDINGS.txt`, first 40 lines)

```
FINDINGS - every comparison, sorted by p-value (most certain first). Generated 2026-12-13 03:53 by dycon4.final_report.

How to read: the effect is (first - second) in S5 episode reward unless stated; 95 % CI = confidence interval of that difference. The p-value is the probability of seeing a difference at least this large if the two arms were truly equal: small p = a certain claim. p < 0.05 is marked SIGNIFICANT; p >= 0.05 means the data cannot separate the arms with these seeds (not that they are equal). Trained arms: Welch's t-test on seed means, all seeds (no outlier removal). Test-time knock-outs: paired t-test on the same checkpoints. No correction for the number of comparisons (about 41 here): treat 0.01 < p < 0.05 as suggestive.

 1. HOMOGENEITY (open problem 3): v5 FL agents head to the same target more often than v4 (fraction of non-carrying pairs; units: fraction, not reward)
    effect +0.44 (0.62 vs 0.18), 95 % CI [+0.40, +0.49], p = 0.0000 -> SIGNIFICANT; Welch, per-seed fractions, seeds 12 vs 12
 2. DyCon_Umbra1 (UMBRA-lite prices) vs v4
    effect -110.52 (23.54 vs 134.07), 95 % CI [-123.31, -97.74], p = 0.0000 -> SIGNIFICANT; Welch, S5, seeds 6 vs 12
 3. DyCon_Umbra1 (agree on prices) vs v5 EB (agree on an assignment)
    effect -111.54 (23.54 vs 135.08), 95 % CI [-124.75, -98.33], p = 0.0000 -> SIGNIFICANT; Welch, S5, seeds 6 vs 6
 4. HOMOGENEITY (open problem 3): v5 EB agents head to the same target more often than v4 (fraction of non-carrying pairs; units: fraction, not reward)
    effect +0.35 (0.53 vs 0.18), 95 % CI [+0.29, +0.40], p = 0.0000 -> SIGNIFICANT; Welch, per-seed fractions, seeds 6 vs 12
 5. DyCon v4 vs COPA (centralised coach, perfect broadcast)
    effect -30.83 (134.07 vs 164.89), 95 % CI [-43.23, -18.42], p = 0.0000 -> SIGNIFICANT; Welch, S5, seeds 12 vs 12
 6. Observation radius 0.2 L beats 0.1 L (v4 mode A)
    effect +20.74 (154.81 vs 134.07), 95 % CI [+11.31, +30.17], p = 0.0004 -> SIGNIFICANT; Welch, S5, seeds 12 vs 12
 7. DyCon v4 beats A-QMIX (the method as a whole: map + radio + consensus + plan)
    effect +21.09 (134.07 vs 112.98), 95 % CI [+9.36, +32.81], p = 0.0012 -> SIGNIFICANT; Welch, S5, seeds 12 vs 12
 8. Generalisation, team size 4 (S4): v4 vs A-QMIX (the 2026-12-04 figure runs)
    effect +25.29 (116.66 vs 91.37), 95 % CI [+12.11, +38.47], p = 0.0019 -> SIGNIFICANT; Welch, S4, seeds 5 vs 10
 9. Mode A (omni view) beats mode B (forward cone) for DyCon v4
    effect +17.12 (134.07 vs 116.95), 95 % CI [+7.70, +26.54], p = 0.0019 -> SIGNIFICANT; Welch, S5, seeds 12 vs 12
10. PLAN as a training signal only (aux plan-aware critic + L_job, never acting) vs v4
    effect -16.64 (117.43 vs 134.07), 95 % CI [-26.31, -6.97], p = 0.0025 -> SIGNIFICANT; Welch, S5, seeds 6 vs 12
11. CONSENSUS at test time: averaging switched off on trained v4 (messages kept)
    effect -2.54, 95 % CI [-3.60, -1.49], p = 0.0026 -> SIGNIFICANT; paired t-test over 5 seeds (same checkpoints), S5
12. Generalisation, 2 simultaneous invaders: v4 vs A-QMIX (the 2026-12-04 figure runs)
    effect +30.02 (149.52 vs 119.50), 95 % CI [+13.31, +46.73], p = 0.0028 -> SIGNIFICANT; Welch, S5_inv2, seeds 5 vs 10
13. Generalisation, 3 simultaneous invaders: v4 vs A-QMIX (the 2026-12-04 figure runs)
    effect +30.36 (155.32 vs 124.96), 95 % CI [+13.27, +47.46], p = 0.0028 -> SIGNIFICANT; Welch, S5_inv3, seeds 5 vs 10
14. PLAN at test time (v5 FL): tau = 0 and z uniform on the trained policy
    effect -6.47, 95 % CI [-9.71, -3.23], p = 0.0036 -> SIGNIFICANT; paired t-test over 6 seeds, S5
15. Generalisation, team size 3 (S3): v4 vs A-QMIX (the 2026-12-04 figure runs)
    effect +19.30 (86.52 vs 67.22), 95 % CI [+7.94, +30.66], p = 0.0045 -> SIGNIFICANT; Welch, S3, seeds 5 vs 10
16. COMMUNICATION at test time: no messages at all on trained v4
    effect -6.15, 95 % CI [-9.46, -2.84], p = 0.0067 -> SIGNIFICANT; paired t-test over 5 seeds (same checkpoints), S5
17. PLAN at test time (v5 FL): job vector z uniform on the trained policy
    effect -2.53, 95 % CI [-4.37, -0.69], p = 0.0166 -> SIGNIFICANT; paired t-test over 6 seeds, S5
18. PLAN at test time (v5 FL): target features tau = 0 on the trained policy
    effect -3.61, 95 % CI [-6.79, -0.44], p = 0.0329 -> SIGNIFICANT; paired t-test over 6 seeds, S5
```


## 23. DyCon v4.2: v4's jobs with belief-row consensus (2026-12-14/15)

*Code `dycon42/` (`explicit.py: V42Agent` over `agent.py: V42LatentAgent`), config `dycon42/config/v42.yaml`, results
`results_v42/`. Design `docs/DYCON42_FEASIBILITY.md` (§3, §9), algorithm card `docs/ALGORITHMS.md` §14. Before the
rename of 2026-12-15 it was called "DyCon v6x" (v4.2 latent was "DyCon v6").*

### 23.1 How it works

v4.2 keeps everything in v4 except the plan layer. It replaces v4's averaged N × m plan copy with a **claim row** per
agent, fused by the **maximum certainty**.

**Kept from v4:**
- the encoder, the rule-based map and its merge after every round;
- ψ (v4's 46 numbers + 1 per-step priority);
- the GRU with the carried state, the A-QMIX mixer (training only);
- the **5 named jobs** (harvest red / green / blue, intercept, scout) and v4's **availability mask**;
- v4's deterministic decoding: same-colour harvesters take different resources by greedy matching, scouts spread on the guard ring;
- job exploration among the available jobs.

**New:**

| | v4 | v4.2 |
|---|---|---|
| What an agent holds | a copy of the whole plan: N × 5 logits | a claim per known agent: job, certainty p (softmax probability at T = 1), claimant, age |
| Consensus rule | average of the neighbours' copies (warm start α = 0.7) | for each agent, the claim with the largest p · 0.9^age wins (ties: the per-step priority). The own entry is fused too, so a more certain teammate can decide an agent's job |
| Rounds per step | 3 | 3, fixed: 1 fuse; 2 respond and fuse; 3 announce |
| How the own job is chosen | argmax of the own row of the averaged plan | round 0: own proposal π_self (local data); round 2: a response Δ_self that attends over the teammates' claimed jobs, certainties, decoded targets and priority bits. The diagonal after the rounds is the job done |
| Q-head input | h, own job, own target | h, own job, own target, plus **ctx** = attention over the teammates' claims (their intentions) |
| Plan losses | L_acc, L_coh, L_MI, balance, div, cap, value-guided L_job | L_job = CE(own row, π*) with π* = softmax(V(t \| ctx)/β); L_pred = CE(prediction of j, π*_j); L_int (the own job's entry = the entry reached 12 steps later). Each has weight 0.1 |
| Message (N = 5) | 86 numbers | 67 numbers (72 in the last round, which carries π*) |

**Why it should help:**
- Max fusion gives **exact agreement per agent** within K hops; averaging gives only approximate agreement.
- The critic sees what the teammates intend, so "intercept while a teammate surely intercepts" gets the low value the team reward gives it.

**Memory:** replay windows are stored as float16 (19.5 KB per window, against 36 KB for v4). With a full buffer one
training uses about 11.3 GB of host RAM, so 3 can run at once under the 55 GiB guard.

### 23.2 Results, radius 0.1 L (S5, best_val, 1000 episodes per seed)

**6 seeds (1001–1011).** Paired test against `+v4A_std` on the same seeds (`dycon42.paired`, `results_v42/v42_vs_v4_paired.txt`):

| Seed | v4.2 | v4 | Difference |
|---|---|---|---|
| 1001 | 141.9 | 143.4 | −1.5 |
| 1003 | 154.5 | 123.1 | +31.3 |
| 1005 | 149.8 | 151.3 | −1.5 |
| 1007 | 146.6 | 150.4 | −3.8 |
| 1009 | 158.6 | 144.4 | +14.1 |
| 1011 | 153.1 | 146.6 | +6.5 |
| **Mean** | **150.7** | **143.2** | **+7.5** (sd 13.4, p = 0.23): NOT_WORSE → renamed |

**Same 6 seeds, every method (tier list):**

| Rank | Method | Reward (± sd over seeds) | Defence success | Collected / delivered |
|---|---|---|---|---|
| 1 | COPA | 158.0 ± 17.3 | 84.1 % | 19.3 / 17.3 |
| 2 | **v4.2** | **150.7 ± 6.0** | **80.4 %** | **22.9 / 20.9** |
| 3 | Mag1 | 145.3 ± 11.8 | 70.5 % | 20.1 / 18.1 |
| 4 | v4 | 143.2 ± 10.3 | 77.3 % | 21.7 / 19.8 |
| 5 | A-QMIX memComm | 124.0 ± 7.2 | 69.3 % | 16.8 / 15.2 |
| 6 | A-QMIX | 109.2 ± 12.0 | 65.3 % | 15.6 / 14.0 |

**Against all 12 v4 seeds (Welch):**
- 150.7 vs 134.1, +16.7 (p = 0.004).
- With 1 / 2 outliers removed: 152.5 ± 4.6 vs 138.3, +14.2 (p = 0.006).

**v4.2 latent vs v4.2 vs v4 (the 3 seeds the latent version has: 1001 / 1003 / 1005):**

| Rank | Method | Reward | Defence success | Collected / delivered | Messages per step (M7 bytes) | Best-policy step |
|---|---|---|---|---|---|---|
| 1 | v4.2 | 148.7 | 84.4 % | 22.2 / 20.2 | 15.0 (4573) | 7.10 / 7.00 / 7.10 M |
| 2 | v4 | 139.3 | 75.4 % | 21.3 / 19.4 | 15.0 (4524) | 7.40 / 7.50 / 7.20 M |
| 3 | v4.2 latent | 132.9 | 68.0 % | 21.0 / 19.1 | 17.3 (5322) | 6.80 / 7.40 / 7.50 M |

- The latent version used dynamic rounds, about 3.5 per step.
- **M7 bytes** are computed with the shared v4 formula (`dycon/metrics.py: dycon_comm`), so they do not show v4.2's smaller claim row (67–72 numbers against v4's 86).

### 23.3 Results, radius 0.2 L (6 seeds, final 2026-12-16; `results_v42/v42_obs02_compare_S5.txt`, `v42_obs02_paired.txt`)

Same seeds 1001–1011, S5, all seeds kept:

| Rank | Method | Reward | Defence success | Collected / delivered | Mean best Val | Best-Val steps |
|---|---|---|---|---|---|---|
| 1 | v4.2 r0.2 | **155.8 ± 3.4** | 91.9 % | 22.6 / 20.5 | 132.6 | 6.1–7.5 M |
| 2 | v4 r0.2 | 155.3 ± 3.9 | 92.2 % | 22.4 / 20.3 | 132.2 | 6.1–7.4 M |

Per seed (v4.2 / v4): 159.7 / 156.5, 160.1 / 152.6, 152.6 / 155.4, 153.8 / 158.0, 155.5 / 149.2, 152.9 / 160.0.

- **Paired v4.2 r0.2 vs v4 r0.2:** +0.5 (sd 6.0, p = 0.85) → **equal**. The +5 of the first 2 seeds did not hold.
- **Paired v4.2 r0.2 vs v4.2 r0.1:** +5.0 (p = 0.15), not significant.
- 15 messages per step for both (M7 4587 against 4534 bytes); about 4.7 h per seed.
- **Reading:** with the larger radius each agent sees most of what matters, so v4.2's better coordination
  adds nothing measurable; its gain is at radius 0.1 (§23.2), where the agents must rely on the messages.
- The chain's outlier rule removed seed 1003 (160.1) for the outlier-removed table (`dycon4/config/excluded_seeds.yaml`).

### 23.4 Complementary or homogeneous? (`results_v42/v42_homogeneity.txt`; `r_evals/v5fl_plan_vs_behaviour_20261214/pairs_v42_jobs.log`)

| Run | Same-job pairs | All the same job | Distinct jobs | Same-target pairs (free agents) | … of which on a resource |
|---|---|---|---|---|---|
| v4 (12 seeds) | 0.48 | 0.15 | 2.29 | 0.18 | 0.17 |
| **v4.2 (6)** | 0.46 | 0.14 | 2.33 | **0.32** | **0.29** |
| v4.2 latent (3) | 0.33 | 0.03 | 2.78 | 0.48 | 0.19 (home 0.26) |
| Mag1 | — | — | — | — | 0.08 |

v4.2's jobs are as varied as v4's, but **free agents share a resource target more often** (0.29 against 0.17). This
measures declared targets. One possible cause (not yet checked): several agents hold the same harvest job, and the
greedy matching cannot separate them when only one resource of that colour is known. **So v4.2's gain does not come from more complementary targets.** The
open question is whether it comes from the critic's context (knowing the teammates' intentions) or from more decisive
job switching; see the ablations in §23.7.

### 23.5 Cost

| | v4.2 | v4 |
|---|---|---|
| Training speed | about 460 steps/s per seed with 2 in parallel → 4.6–4.7 h per seed (7.5 M steps) | 5.6 h with 5 in parallel; 4.6 h with 3 in parallel (radius 0.2) |
| Host RAM per training (full buffer) | about 11.3 GB | about 10 GB |
| Replay window | 19.5 KB (float16) | 36 KB |

Training times depend on how many runs share the GPU, so they are not a clean comparison.

### 23.6 Reading

- **Better than v4:**
  - on the same 6 seeds, +7.5, not significant (p = 0.23);
  - against all 12 v4 seeds, +16.7 (p = 0.004);
  - **more consistent across seeds:** ± 6.0, against ± 10.3 for v4 on the same seeds and ± 14.7 on its 12 seeds;
  - at radius 0.2, ahead on both seeds so far.
- **Where the gain is:**
  - more resources collected and delivered (+1.2 / +1.1 per episode on the same seeds); v4.2 collects the most of every method, COPA included;
  - better defence (80 % against 77 %).
- **Best checkpoints come late** (7.0–7.5 M of 7.5 M), so longer training may still help.
- **The explicit jobs matter:** the same consensus with latent jobs (v4.2 latent) is 16 points lower and failed the homogeneity gate.
- **12 seeds done (2026-12-16):** `+v42A` 144.6 ± 10.2 against v4 134.1 (paired +10.6, p = 0.023).
- **Next:** the v4 ablations repeated on v4.2 (§23.7), in the 2026-12-17 campaign.
- **Best policy GIF:** seed 1009, S5 #0, return 152.1, `r_evals/v42_best_policy_seed1009_S5-0.gif`.

### 23.7 To do: the v4 ablations and tests, repeated on v4.2 (user, 2026-12-15)

Each arm has 6 seeds (1001–1011), 1 outlier rule, S5 best_val, and a paired test against `tr_A_v42` (or `+v42A`) on the same seeds.

| # | Test | v4 run(s) and result | v4.2 arm |
|---|---|---|---|
| 1 | 12 seeds | `+v4A_std` 134.1 ± 14.7 | `+v42A` **done**: 144.6 ± 10.2, paired +10.6 (p = 0.023); trimmed 147.9 vs 138.3 (Welch p = 0.049) |
| 2 | Observation radius 0.2 L | `+v4A_obs02` 154.8 ± 3.2 | `tr_A_v42_obs02` **done**: 155.8 ± 3.4, equal to v4 r0.2 on the same seeds (p = 0.85) |
| 3 | Radius 0.5 L / unlimited | `tr_A_v4_obs05`, `tr_A_v4_obsinf` (`results_v4/obs_compare_S5.txt`) | `tr_A_v42_obs05`, `tr_A_v42_obsinf` |
| 4 | No consensus | `tr_A_v4_eps0`, `+v4A_noCons` 130.0 (−4.1, p = 0.45) | `tr_A_v42_noCons` **done** 2026-12-17: 152.6 ± 9.8, paired +1.9 (p = 0.70), equal. No claim exchange, each agent keeps its own proposal (maps still merged) |
| 5 | Number of rounds K | `tr_A_v4_K0` 133.0 vs 142.5 (K sweep still open for v4) | K ∈ {0, 1, 2, 5}; K ≥ 2 keeps the respond round. `tr_A_v42_K5` **done**: 150.4 ± 8.0, paired −0.3 (p = 0.95), equal; K ∈ {0, 1, 2} open |
| 6 | When to run consensus | `tr_A_v4_c4` (every 4 steps), `tr_A_v4_cevent` (on events): no significant loss | `tr_A_v42_c4`, `tr_A_v42_cevent` |
| 7 | Memory | `tr_A_v4_gru5`, `_mapS`, `_gru5_mapS`; deployment GRU reset `_gru73` / `_gru37` (−4 / −5, n.s.) | the same 5 arms |
| 8 | Frozen schedules at 5 M | `tr_A_v4_frz5` | `tr_A_v42_frz5` |
| 9 | Plan as an input | `tr_A_v4_noplanQ` 114.7, `tr_A_v4_auxQ` 117.4 | **v4.2-specific:** ctx removed from the Q-head (new flag), and L_pred off |
| 10 | Mode B (ego sensor) | `tr_Bego_v4` 114.9, `+v4B_std` (12), sensor sweep `c30`–`c120`, `r2`, `r325` | `tr_Bego_v42`, then the best sensor setting |
| 11 | Test-time robustness | `results_v4/robustness_S5.txt`: packet loss 0.3 / 0.6 / 0.9, eps0, no map, K0 | the same on the v4.2 checkpoints (`dycon4.evaluate` options) |
| 12 | Test-time plan knockouts | `r_evals/plan_knockout_20261210/` (z uniform, τ = 0, eps0 −2.5) | claims uniform / no ctx / no fusion at test time |
| 13 | Generalisation sets | S3, S4, D3to5, D5to3, Dvar, S5_inv2, S5_inv3 | final evaluations of `+v42A` on every set |
| 14 | Same-radius baselines | `tr_COPA_obs02`, `tr_AQMIX_obs02` | (exist; compared in the obs02 table) |
| 15 | Strategy matrix / homogeneity | done for v4 | done (§23.4); add the same-resource-target diagnosis |

**Campaign 2026-12-17** (plan approved by the user 2026-12-16; `scripts/chain_20261217.sh`, strictly shortest first):
Magnet3 stage 1 (3 seeds; continues to 12 seeds only if the field correlation with `reality.py` is >= 0.8 and S5 >= 134.1),
then tests 4 and 5 as `tr_A_v42_noCons` and `tr_A_v42_K5`, a new arm `tr_A_v42_lmerge` (learned map merge,
`dycon42/lmerge.py`), and the coefficient arms `tr_A_v42_{job,pred,int}{0,2,3}` (λ = 0, 0.2, 0.3; the others at 0.1).
Every v4.2 arm: 6 seeds, paired against `tr_A_v42`.

**Campaign 2026-12-17 results** (finished 2026-12-23 04:09; `docs/campaign_20261217_summary.txt`; S5, 6 seeds, paired vs `tr_A_v42` 150.7 ± 6.0 on the same seeds; WORSE = negative and p < 0.05):

| Rank | Arm | Reward | Paired diff | p | Decision |
|---|---|---|---|---|---|
| 1 | `tr_A_v42_noCons` (no claim exchange) | 152.6 ± 9.8 | +1.9 | 0.70 | equal |
| 2 | `tr_A_v42` (reference) | 150.7 ± 6.0 | – | – | – |
| 3 | `tr_A_v42_K5` | 150.4 ± 8.0 | −0.3 | 0.95 | equal |
| 4 | `tr_A_v42_job2` | 149.3 ± 9.7 | −1.4 | 0.75 | equal |
| 5 | `tr_A_v42_int2` | 148.6 ± 11.1 | −2.2 | 0.70 | equal |
| 6 | `tr_A_v42_job3` | 148.3 ± 12.3 | −2.4 | 0.72 | equal |
| 7 | `tr_A_v42_pred2` | 145.6 ± 13.6 | −5.1 | 0.47 | equal |
| 8 | `tr_A_v42_pred0` | 145.5 ± 8.1 | −5.2 | 0.27 | equal |
| 9 | `tr_A_v42_lmerge` (learned map merge) | 144.5 ± 4.6 | −6.2 | 0.14 | equal |
| 10 | `+v4A_std` (v4) | 143.2 ± 10.3 | −7.5 | (Welch 0.16) | – |
| 11 | `tr_A_v42_job0` | 141.1 ± 14.4 | −9.7 | 0.14 | equal |
| 12 | `tr_A_v42_pred3` | 140.9 ± 10.8 | −9.9 | 0.15 | equal |
| 13 | `tr_A_v42_noMap` (claims on, no map sharing; added by the user 2026-12-18) | 138.1 ± 10.4 | −12.6 | 0.077 | equal (5 of 6 seeds worse) |
| 14 | `tr_A_v42_int3` | 136.0 ± 14.0 | −14.7 | 0.048 | **WORSE** |
| 15 | `tr_A_v42_int0` | 135.7 ± 15.6 | −15.0 | 0.034 | **WORSE** |

Magnet3 stage 1: **STOP** (field corr 0.40 < 0.8, S5 77.6 < 134.1; seeds 88.4 / 103.6 / 40.7); stage 2 not run.

Reading: v4.2's gain over v4 comes from **map sharing** (noMap −12.6), not from the claim exchange (noCons +1.9) or more
rounds (K5 −0.3); the learned map merge does not beat freshest-wins (−6.2, n.s.). Of the coefficients only λ_int matters:
both 0 and 0.3 are significantly worse than 0.1, so the intent loss has a sweet spot near 0.1; λ_job and λ_pred are flat
within noise on 6 seeds (0.1 stays the default).

**Not repeated:** multi-invader map and mode B with several invaders (postponed for every version).

**Order** (suggested, under the shared lock, 3 at once):
1. 4, 5 and 6 (the consensus questions);
2. 9 (what the ctx is worth);
3. 3 and 10;
4. 7 and 8;
5. 11–13, which are evaluations only and need no training.

## Appendix A. Default hyperparameters

| Group | Value | Source |
|---|---|---|
| Arena | L = 6.5 m (2 sim), $\rho_o$ = 0.1 L, $r_c$ = 0.4 L, 145 steps, 5 actions | brief |
| Teams | training 3–5 fixed (brief: 2–4 with events); test S3–S5, D-sets | user / brief |
| Channel | loss $U(0,0.3)$, delay {0,1,2} per episode | brief |
| Network | H = 128, 4 heads, m = 3, $d_\psi$ = 8, q-read context 32 | brief / assumption |
| Consensus | K = 3, α = 0.7, ε = 0.5, $\varepsilon_{loc}$ = 0.5, $\tau_{exp}$ = 3, $T_r$ 1.0 → 0.3 linear | brief / assumption |
| Losses | $\lambda_a$ = 0.01, $\lambda_m$ = 0.001, $\lambda_c$ = 0.01, $\eta_H$ = 0.1, window T = 4, coherence off 4 steps after events, $\lambda_{bal}$ = 0.01, $\lambda_t$ = 0.01 | brief / user |
| Plan losses (new) | sharp, τ = 0, $\lambda_{div}$ 0.087 (A) / 0.10 (B), $\lambda_{cap}$ 0.024 / 0.029, cap 0.5, invader gate, warm-up 25 % | user, calibrated |
| Training | 7.5M steps (brief: 5M), 8 envs, RMSprop 3e-4 (α 0.99, ε 1e-5), batch 256, buffer 1e5, γ 0.99, clip 10, target every 200 updates, ε 1.0 → 0.05 exponential | brief / user |
| COPA | coach period 4, strategy 128, $\lambda_{VI}$ = 0.001, batch 512 | COPA |
| Mixer | hypernet hidden 128, embedding 128 | COPA |
| Mode B | 120°, 1.126 m (equal area), $p_d \sim U(0.7,1)$, $\sigma \sim U(0, 0.05L)$, delay 1–2, tracks 5 steps | brief / assumption |
| Evaluation | Val `val35` 200 episodes for selection; 1000 episodes per test set; greedy; bootstrap 10 000 | user |

## Appendix B. File map

| Topic | File |
|---|---|
| Environment, reward | `copa/environment/mpe84.py`, `dycon/env/dynamic_env.py`, `dycon/env/scenario.py` |
| Radio | `dycon/comm.py` |
| Mode B sensing | `dycon/env/sensing.py`, `docs/agent_perception.md` |
| DyCon agent / consensus / ψ read | `dycon/modules/agent.py`, `consensus.py`, `inbox_read.py`, `encoder.py` |
| DyCon losses and learner | `dycon/modules/losses.py`, `dycon/learner.py` |
| Baselines | `copa/modules/agent.py`, `coach.py`, `mixer.py`, `q_learner.py`, `dycon/baselines.py` |
| Configuration and schedules | `dycon/config/dycon.yaml`, `dycon/config.py` |
| Evaluation metrics | `dycon/eval_metrics.py`, `docs/eval_metrics.md` |
| DyCon v4.2 / v4.2 latent | `dycon42/explicit.py`, `agent.py`, `belief.py`, `install.py`, `paired.py`, `homogeneity.py`; configs `dycon42/config/v42.yaml`, `v42_obs02.yaml`, `v42_latent.yaml`; `docs/DYCON42_FEASIBILITY.md` |
| Magnet2 (standby) | `dycon_mag2/`, `r_evals/mag2_field_20261214/` |
| RAM guard | `scripts/host_ram_guard.sh` (host, 55 GiB), `scripts/ram_probe.sh` |
| Commands | `docs/COMMANDS.md` |
