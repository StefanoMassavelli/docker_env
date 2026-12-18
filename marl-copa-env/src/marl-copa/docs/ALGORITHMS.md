# How the algorithms work: COPA, A-QMIX, A-QMIX-full, DyCon v2, v4 and v4.2 (mode A)

*Written 2026-11-26 from the code in this repository. Every network is given as a **component card**: inputs, layers with dimensions, equations, output, parameter count (counted on the built models) and the code location. Paths are relative to `src/marl-copa/`.*

> **Status 2026-12-18 (reorganisation of 2026-12-17).** Kept as records, not runnable from the current tree:
> - **DyCon v5 (§10) is archived** (user 2026-12-17): its package is `archive/v5/dycon5/`, and v4.2 keeps only the parts
>   it builds on (`dycon42/v5_agent.py`, `dycon42/jobs.py`); a v5-only config is refused (`dycon42/install.py:158`).
>   v4.2 latent (§13) is archived with it (`archive/v5/v42_latent.yaml`; refused by `dycon42/agent.py:435-436`).
> - **The Mag packages are removed** (`dycon_mag1/`, `dycon_mag2/`, `dycon_mag3/`; still in git history). §11 stays as
>   the record of Mag1; the design is `archive/mag/MAGNET_IMPLEMENTATION.md` (moved from `docs/`). Mag1's intent label
>   lives on in v4.2 (`dycon42/install.py:12-14`).
> - **New: DyCon v4.3 (§15)**, v4.2 minus the learned response, with a fixed consensus rule and a proof.
>
> Result paths below are the pre-reorganisation ones (`results_v4/`, `results_v42/`, `results_v5/`, `results_mag1/`);
> their new places are listed in `scripts/oneoff/reorganize_20261217_dryrun.txt`.

**Contents**
0. [Notation and the task](#0-notation-and-the-task)
1. [Building blocks: Linear / MLP, masked MHA, GRU cell](#1-building-blocks)
2. [The QMIX mixer and TD learning (shared by A-QMIX, A-QMIX-full, DyCon)](#2-the-qmix-mixer-and-td-learning)
3. [A-QMIX](#3-a-qmix)
4. [A-QMIX-full](#4-a-qmix-full)
5. [COPA](#5-copa)
6. [DyCon v2, mode A](#6-dycon-v2-mode-a)
7. [DyCon v4, mode A](#7-dycon-v4-mode-a)
8. [Side by side](#8-side-by-side)
9. [Fair baselines: A-QMIX with memory and v4's communication](#9-fair-baselines-a-qmix-with-memory-and-v4s-communication)
10. [DyCon v5](#10-dycon-v5-no-task-specific-job-rules)
11. [DyCon_Mag1 (MAGNET)](#11-dycon_mag1-magnet-mode-a)
12. [DyCon_Umbra1 (UMBRA-lite V0), failed and deleted](#12-dycon_umbra1-umbra-lite-v0-mode-a)
13. [DyCon v4.2 latent (belief-row consensus)](#13-dycon-v42-latent-belief-row-consensus-mode-a)
14. [DyCon v4.2: v4's jobs with belief-row consensus](#14-dycon-v42-v4s-jobs-with-belief-row-consensus-mode-a)
15. [DyCon v4.3: v4.2 with a fixed, proven consensus rule](#15-dycon-v43-v42-with-a-fixed-proven-consensus-rule-mode-a)

---

## 0. Notation and the task

| Symbol | Meaning | Value |
|---|---|---|
| $B$ | batch (parallel environments, or replay windows) | 8 envs when acting; 256 windows per update (COPA 512) |
| $N$ | agent slots | 6 (3–5 active) |
| $\mathcal I_t$ | active agents at step $t$ | |
| $\lvert\mathcal A\rvert$ | actions: no-op, −x, +x, −y, +y | 5 |
| $H$ | hidden size of every network | 128 |
| $c_i$ | characteristics $[c_{i,r}, c_{i,g}, c_{i,b}, v_i]$; every network receives $c_i - 0.5$ | 4 |
| $K$ | consensus rounds per step (DyCon) | 3 |

**Raw observation arrays** (`dycon/env/dynamic_env.py: observe`).

| Array | Shape | Content |
|---|---|---|
| `o` | $[N, 14]$ | per agent: velocity (2), absolute position (2), held colour one-hot (4: none, r, g, b), last touched one-hot (6) |
| `e` | $[8, 7]$ | per landmark (0 home, 1–6 resources r g b r g b, 7 invader): position (2) + type one-hot (5) |
| `c` | $[N, 4]$ | characteristics |
| `m` = $M_i$ | $[N, N+8]$ | **local** visibility of agent $i$: 1 if the agent / landmark is within $\rho_o = 0.2$ sim |
| `ms` = $M^\ast$ | $[N, N+8]$ | **global** "exists" mask: used only by the mixer, COPA's coach and A-QMIX-full |

**Reward** (per step, summed over agents, `mpe84.Scenario.reward`):
- the invader reaches home: −4;
- an agent catches the invader: +4;
- an empty-handed agent picks up a resource of colour $k$: $+10\,c_{i,k}$;
- a loaded agent touches home: +1.

**Training constants shared by all methods.**
- Replay windows of $T+1 = 5$ consecutive steps; $\gamma = 0.99$.
- Target networks are refreshed every 200 updates.
- RMSprop, lr $3\cdot10^{-4}$, gradient-norm clip 10.
- ε-greedy per agent, exponential from 1 to 0.05 over training.
- 7.5M environment steps.

---

## 1. Building blocks

### 1.1 Linear layer and MLP
- $\mathrm{Linear}(a\to b)$: $y = Wx + b$ with $W\in\mathbb R^{b\times a}$, so $(a+1)\,b$ parameters (or $ab$ without bias).
- $\mathrm{MLP}(a\to h\to b)$: $\mathrm{Linear}(h\to b)\big(\mathrm{ReLU}(\mathrm{Linear}(a\to h)(x))\big)$. Every MLP in this repository has this two-layer form.

### 1.2 Masked multi-head attention (MHA)

**Card: `MHA(input_dim=128, hidden_dim=128, n_heads=4)`**, `copa/modules/attention.py: MHA` (DyCon uses the same math in `dycon/modules/encoder.py: MHA`).

| | |
|---|---|
| Purpose | each **agent** token attends over all tokens it may see; invisible tokens get exactly zero weight |
| Inputs | tokens $x \in \mathbb R^{B\times n\times 128}$ (the first $N$ are agents, then landmarks); mask $m\in\{0,1\}^{B\times N\times n}$ |
| Layers | `encode` = LeakyReLU → Linear(128→128); per head $h = 1..4$: $W_Q^h, W_K^h, W_V^h \in \mathbb R^{128\times128}$ (no bias) |
| Output | $[B, N, 128]$: one feature per agent |
| Parameters | $16\,512 + 4\cdot 3\cdot 128^2 = 213\,120$ |

$$
\tilde x = \mathrm{Linear}\big(\mathrm{LeakyReLU}(x)\big),\qquad
Q^h = \tilde x_{1:N} W_Q^h,\quad K^h = \tilde x W_K^h,\quad V^h = \tilde x W_V^h
$$

$$
A^h = \mathrm{softmax}_{\text{tokens}}\!\Big(\tfrac{Q^h (K^h)^\top}{\sqrt{128}}\Big)\odot m,\qquad
\beta^h = \frac{A^h}{\sum_{\text{tokens}} A^h + 10^{-12}},\qquad
\mathrm{MHA}(x, m) = \frac14\sum_{h=1}^4 \beta^h V^h .
$$

Softmax, then mask, then renormalise: this equals a softmax restricted to the visible tokens. With $m = M_i$ the output depends only on what agent $i$ sees. The 4 heads are **averaged**, not concatenated, so each head works in the full 128-dimensional space.

### 1.3 Local encoder (agent tokens → $e_i$)

**Card: token encoders + MHA + `personal`** (identical in A-QMIX, COPA's player, DyCon v2 and v4 in mode A; `copa/modules/agent.py`, `dycon/modules/encoder.py: LocalEncoder`)

| Step | Layer | Shapes |
|---|---|---|
| agent tokens | $x_l = \mathrm{Linear}(23\to128)\,[\,o_l;\ c_l-0.5;\ \mathrm{onehot}(a^{prev}_l)\,]$ | $[B, N, 23] \to [B, N, 128]$ |
| landmark tokens | $x_{N+k} = \mathrm{Linear}(7\to128)\, e_k$ | $[B, 8, 7] \to [B, 8, 128]$ |
| attention | $\bar x_i = \mathrm{MHA}(x, M_i)$ | $[B, N+8, 128] \to [B, N, 128]$ |
| `personal` | $e_i = \mathrm{MLP}(128\to128\to128)(\bar x_i)$ | $[B, N, 128]$ |

Parameters: $3\,072 + 1\,024 + 213\,120 + 33\,024 = 250\,240$.

**Note.** Agent $l$'s token contains $o_l$ (including its absolute position) and $c_l$. Agent $i$ reads it only if $M_i[l] = 1$.

### 1.4 GRU cell

**Card: `GRUCell(d_in → 128)`** (PyTorch `nn.GRUCell`). Input $x\in\mathbb R^{d_{in}}$, previous state $h\in\mathbb R^{128}$, output the new state $h'\in\mathbb R^{128}$:

$$
\begin{aligned}
r &= \sigma(W_{ir}x + b_{ir} + W_{hr}h + b_{hr}) &&\text{(reset gate)}\\
u &= \sigma(W_{iz}x + b_{iz} + W_{hz}h + b_{hz}) &&\text{(update gate)}\\
n &= \tanh\big(W_{in}x + b_{in} + r\odot(W_{hn}h + b_{hn})\big) &&\text{(candidate)}\\
h' &= (1-u)\odot n + u\odot h
\end{aligned}
$$

Parameters: $3\cdot128\,(d_{in}+128) + 6\cdot128$.

| Used in | $d_{in}$ | Input | Parameters |
|---|---|---|---|
| A-QMIX / COPA player | 128 | $e_i$ | 99 072 |
| DyCon v2 | 136 | $[e_i;\ \mathrm{onehot}(a^{prev}_i);\ z^{prev}_i]$ = 128 + 5 + 3 | 102 144 |
| DyCon v4 | 138 | $[e_i;\ \mathrm{onehot}(a^{prev}_i);\ z^{prev}_i]$ = 128 + 5 + 5 | 102 912 |
| DyCon role posterior | 128 | encoder output | 99 072 |

---

## 2. The QMIX mixer and TD learning

Used, **unchanged**, by A-QMIX, A-QMIX-full, DyCon v2 and DyCon v4 (`copa/modules/mixer.py: Mixer.forward`; DyCon calls it in `dycon/learner.py: _mix`). COPA uses the same mixing formula with different weight generators (§5.4). The mixer exists **only in training**. It sees the global state, which is allowed under centralised training with decentralised execution (CTDE).

### 2.1 Hypernetwork

**Card: `HyperNet`** (×4: one each for $W_1$, $b_1$, $w_2$, $b_2$)

| Step | Layer | Shapes |
|---|---|---|
| agent tokens | $\mathrm{Linear}(18\to128)\,[\,o_l;\ c_l-0.5\,]$ | $[B, N, 18] \to [B, N, 128]$ |
| landmark tokens | $\mathrm{Linear}(7\to128)\,e_k$ | $[B, 8, 128]$ |
| attention | $\mathrm{MHA}(x, M^\ast)$: **global** mask | $[B, N, 128]$ |
| head | $\mathrm{MLP}(128\to128\to128)$ | $\eta \in [B, N, 128]$ |

Parameters: $2\,432 + 1\,024 + 213\,120 + 33\,024 = 249\,600$ per hypernetwork, so **998 400** for the four.

### 2.2 Mixing, step by step with shapes

Inputs: the chosen agents' values $q_i = Q_i(\tau_i, a_i)$, as $q\in\mathbb R^{B\times N}$, and the active mask $\mathbb 1_i = \mathbb 1[\sum_k M^\ast_{ik} > 0]$.

| Step | Equation | Shape |
|---|---|---|
| 1. weights | $\eta^{W_1}, \eta^{b_1}, \eta^{w_2}, \eta^{b_2}$ from the four hypernetworks | each $[B, N, 128]$ |
| 2. positivity | $W_1[i] = \mathrm{softmax}_{128}(\eta^{W_1}_i)\,\mathbb 1_i$, $\quad \hat w_2[i] = \mathrm{softmax}_{128}(\eta^{w_2}_i)\,\mathbb 1_i$ (softmax over the **128 units**, not over agents) | $[B, N, 128]$ |
| 3. average over active agents | $b_1 = \frac1{\lvert\mathcal I\rvert}\sum_{i\in\mathcal I}\eta^{b_1}_i$, $\quad w_2 = \frac1{\lvert\mathcal I\rvert}\sum_{i\in\mathcal I}\hat w_2[i]$, $\quad b_2 = \frac1{128}\mathbf 1^\top\frac1{\lvert\mathcal I\rvert}\sum_{i\in\mathcal I}\eta^{b_2}_i$ | $[B,128]$, $[B,128]$, $[B]$ |
| 4. hidden layer | $y = \mathrm{ELU}\big(\sum_{i} q_i\, W_1[i] + b_1\big)$, i.e. $q\,[B,1,N] \cdot W_1\,[B,N,128] \to [B,1,128]$ | $[B, 128]$ |
| 5. output | $Q_{tot} = y^\top w_2 + b_2$, i.e. $[B,1,128]\cdot[B,128,1]\to[B]$ | $[B]$ |

$$
\boxed{\,Q_{tot} = w_2^\top\,\mathrm{ELU}\Big(\sum_{i\in\mathcal I} q_i\, W_1[i] + b_1\Big) + b_2\,}
$$

**Why it is monotonic.** $W_1[i]\ge 0$ and $w_2 \ge 0$ (softmax outputs), and ELU is increasing. So

$$
\frac{\partial Q_{tot}}{\partial q_i} = \sum_{u=1}^{128} w_{2,u}\,\mathrm{ELU}'(\cdot)_u\, W_1[i]_u \;\ge\; 0 .
$$

Raising one agent's $q_i$ never lowers $Q_{tot}$. Therefore $\arg\max_{\mathbf a} Q_{tot} = (\arg\max_{a_i} Q_i)_i$, and every agent can act greedily on its own $Q_i$ at execution time, with no mixer.

**Why team size does not matter.**
- Each $W_1[i]$ row sums to 1. $w_2$ is an average of rows that each sum to 1, so it also sums to 1.
- $b_1$ and $b_2$ are averages over the active agents.
- So adding an agent adds one term $q_i W_1[i]$ but does not rescale the weights.

### 2.3 TD learning (one update)

1. Sample $B = 256$ windows $(s_0..s_4)$.
2. Unroll the online agents over $t = 0..3$ and the target agents over $t = 0..4$:
   - A-QMIX / COPA start each window from a zero memory;
   - DyCon starts from the state stored with the window and re-runs its consensus.
3. Compute the loss:

$$
y_t = r_t + \gamma\, \bar Q_{tot}\Big(s_{t+1},\ \big\{\max_a \bar Q_i(\tau_{i,t+1}, a)\big\}_i\Big),\qquad
\mathcal L_{TD} = \frac1{4B}\sum_b\sum_{t=0}^{3}\big(Q_{tot}(s_t,\mathbf a_t) - y_t\big)^2 .
$$

- There is no terminal mask: windows never cross an episode end (145 steps).
- There is no double-Q.
- $\bar\cdot$ denotes the target networks.

---

## 3. A-QMIX

Code: `copa/modules/agent.py: Agent` with method `aqmix`, learner `copa/modules/q_learner.py: QLearner`.

**Per step, agent $i$:**

| Step | Equation | Shape |
|---|---|---|
| encode | $e_{i,t} = \mathrm{personal}(\mathrm{MHA}(x_t, M_{i,t}))$ (§1.3) | $[B,N,128]$ |
| memory | $g_{i,t} = \mathrm{GRUCell}(128\to128)(x{=}e_{i,t},\ h{=}\hat g_{i,t})$ | $[B,N,128]$ |
| Q-head | $Q_{i,t} = \mathrm{MLP}(128\to128\to5)(g_{i,t})$ | $[B,N,5]$ |
| action | ε-greedy on $Q_{i,t}$ | $[B,N]$ |

**Upstream memory quirk.** `Agent.q()` returns the attention feature $e_{i,t}$, not the GRU output, as the next hidden state. So $\hat g_{i,t} = e_{i,t-1}$ and

$$
Q_{i,t} = \mathrm{MLP}\big(\mathrm{GRU}(e_{i,t},\ e_{i,t-1})\big):
$$

the agent has **one step of memory**. In training each window starts from $\hat g = 0$. A layer `fc1` (Linear 128→128) is computed but never used.

**Parameters:** agent 383 006 (encoder 250 240, GRU 99 072, Q-head 17 157, the unused `fc1` 16 512, fixed action embedding 25); mixer 998 400.

**Loss:** $\mathcal L_{TD}$ only (§2.3). **Communication:** none (M7 = 0 bytes per step).

---

## 4. A-QMIX-full

The networks, loss and mixer are identical to A-QMIX. The only change is the mask: $M^\ast$ replaces $M_i$ in the encoder:
- when acting (`dycon/rollout.py: CopaPolicy.act`, line 165);
- in the stored replay windows (`m_used`), so training also uses it.

Every agent sees every entity: all landmarks, every agent's position and characteristics. It is an **observability oracle**: "the same network with perfect information". It does not communicate.

---

## 5. COPA

Code: `copa/modules/coach.py: Coach, VI`, `copa/modules/agent.py: Agent` (method `aqmix+coach+vi`), `copa/modules/q_learner.py`.

### 5.1 Coach (centralised, sees the full state)

**Card: `Coach`**

| Step | Layer | Shapes |
|---|---|---|
| agent tokens | $\mathrm{Linear}(18\to128)\,[\,o_l;\ c_l-0.5\,]$ | $[B,N,128]$ |
| landmark tokens | $\mathrm{Linear}(7\to128)\,e_k$ | $[B,8,128]$ |
| attention | $h^c_i = \mathrm{MHA}(x, M^\ast)_i$ | $[B,N,128]$ |
| mean | $\mu_i = \mathrm{Linear}(128\to128)(h^c_i)$ | $[B,N,128]$ |
| log-variance | $\log\sigma_i^2 = \mathrm{clip}(\mathrm{Linear}(128\to128)(h^c_i), -10, 0)$ | $[B,N,128]$ |
| strategy | $z_i = \mu_i + \sigma_i\odot\epsilon,\ \epsilon\sim\mathcal N(0, I)$ (reparameterised) | $[B,N,128]$ |

Parameters: 249 600.

**Schedule.**
- $z$ is recomputed every 4 steps ($t \bmod 4 = 0$) and broadcast to the active agents, with no loss and no range limit.
- Training uses the sample $z$; evaluation uses $\mu$ (zeroed for inactive slots).
- Between broadcasts each agent keeps its last $z$.

### 5.2 Player

The A-QMIX agent (§3, same memory quirk), with the strategy appended before the Q-head:

$$
Q_{i,t} = \mathrm{MLP}(256\to128\to5)\big([\,g_{i,t};\ z_i\,]\big).
$$

Parameters: 399 390 (the Q-head is 33 541 instead of 17 157).

### 5.3 Variational regulariser (VI)

**Card: `VI`** (posterior $q_\xi(z\mid\text{agent } i\text{'s own step})$)

| Step | Layer | Shapes |
|---|---|---|
| agent tokens | $\mathrm{Linear}(23\to128)\,[\,o_l;\ c_l-0.5;\ \mathrm{onehot}(a_{l,t})\,]$ (the action **taken** at $t$) | $[B,N,128]$ |
| landmark tokens | $\mathrm{Linear}(7\to128)\,e_k$ | |
| attention | $\mathrm{MHA}(x_t, m_t)$ with $m_0 = M^\ast$ (the coach's view at the window start) and $m_t = M_i$ for $t\ge1$ | $[B,N,128]$ |
| posterior | $\mu^\xi = \mathrm{MLP}(128\to128\to128)$, $\log\sigma^{\xi2} = \mathrm{clip}(\mathrm{MLP}(128\to128\to128), -10, 0)$ | $[B,N,128]$ |

Parameters: 283 289.

There is **no recurrence**: each step $t = 0..3$ gives its own Gaussian. The loss asks each of them to recover the window-start strategy:

$$
\mathcal L_{VI} = -\,\mathrm{mean}_{i}\ \sum_{t=0}^{3} \mathrm{clip}\Big(\log \mathcal N\big(z_{i,t_0};\ \mu^\xi_{i,t}, \sigma^{\xi2}_{i,t}\big), -1000, 0\Big)
$$

(the log-density is summed over the 128 dimensions). Upstream detail: the agent selection `ms_0[:,0]` keeps the windows in which slot 0 is active, and then all slots of those windows.

### 5.4 Coach mixer and loss

**Card: coach mixer** (`Mixer.coach_forward`): four $\mathrm{MLP}(128\to128\to128)$, one per weight ($W_1, b_1, w_2, b_2$), applied to the coach features $h^c_{i,t} = $ `coach.encode` $(s_t)$ at **every** step. The same steps 2–5 as §2.2 follow. Parameters: 132 096.

**One update.**
- The coach computes $z_{t_0}$ **with gradient** at the window start, and the players use it for all 4 steps.
- The target players use the target coach's $z$: at $t_0$ for steps 1–3, and recomputed at step 4.

$$
\mathcal L_{COPA} = \mathcal L_{TD} + \lambda_{VI}\,\mathcal L_{VI} - \frac{\lambda_{VI}}{10}\,\mathrm{clip}\big(\mathcal H(\mathcal N(\mu,\sigma^2)), 0, 10\big),\qquad \lambda_{VI} = 10^{-3}.
$$

- **Gradient paths:** the TD gradient reaches the coach twice, through $z$ (players) and through $h^c$ (mixer weights).
- **Optimisers:** two RMSprop optimisers (players + mixer; coach + VI), each clipped at 10.
- **Batch:** 512 windows (COPA's rule $256\cdot 8/4$).
- **Not used:** the "imaginary" AI-QMIX loss in `q_learner.py` is active only for method names containing `aiqmix`, and none of ours do.

**Communication.** A downlink of $n_t(1 + 128)$ floats every 4 steps, about 658 bytes per step on S5.

---

## 6. DyCon v2, mode A

Code: `dycon/modules/agent.py: DyConAgent.forward_step`, `dycon/modules/consensus.py: PlanConsensus`, `dycon/modules/inbox_read.py`, `dycon/learner.py`. Settings: those of the v2 runs (`tr_A_abl_noplan`): $m = 3$ latent roles, $d_\psi = 8$, `q_read_psi` on, `invader_psi` off, $\lambda_{div} = \lambda_{cap} = 0$.

**The idea.**
- Each agent $i$ keeps its **own copy** of a plan matrix $L_i \in \mathbb R^{N\times m}$: row $j$ holds $i$'s logits for agent $j$'s role.
- In $K$ radio rounds per step, neighbours exchange copies and average them, so copies of the same row converge.
- Agent $i$ acts on its own row $z_i = \mathrm{softmax}(L_i[i]/T_r)$.
- No component ever sees the global state, except the mixer in training.

### 6.1 One step of agent $i$

**Step 1: encode and summarise.**
- $e_i$ = the local encoder of §1.3 (250 240 parameters), with $c - 0.5$ in the agent tokens.
- **Card $W_\psi$:** $\psi_i = \mathrm{Linear}(128\to8)(e_i)$, 1 032 parameters. A learned 8-number summary; it is the only observation content that is ever sent.

**Step 2: bookkeeping (`prepare`).** State carried per agent:

| State | Shape | Content |
|---|---|---|
| $L$ | $[N, N, 3]$ | the plan copy |
| `known` | $[N, N]$ | rows held |
| `age` | $[N, N]$ | steps since row $j$ was last refreshed |
| `cc`, `cpsi` | $[N, N, 4]$, $[N, N, 8]$ | cache of the $(c_j, \psi_j)$ last received **directly** from $j$ |
| `hc` | $[N, N]$ | cache valid |
| $h$, $z$, $a$ | | memory, previous role distribution, previous action |

Each step:
- all held rows age by 1;
- the own row is always held, with age 0 and the own $(c_i, \psi_i)$ cached;
- an agent that left or just joined starts from an empty copy.

**Step 3: initial plan with g_θ.**

**Card $g_\theta$** (`PlanConsensus.g_theta`, the proposal network)

| | |
|---|---|
| Purpose | agent $i$'s fresh **opinion of agent $j$'s role**, from what $i$ sees and what $j$ reported |
| Input | $[\,e_i\ (128);\ c_j - 0.5\ (4);\ \psi_j\ (8)\,] \in \mathbb R^{140}$, for every pair $(i, j)$: a tensor $[B, N, N, 140]$ (columns 0–127 $e_i$, 128–131 $c_j$, 132–139 $\psi_j$) |
| Layers | $\mathrm{Linear}(140\to128)$ → ReLU → $\mathrm{Linear}(128\to3)$ |
| Output | $g_{ij} \in \mathbb R^3$ (role logits), tensor $[B, N, N, 3]$ |
| Parameters | 18 435 |

$$
L^{(0)}_i[j] =
\begin{cases}
\alpha\,L^{(K,\,t-1)}_i[j] + (1-\alpha)\, g_\theta(e_i, c_j, \psi_j) & \text{if row $j$ is held and $(c_j,\psi_j)$ is cached}\\
L^{(K,\,t-1)}_i[j] & \text{if row $j$ is held only through relays}
\end{cases}
\qquad \alpha = 0.7 .
$$

**How to read g_θ.**
- Row $j$ of $i$'s copy is $i$'s *opinion* of $j$. It is built from $i$'s own view $e_i$ and from $j$'s characteristics and summary.
- Agent $i$'s own row starts from $g_\theta(e_i, c_i, \psi_i)$. Teammate $l$'s copy of row $i$ starts from $g_\theta(e_l, c_i, \psi_i)$: what $l$, from where it stands, thinks $i$ should do.
- **The consensus is the only path by which teammates' opinions about $i$ reach $z_i$.**
- Everything is differentiable. $g_\theta$ learns from:
  - the TD loss through $z_i$ and the Q-head;
  - the TD loss through the rows it sent to others, which are averaged into their own rows;
  - $\mathcal L_{acc}$, $\mathcal L_{MI}$, $\mathcal L_{coh}$ and $\mathcal L_{bal}$ (§6.2).

**Step 4: $K = 3$ consensus rounds.** In round $k$ agent $l$ broadcasts $\mu^{(k)}_l = (l,\ c_l,\ \psi_l,\ L^{(k)}_l,\ \text{known}_l,\ \text{age}_l,\ \text{alive}_l)$. Agent $i$ receives it from step $t - d$ ($d \in \{0,1,2\}$, the episode's delay) iff $\mathrm{link}^{(k)}[i,l] = 1$: in range $r_c = 0.8$ and not dropped, which happens with the episode's loss probability $p\sim U(0, 0.3)$.

**Card: consensus attention** (`PlanConsensus.scores`, `masked_weights`)

| | |
|---|---|
| Query | $\mathrm{Linear}(128\to128)(e_i)$ split into 4 heads of 32 (16 512 parameters) |
| Key | $\mathrm{Linear}(12\to128)([\,c_l;\ \psi_l\,])$ split into 4 heads of 32 (1 664 parameters) |
| Output | weights $w_{ilj}$, $[B, N, N, N]$ (receiver, sender, row) |

$$
s^h_{il} = \frac{\big(W^h_q e_i\big)^\top W^h_k[c_l;\psi_l]}{\sqrt{32}},\qquad
\mathcal M_{ilj} = \mathrm{link}^{(k)}[i,l]\cdot\mathrm{alive}_l\cdot\mathrm{known}_l[j],
$$

$$
w_{ilj} = \frac14\sum_{h=1}^4 \frac{\exp(s^h_{il})\,\mathcal M_{ilj}}{\sum_{l'}\exp(s^h_{il'})\,\mathcal M_{il'j}},\qquad
\bar L_i[j] = \sum_l w_{ilj}\, L^{(k)}_l[j].
$$

The weights are **renormalised per row $j$** over the senders that hold row $j$. There are no values to learn: the averaged quantity is the plan itself.

**Update** of every row that somebody sent (rows nobody sent are unchanged):

$$
L^{(k+1)}_i[j] = (1-\varepsilon)\,B_i[j] + \varepsilon\,\bar L_i[j],\qquad
B_i[j] = \begin{cases}
L^{(k)}_i[j] & \text{row already held}\\
0 & \text{new row, heard directly from $j$ (uniform start)}\\
\bar L_i[j] & \text{new row, heard only through a relay}
\end{cases}
\qquad \varepsilon = 0.5,
$$

then local evidence on the own row:

$$
L^{(k+1)}_i[i] \mathrel{+}= \varepsilon_{loc}\, f_{loc}(e_i),\qquad \varepsilon_{loc} = 0.5 .
$$

**Card $f_{loc}$:** $\mathrm{MLP}(128\to128\to3)$, 16 899 parameters.

**Ages and expiry.**
- A direct message from $j$ sets $\mathrm{age}_i[j] = 0$. A relayed copy gives $\min(\mathrm{age}_i[j],\ \min_l \mathrm{age}_l[j] + 1)$.
- A direct message also refreshes the cache $(c_j, \psi_j)$.
- After the $K$ rounds, rows with age $> 3$ are dropped. This is how a leaver disappears.

**Worked example (one row, one round).** Agent 1 holds row 3 with logits $(2, 0, 0)$. It hears agents 2 and 4, whose copies of row 3 are $(0, 2, 0)$ and $(0, 0, 2)$, with attention weights 0.75 and 0.25. Then $\bar L_1[3] = (0, 1.5, 0.5)$ and $L_1[3] \leftarrow 0.5\,(2,0,0) + 0.5\,(0,1.5,0.5) = (1, 0.75, 0.25)$. After a few rounds all copies of row 3 approach a common value, weighted towards the senders the receiver trusts.

**Step 5: joiner's memory.** A newly active agent starts its GRU from its neighbours' summaries.

**Card $\phi_w$:** $\mathrm{MLP}(8\to128\to128)$, 17 664 parameters.

$$
h^{prev}_i = \phi_w\Big(\sum_l w_{il}\,\psi_l\Big)\quad(\text{round-0 attention weights over the senders it heard}).
$$

**Step 6: plan, memory, action.**

$$
P_i[j] = \mathrm{softmax}\big(L^{(K)}_i[j]\,/\,T_r\big),\qquad z_i = P_i[i] \in \Delta^3,\qquad T_r: 1.0 \to 0.3 \ \text{(linear over training)},
$$

$$
h_i = \mathrm{GRUCell}(136\to128)\big([\,e_i;\ \mathrm{onehot}(a^{prev}_i);\ z^{prev}_i\,],\ h^{prev}_i\big)\quad(\text{carried across steps: real memory}).
$$

**Card: ψ reader** (`PsiReader`, `--q-read-psi`, on in v2)

| | |
|---|---|
| Purpose | let the Q-head read the teammates' summaries heard **this** step |
| Inputs | $h_i$ $[B,N,128]$; $[c_l;\psi_l]$ $[B,N,12]$ of the senders heard in any round |
| Layers | query $\mathrm{Linear}(128\to32)$, key $\mathrm{Linear}(12\to32)$, value $\mathrm{Linear}(12\to32)$; 4 heads of 8 |
| Output | context $\kappa_i \in \mathbb R^{32}$ (heads concatenated); $\kappa_i = 0$ if nobody was heard |
| Parameters | 4 960 |

$$
\beta^h_{il} = \mathrm{softmax}_{l\in\text{heard}(i)}\Big(\frac{(W^h_q h_i)^\top W^h_k[c_l;\psi_l]}{\sqrt 8}\Big),\qquad
\kappa_i = \big\Vert_{h=1}^4 \sum_l \beta^h_{il}\, W^h_v[c_l;\psi_l].
$$

**Card: Q-head** (`q_head` + `q_ctx`)

| Layer | Shape | Parameters |
|---|---|---|
| $\mathrm{Linear}(135\to128)$ on $[\,h_i\ (128);\ z_i\ (3);\ c_i - 0.5\ (4)\,]$ | → 128 | 17 408 |
| $W_{ctx} = \mathrm{Linear}(32\to128)$, **no bias**, on $\kappa_i$ (added before the ReLU) | → 128 | 4 096 |
| ReLU → $\mathrm{Linear}(128\to5)$ | → 5 | 645 |

$$
Q_i = W_2\,\mathrm{ReLU}\big(W_1[\,h_i;\ z_i;\ c_i - 0.5\,] + b_1 + W_{ctx}\,\kappa_i\big) + b_2 .
$$

Because $W_{ctx}$ has no bias, an agent that heard nobody gets exactly the plain Q-head.

**Reconnection rule (execution only, mode A).** An agent that has received no message for more than 3 steps gets a bonus towards home:

$$
Q_i(a) \mathrel{+}= 0.5\,\big(\max_{a'} Q_i - \min_{a'} Q_i\big)\cos\angle(u_a, -p_i).
$$

### 6.2 Training (`dycon/learner.py: loss_terms`)

The learner **re-runs every consensus round of every step of the window**. It starts from the state stored at the window start (plan copies, ages, caches, $h$, $z^{prev}$) and the stored messages of the 2 previous steps, which it needs for the delay. The target agent re-runs its own consensus the same way. The mixer is the A-QMIX mixer of §2, on the global state.

$$
\mathcal L = \mathcal L_{TD} + 0.01\,\mathcal L_{acc} + 0.001\,\mathcal L_{MI} + 0.01\,\mathcal L_{coh} + 0.01\,\mathcal L_{bal}\qquad(+\,0.01\,\mathcal L_{target},\ \text{diagnostic only})
$$

| Term | Definition |
|---|---|
| $\mathcal L_{TD}$ | §2.3 |
| $\mathcal L_{acc}$ (agreement) | mean over connected pairs $(i,l)$ (true graph $G_t$, training only) and rows $j$ held by both of $\mathrm{JS}\big(P_i[j]\,\Vert\,P_l[j]\big)$ |
| $\mathcal L_{MI}$ (role ↔ behaviour) | $-\log q_\phi(\hat z_i \mid \text{steps } 1..4 \text{ of } i) - 0.1\,\mathcal H(z_i)$ at the window start; $\hat z_i$ = straight-through Gumbel one-hot of $L_i[i]/T_r$ |
| $\mathcal L_{coh}$ (stability) | mean of $\mathrm{KL}(z_{i,t}\,\Vert\, z_{i,t-1})$; off for 4 steps after a join or leave, and at the step agent $i$ picks up or delivers |
| $\mathcal L_{bal}$ (team spread) | $-\mathcal H\big(\frac1n\sum_i z_i\big)$ at the window start |
| $\mathcal L_{target}$ | cross-entropy of a read-only colour head on detached $[h_i; z_i; c_i]$; it never changes the policy |

**Card: role posterior $q_\phi$** (`RolePosterior`, 349 699 parameters)
- Its own local encoder (§1.3; tokens contain the action taken at that step).
- A $\mathrm{GRUCell}(128\to128)$ over steps $1..4$, starting from zero.
- $\mathrm{Linear}(128\to3)$ → role logits $[B, N, 3]$.

**Card: diagnostic colour head** (`TargetHead`, 17 924 parameters): $\mathrm{MLP}(135\to128\to4)$ on $\mathrm{sg}([h_i; z_i; c_i])$, giving logits over {red, green, blue, none}.

**Parameters.**
- Agent: 469 623. This includes the encoder (250 240), consensus (72 206: $W_\psi$, $g_\theta$, $f_{loc}$, $\phi_w$, query, key), GRU (102 144), Q-head (18 053), ψ reader + $W_{ctx}$ (9 056) and the diagnostic head (17 924).
- Mixer: 998 400. Posterior: 349 699.

**Communication (M7).** 4 bytes × $K$ × $\sum_{i}(1 + d_c + d_\psi + m\,\lvert S_i\rvert)$, where $S_i$ is the set of rows agent $i$ holds. With 5 agents each holding 5 rows: $4\cdot3\cdot5\cdot(1+4+8+15) = 1680$ bytes per step (v1.5, same message format, measured 1 638 on S5).

---

## 7. DyCon v4, mode A

Code: `dycon4/agent.py: V4Agent`, `dycon4/consensus.py: V4Consensus`, `dycon4/tasks.py`. Design: `dycon4/README.md`.

**What changes from v2.**
- The plan is over $m = 5$ **job types**: $t = 0$ harvest red, 1 harvest green, 2 harvest blue, 3 intercept, 4 scout.
- ψ is an **explicit shared map** instead of a learned summary.
- $g_\theta$ becomes a **per-job scorer** fed with map features.
- The agreed plan is **decoded into one target**.
- The Q-head reads $[h; z; \tau]$, with no message and no $c$.

### 7.1 One step of agent $i$

**Step 1: encode, with no characteristics.** The local encoder of §1.3 with $c$ **replaced by zeros** in every agent token (`v4.c_in_encoder: false`). So $e_i$ and $h_i$ carry no characteristics.

**Step 2: the map memory** (`tasks.observe`). $M_i \in \mathbb R^{8\times5}$: one row per landmark $k$, with fields (info, present, $x$, $y$, age). The tensor is $[B, N, 8, 5]$. It is not learned; every operation is a fixed rule. Each step:
1. **Age:** age ← age + 1 on known entries.
2. **Invader prediction:** a remembered, present invader moves 0.05 sim straight to home, $p \leftarrow p - 0.05\,p/\lVert p\rVert$. At $\lVert p\rVert \le 0.12$ (the breach distance) it is marked absent.
3. **Expiry:** an entry is dropped after its time to live: present resource 60 steps, present invader 30, an "absent" fact 10. Home never expires.
4. **Own sighting:** every landmark visible in $M_i$ is written as (1, 1, its position, 0).
5. **Seen-empty:** a remembered present landmark within $\rho_o - 0.02$ of the agent that is *not* visible is marked absent, with age 0. This is how "the resource was taken" is noticed.
6. **Home:** always known, at the origin.

**Step 3: explicit ψ (46 numbers, no learned $W_\psi$).**

$$
\psi_i = \big[\, p_i\ (2);\ \mathrm{onehot}(\text{held colour})\ (4);\ \mathrm{vec}(M_i)\ \text{with age}/10\ (40) \,\big].
$$

**Step 4: initial plan with the per-job scorer.**

**Card $g_\theta$** (v4, `V4Consensus.proposal`)

| | |
|---|---|
| Purpose | agent $i$'s score for "agent $j$ does job $t$", for all $i$, $j$ and the 5 job types |
| Inputs | $e_i$ $[B,N,128]$; cached $c_j - 0.5$ $[B,N,N,4]$; features $f_{ijt}$ $[B,N,N,5,12]$ |
| Layers | $W_e = \mathrm{Linear}(128\to128)$ **with** bias $b_1$; $W_c = \mathrm{Linear}(4\to128)$ no bias; $W_f = \mathrm{Linear}(12\to128)$ no bias; sum → ReLU → $\mathrm{Linear}(128\to1)$ ($w_2$, $b_2$) |
| Output | $s_{ijt}$, tensor $[B, N, N, 5]$ (one logit per job) |
| Parameters | 16 512 + 512 + 1 536 + 129 = **18 689** |

$$
s_{ijt} = w_2^\top\,\mathrm{ReLU}\big(W_e e_i + b_1 + W_c\,c_j + W_f\,f_{ijt}\big) + b_2 .
$$

**One scorer is shared by all job types.** What differs between jobs is the feature vector $f_{ijt}$, which includes the job one-hot. So the jobs are interchangeable instances of one scoring rule, and the network size does not grow with the number of jobs. The three terms are computed once each and broadcast: $W_e e_i$ over $(j, t)$, $W_c c_j$ over $t$.

**The 12 features $f_{ijt}$** (`tasks.proposal_features`), from $i$'s map and $j$'s cached $\psi_j$ (its position $p_j$ and held colour):

| Column | Harvest colour $t$ (0–2) | Intercept (3) | Scout (4) |
|---|---|---|---|
| 0 | present instances of colour $t$ in $i$'s map / 2 | invader present | 0 |
| 1 | distance from $p_j$ to the nearest one | distance from $p_j$ to the invader | $\lvert\,\lVert p_j\rVert - 0.7\,\rvert$ (distance to the guard ring) |
| 2 | its age / 10 | invader age / 10 | share of landmarks $i$ knows nothing about |
| 3–7 | job one-hot | job one-hot | job one-hot |
| 8 | $j$'s skill for colour $t$ ($c_{j,t} - 0.5$) | $j$'s speed | $j$'s speed |
| 9 | $j$ carrying | $j$ carrying | $j$ carrying |
| 10 | $j$ carries colour $t$ | 0 | 0 |
| 11 | any information about colour $t$ | any information about the invader | 1 |

**Where $c$ enters.**
- Twice in the scorer: $W_c c_j$ (all four characteristics) and column 8 (the characteristic that matters for job $t$).
- In the attention keys and in the messages.
- **Not** in the encoder, the GRU or the Q-head. The mixer and the diagnostic head still read $c$, but they never act.

$$
L^{(0)}_i[j] = \alpha\,L^{(K,\,t-1)}_i[j] + (1-\alpha)\, s_{ij\cdot}\qquad\text{(rows with a cached contact, as in v2)}.
$$

**Step 5: $K = 3$ rounds, as in v2, plus the map merge.**
- The averaging, local term, ages and expiry are those of §6.1.
- $f_{loc}$ is $\mathrm{MLP}(128\to128\to5)$ (17 157 parameters).
- The attention key is $\mathrm{Linear}(50\to128)([c_l;\psi_l])$ (6 528 parameters).
- **After every round** agent $i$ merges the maps it received directly (`tasks.merge`; switch `v4.share_map`). For each landmark $k$ it adopts the sender's entry with the smallest $\mathrm{age}_l[k] + d$ if that is fresher than its own. A received invader is advanced by $d$ steps.
- The next round sends the merged map, so information travels up to $K$ hops per step.

**Step 6: masked plan.**

$$
P_i[j] = \mathrm{softmax}\big(L^{(K)}_i[j]/T_r \ \text{over the available jobs}\big),\qquad z_i = P_i[i]\in\Delta^5 .
$$

Availability $A_i[j,t]$ (`tasks.availability`):
- **harvest $t$:** a present resource of colour $t$ is in $i$'s map, or $j$ carries colour $t$;
- **intercept:** the invader is present in $i$'s map. This holds **also while $j$ carries**: in this environment a carrying agent can catch the invader and keep its load;
- **scout:** always.

**Step 7: decoding the plan into one target** (`tasks.decode_targets`). Deterministic and not learned; **positions are never averaged**. Agent $i$ uses its own copy $P_i$, its map and the cached $(p_j, \text{held}_j)$:
1. **Agreed jobs:** $a_{ij} = \arg\max_t P_i[j, t]$ for every row $j$ heard directly. $i$'s own job is $a_{ii}$.
   - **Job exploration (v4.2, training only):** with probability ε (the action-exploration schedule), $a_{ii}$ is replaced by a job drawn **uniformly among the available ones**. Sampling from the plan row would not explore once the row is saturated.
   - The random numbers come from a hash of a seed carried in the state, so the learner replays the same draws.
   - Evaluation uses ε = 0.
2. **Harvest colour $t$.**
   - If $i$ is carrying, the target is home.
   - Otherwise the not-carrying agents agreed on $t$ are matched to the present resources of colour $t$ (at most 2) by **greedy nearest pairs**: take the shortest (agent, resource) distance, remove both, take the next shortest. Ties go to the lower id.
   - $i$ gets its matched resource; if left out, its nearest one.
3. **Intercept:** the invader position predicted one step ahead.
4. **Scout:** the scouts $i$ knows of, ranked by id ($r$ = rank, $n_s$ = count), guard $0.7\,(\cos\tfrac{2\pi r}{n_s}, \sin\tfrac{2\pi r}{n_s})$ on a ring around home.
5. **Target features** (5 numbers): $\tau_i = [\,\text{target} - p_i\ (2);\ \lVert\text{target} - p_i\rVert;\ \text{target known};\ \text{target age}/10\,]$.

**Worked example.** Agents 1 at $(0.5, 0)$ and 2 at $(0, 0.5)$, both empty-handed and both agreed on "harvest red". Reds at $(0.6, 0)$ and $(0, 0.9)$. The pair distances are 0.10 (1 → red A), 0.40 (2 → red B), 1.03 (1 → red B) and 0.78 (2 → red A). Greedy matching takes 0.10 first (agent 1 → red A), then the only remaining pair (agent 2 → red B). So $\tau_1 = (0.1, 0, 0.1, 1, 0)$ and $\tau_2 = (0, 0.4, 0.4, 1, 0)$. Agent 2 runs the same rule on its own copy and map; if both copies agree, both reach the same assignment with no message about it.

**Step 8: memory and action.**

$$
h_i = \mathrm{GRUCell}(138\to128)\big([\,e_i;\ \mathrm{onehot}(a^{prev}_i);\ z^{prev}_i\,],\ h^{prev}_i\big),\qquad h^{prev} = 0 \ \text{for a joiner}.
$$

**Card: Q-head** (`V4Agent.q_head`)

| | |
|---|---|
| Input | $[\,h_i\ (128);\ z_i\ (5);\ \tau_i\ (5)\,] \in \mathbb R^{138}$ |
| Layers | $\mathrm{Linear}(138\to128)$ → ReLU → $\mathrm{Linear}(128\to5)$ |
| Output | $Q_i \in \mathbb R^5$ |
| Parameters | 18 437 |

There is no ψ reader and no $c$ input. Shared information reaches the action **only** through $z_i$ and $\tau_i$. The reconnection rule of §6.1 still applies at execution.

### 7.2 Training

- The same learner as v2 (§6.2): re-run of the consensus and map over the window, the A-QMIX mixer on the global state.
- Losses: $\mathcal L_{TD} + 0.01\,\mathcal L_{acc} + 0.001\,\mathcal L_{MI} + 0.01\,\mathcal L_{coh} + 0.1\,\mathcal L_{job}$ (+ diagnostic $\mathcal L_{target}$). **$\mathcal L_{bal}$ is off**: jobs have a meaning, so they need not be spread evenly.
- **Gradient paths:** the map, ψ, availability and decoding are fixed rules with no parameters. The TD gradient reaches the scorer, $f_{loc}$ and the attention through $z_i$ (Q-head and GRU input) and through the averaged rows. $\tau_i$ is an input feature, not differentiated.
- **Value-guided job loss** (v4.2). TD alone never rewards choosing a better job; the first v4 campaign collapsed to "scout" for everyone. So for each job $t$ the target it *would* give, $\tau_t$, is decoded separately (`tasks.candidate_taus`, $[B, N, 5, 5]$), and the detached critic scores it:

$$
V_i(t) = \max_a Q_i\big([\,h_i;\ z_i;\ \tau_t\,]\big),\qquad
q_i = \mathrm{softmax}_{t\in\text{avail}}\big(V_i(t)/\beta\big),\qquad
\mathcal L_{job} = -\sum_{t\in\text{avail}} \mathrm{sg}\big(q_i(t)\big)\,\log P_i[i,t],\qquad \beta = 1 .
$$

  - The plan row is pulled towards the critic's soft-best job. The gradient on the logits is $(P_i[i] - q_i)/T_r$, which stays large even when the row is saturated.
  - An earlier form, $-\sum_t P\,\mathrm{sg}(V - \bar V)$, has a gradient proportional to $P$, so it vanished on the collapsed plan.
  - The gradient reaches only the plan (scorer, attention, $f_{loc}$, and the encoder through $e_i$), never the Q-head.
  - The consensus then averages these improved proposals.

**Parameters.**
- Agent: 448 655 = encoder 250 240 + consensus 58 886 (scorer 18 689, $f_{loc}$ 17 157, query 16 512, key 6 528) + GRU 102 912 + Q-head 18 437 + diagnostic head 18 180.
- Mixer: 998 400. Posterior: 349 957.

**Communication (M7).** $4\cdot K\cdot\sum_i(1 + 4 + 46 + 5\,\lvert S_i\rvert)$. With 5 agents holding 5 rows each, $4\cdot3\cdot5\cdot76 = 4560$ bytes per step. That is about 2.7× v2, because ψ carries the map.

---

### 7.3 Ablation switches (2026-11-30 and 2026-12-07)

**Memory:** `v4.gru_reset_every = k` zeroes the GRU state every k steps (a memory window of 1..k steps). Runs: 5, 37, 73 steps. The map is never reset: it is overwritten while observing and forgets by its own lifetimes.

**Consensus timing:** with `v4.replan_every = T` and / or `v4.replan_on_events`, only some agents renegotiate the plan at a step (`V4Agent.replan_mask`).
- An agent replans at step 0, every T steps, and (with events) when its own observation adds something new to its map: a landmark seen that its map did not hold as present, a remembered one within the view radius seen gone, or a teammate whose row it holds joining or leaving.
- An agent that hears such an agent over a round-0 link also replans (one hop).
- A **replanning** agent runs the normal step (warm start, K rounds, map merge).
- A **non-replanning** agent sends nothing (so M7 counts nothing), keeps its plan logits, still updates its own map from observation (no merge), recomputes $P_i$ and $z_i$ from the held logits under the current availability, and re-decodes its target.
- The decision depends only on the carried state and the observations, so the learner replays it exactly.

**Plan without a path to the action** (`v4.plan_to_q: false`, `dycon4/agent_noplan.py`, 2026-12-10): `Q = MLP(h)`, GRU input `[e; a_prev]`, the own map as 8 extra encoder tokens `[x, y, type, present, age]` (before this step's merge), `c` in the encoder, `L_job` off. The encoder is shared with the plan, so the remaining plan losses still shape it. This separates "the plan as an input" from "the plan as a training signal". Run: `tr_A_v4_noplanQ`.

**Auxiliary plan-aware critic** (`v4.aux_q: true` with `plan_to_q: false`, `dycon4/agent_auxq.py`, 2026-12-11). The agent acts exactly like noplanQ and adds:
- $q^{aux}=\mathrm{MLP}([h;z;\tau])$, trained by TD through its own COPA mixer, never used for acting;
- v4's $\mathcal L_{job}$ on $q^{aux}$ (λ = 0.1).

Together with noplanQ it separates the two training roles of the plan: as an *input* while learning, or as a *training signal*. Run: `tr_A_v4_auxQ`.

## 8. Side by side

| | A-QMIX | A-QMIX-full | COPA | DyCon v2 (A) | DyCon v4 (A) |
|---|---|---|---|---|---|
| Agent sees | own disc $M_i$ | everything $M^\ast$ | own disc $M_i$ | own disc $M_i$ | own disc $M_i$ (no $c$ in the encoder) |
| Memory | 1 step (upstream quirk) | 1 step | 1 step | GRU, carried | GRU, carried; joiner from 0 |
| Communication | none | none | coach downlink every 4 steps, 128 numbers per agent, ideal channel | $K = 3$ rounds per step: $c$, ψ (8), plan copies; lossy, delayed, range-limited | the same, with ψ = position, held colour and map (46) |
| Coordination signal | none | none | coach strategy $z_i$ from the full state | consensus on 3 latent roles | consensus on 5 job types + deterministic target decoding |
| $Q_i$ reads | $g_i$ | $g_i$ | $[g_i; z_i]$ | $[h_i; z_i; c_i] + W_{ctx}\kappa_i$ | $[h_i; z_i; \tau_i]$ |
| Proposal network | — | — | — | $g_\theta$: MLP 140→128→3 per $(i, j)$ | $g_\theta$: shared scorer 128 / 4 / 12 → 128 → 1 per $(i, j, t)$ |
| Mixer (training) | HyperNet MHA on the global state | the same | MLPs of the coach features | as A-QMIX | as A-QMIX |
| Losses | TD | TD | TD + VI − entropy | TD + acc + MI + coh + bal (+ target) | TD + acc + MI + coh + job (+ target); job exploration in training |
| Agent parameters | 383 006 | 383 006 | 399 390 (+ coach 249 600, VI 283 289) | 469 623 | 448 655 |
| Mixer parameters | 998 400 | 998 400 | 132 096 | 998 400 | 998 400 |
| Bytes per step (5 agents) | 0 | 0 | ≈ 658 | ≈ 1 680 | ≈ 4 560 |

---

## 9. Fair baselines: A-QMIX with memory and v4's communication

Code: `dycon4/aqmix_comm.py: AQAgent`; configs `dycon4/config/aq_*.yaml` and `aqf_*.yaml`; campaign `dycon4/scripts/chain_fair.sh`.

**Why.** DyCon v4 has three things stock A-QMIX lacks: an episode-long memory, the map, and communication. This baseline gives A-QMIX the same memory and information **as observation tokens**, without a plan or consensus. The paradigm stays the same: independent $Q_i$, the QMIX mixer of §2, TD only.

**Why not COPA's learner.** It cannot train a carried memory:
- `Agent.q` returns $e_t$ as the next hidden state (§3);
- `QLearner.update` starts every window from $h = 0$.

So the network is trained in DyCon's learner, which stores the carried state at the window start and replays it. All DyCon losses are off: $\mathcal L = \mathcal L_{TD}$.

The full comparison of the two learners, and their measured effect on A-QMIX, is in `docs/TECHNICAL_REPORT.md` Research log §4.4 (Appendix A).

**Card: token set of agent $i$** (its own set, own token first as the single query; a batch of $B \cdot N$):

| Tokens | Count | Input | Layer | Visible when |
|---|---|---|---|---|
| own agent token (query) | 1 | $[o_i;\ c_i - 0.5;\ \mathrm{onehot}(a^{prev}_i)]$ (23) | $\mathrm{Linear}(23\to128)$ | always (if active) |
| agent tokens | 6 | as above, for every slot | the same layer | $M_i$ ($M^\ast$ for the full variant), own slot excluded |
| landmark tokens | 8 | $e_k$ (7) | $\mathrm{Linear}(7\to128)$ | $M_i$ ($M^\ast$) |
| map tokens (`aq_map`) | 8 | $[x, y,\ \text{type one-hot}\ (5),\ \text{present},\ \text{age}/10]$ (9), from $i$'s v4 map (§7.1) | $\mathrm{Linear}(9\to128)$ | the entry is known |
| teammate tokens (`aq_comm`) | 6 | $[\text{position}\ (2);\ \text{held colour}\ (4);\ c_l - 0.5\ (4)]$ (10), from this step's messages | $\mathrm{Linear}(10\to128)$ | $l$'s message arrived in some round |

**Network.**

$$
e_i = \mathrm{personal}\big(\mathrm{MHA}(x_i, m_i)\big),\qquad
h_i = \mathrm{GRUCell}(128\to128)\big(e_i,\ h_i^{prev}\big)\ \ (h^{prev} = 0 \text{ for a joiner}),\qquad
Q_i = \mathrm{MLP}(128\to128\to5)(h_i).
$$

**Radio (`aq_comm`).** It uses DyCon's channel: range 0.8, per-episode loss and delay, $K = 3$ rounds.
- Agent $l$ sends $(l,\ c_l,\ \psi_l)$, with $\psi_l$ = [position; held colour; map] (46 numbers) and no plan rows.
- After each round the receiver merges the maps it received, freshest wins (§7.1, step 5).
- Communication cost: $4\cdot K\cdot\sum_i (1 + 4 + 46) = 3060$ bytes per step for 5 agents.

**Arms.**

| Tag | Carried GRU | Own map | Shared map + teammates | Mask | Agent parameters (diagnostic head excluded) |
|---|---|---|---|---|---|
| `tr_AQ_gru` | ✓ | | | $M_i$ | 366 469 (= stock A-QMIX without its unused `fc1`) |
| `tr_AQ_mem` | ✓ | ✓ | | $M_i$ | 367 749 |
| `tr_AQ_comm` | ✓ | ✓ | ✓ | $M_i$ | 369 157 |
| `tr_AQF_mem` | ✓ | ✓ | | $M^\ast$ | 367 749 |
| `tr_AQF_comm` | ✓ | ✓ | ✓ | $M^\ast$ | 369 157 |

The mixer is the A-QMIX mixer of §2 (998 400 parameters).

**How to read the comparison.**
- `tr_AQ_comm` vs v4 (`tr_A_v4`): the same information. If v4 is clearly higher, the plan, consensus and decoding add value beyond the information.
- `tr_AQ_gru` vs stock A-QMIX: the effect of the learner and the real memory alone.
- `tr_AQ_mem` vs `tr_AQ_gru`: the effect of the map's memory.
- `tr_AQ_comm` vs `tr_AQ_mem`: the effect of communication.
- The `aqf_*` arms check that more of the same information adds nothing once everything is already visible.

---

## 10. DyCon v5: no task-specific job rules

Code: `dycon5/agent.py: V5Agent`, `dycon5/jobs.py`; configs `dycon5/config/v5_eb.yaml`, `v5_fl.yaml`; results in `results_v5/`.

*Archived 2026-12-17: the package is now `archive/v5/dycon5/` (not runnable from there); the results go to
`archive/v5/data/` (`scripts/oneoff/reorganize_20261217_dryrun.txt`).*

**What changes from v4:** only the job layer (steps 4, 6 and 7 of §7.1). Everything else is v4's: the encoder, the rule-based map and ψ, the consensus with warm start, K rounds and map merge, the GRU, the Q-head on $[h_i; z_i; \tau_i]$, $\mathcal L_{job}$ and job exploration.

**Entity-based jobs (EB, `job_mode: entity`, $m = 8$).** Job $k$ = "serve map slot $k$".
- **Availability:** $A_i[j,k] = 1$ if slot $k$ is known and present in agent $i$'s map (home always).
- **Scorer features** $f_{ijk}$ (15 numbers): $\lVert p_j - x_k\rVert$, the slot's age / 10 and presence, the slot one-hot (8), $j$'s held item (4). The meaning of each slot is learned, not coded.
- **Target:** $x_k$, the slot's position in agent $i$'s map.

**Fully latent jobs (FL, `job_mode: latent`, $m = 5$).** Unnamed jobs, always available.
- **Scorer features** $f_{ijt}$: the job one-hot ($m$), $j$'s held item (4) and position (2).
- **Pointer decoder:** $s_{itk} = \big(W_q[e_i;\ \mathrm{emb}_t]\big)\cdot\big(W_k[\text{fields}_k;\ \mathrm{onehot}_k]\big)/\sqrt d$ over the entries agent $i$ knows; acting uses the argmax entry, training a straight-through estimator (forward hard, backward softmax), so the TD gradient reaches the decoder through $\tau$.
- **Target:** the pointed entry's position.

**Both modes:** $\tau = [\text{target} - p_i;\ \lVert\cdot\rVert;\ \text{known};\ \text{age}/10]$ as in v4, and $\mathcal L_{job}$ uses the candidate $\tau$ of every job (slot positions for EB, the decoder's targets for FL).

## 11. DyCon_Mag1 (MAGNET), mode A

Code: `dycon_mag1/agent.py: Mag1Agent` (a subclass of v5 EB), `dycon_mag1/field.py`; config `dycon_mag1/config/mag1.yaml`; results in `results_mag1/`. Design: `archive/mag/MAGNET_IMPLEMENTATION.md` (moved from `docs/` 2026-12-18). Full description: technical report §19.

*Removed 2026-12-17: the `dycon_mag1/` package is deleted (git history); its results go to `archive/mag/data/`
(`scripts/oneoff/reorganize_20261217_dryrun.txt`).*

One step of agent $i$:
1. Encode, then observe into the own map.
2. **Importance** $u_i[e]$: warm-started proposal $1+\tanh f_u(\phi_{ie})$.
3. **K rounds.** Each round:
   - claim rows $j\neq i$ are averaged as in v5 EB;
   - $u$ is averaged per entity over the senders holding it, with the round's attention;
   - maps are merged;
   - the field $\Phi_i(x)=\sum_e(\text{claim}_{ie}-a_{ie})\kappa(\lVert x-p_e\rVert)$ is rebuilt;
   - the own row is reset to $-\Phi_i(p_e)/\tau_f$.
4. **GRU** on $[e;a_{prev};\mathrm{softmax}(\text{own row})]$.
5. **Readout:** $Q_i(a)=-\beta\,\Delta\Phi_i(a)+\rho(\cdot)_a$, with a ballistic look-ahead per force.

Loss: $\mathcal L_{TD}+0.01\mathcal L_{acc}+0.01\mathcal L_{res}+0.1\mathcal L_{int}$ (intent: the slot reached 12 steps later).

## 12. DyCon_Umbra1 (UMBRA-lite V0), mode A

**Status: failed badly, aborted** (user, 2026-12-15): S5 23.5 against v4's 134.1; the policy collapsed after 0.5 M steps. The code (`dycon_umbra1/`) and the results (`results_umbra1/`) were deleted on 2026-12-16 (still in git history, commit `87f2a4b`). Design and execution record: `docs/UMBRA_IMPLEMENTATION.md` (§17). Full description: technical report §20.

One step of agent $i$:
1. Encode, then observe into the own map.
2. **Student prices** $\lambda_i(k)$ on the 7 priced slots.
3. **K rounds:** the per-slot price is averaged over the heard holders (equal weights), and maps are merged.
4. **GRU** on $[e;\text{previous target}]$.
5. **Candidates and utility:** 12 candidates (home, resources, invader intercept point, 4 scout anchors); entity-pointer $Q_i(e)$; $\tilde u_i=Q_i-\lambda_i$.
6. **Acting:** ε-greedy over valid targets, one claim round, then the navigator turns the target into a force.

Training:
- teacher prices fitted to hindsight LP duals ($\mathcal L_{dual}$) and distilled into the student ($\mathcal L_{distill}$);
- the unchanged mixer on $\tilde u$;
- a TD target on the post-claim greedy choice.


## 13. DyCon v4.2 latent (belief-row consensus), mode A

Code: `dycon42/agent.py: V42LatentAgent`, `belief.py`; config `dycon42/config/v42_latent.yaml`; results in `results_v42/`. Design and
implementation notes: `docs/DYCON42_FEASIBILITY.md` (sections 2–3 and 7).

*Archived with v5 on 2026-12-17: the config is now `archive/v5/v42_latent.yaml` and `v42.jobs: latent` is refused
(`dycon42/agent.py:435-436`). `V42LatentAgent` stays in `dycon42/agent.py` as the base class of v4.2 (§14).*

Each agent $i$ holds a **claim row**: for every agent $j$ it knows, a latent job $a_{ij}$, its certainty
$p_{ij}$ (the claimant's softmax probability of $a_{ij}$ at $T=1$), the claimant and the claim's age.

One step of agent $i$:
1. Encode, observe into the own map, $\psi_i$ (v4's 46 numbers + a per-step priority).
2. **Round 0, local data only:** own proposal $\ell_{ii}=\pi_{self}(e_i,h_i^{t-1},z_i^{t-1})$; predictions of the
   teammates $\ell_{ij}=\pi_{pred}(e_i,p_j-p_i,\mathrm{hold}_j,c_j,\text{previous claim},\text{age})$. These are fused
   with the claims held from the previous step.
3. **Dynamic rounds (standard):** claims are sent and **fused per agent by the maximum** of $p\,\gamma^{age}$
   ($\gamma=0.9$; per claimant only its freshest claim; ties to the higher priority). The agent's own entry is fused too,
   so a more certain teammate can decide its job.
   - In rounds $1..K-2$ the agent responds: $\ell_{ii}=\pi_{self}+\Delta_{self}(e_i,h_i^{t-1},t,\tau_t,\mathrm{ctx}_i(t),\text{held own claim})$.
   - An agent sends only when its row changed; the step's consensus ends when nobody sends (cap `consensus.K` = 6).
   - `v42.fixed_rounds: true` makes every agent send in every one of the K rounds.
4. **Act:** own job $a_i$ = the diagonal claim (job exploration: a sampled job claimed with $p=1$); the target comes
   from the **public decoder** $D(a_i,\psi_i,M_i)$, which any agent can run for any teammate;
   $Q_i=\mathrm{MLP}([h_i;\mathrm{onehot}(a_i);\tau_i;\mathrm{ctx}_i(a_i)])$. $\mathrm{ctx}_i(t)$ is attention from
   $(t,\text{its map entry},e_i)$ over the teammates' claims (job, $p$, decoded target, entry, priority bit, held item).
5. **GRU** on $[e_i;a_{prev};\mathrm{onehot}(a_i^{t-1})]$.

Loss: $\mathcal L_{TD}+0.1\,\mathcal L_{job}+0.1\,\mathcal L_{pred}+0.1\,\mathcal L_{int}$, with
$\pi^*_i=\mathrm{softmax}(V_i(t\mid\mathrm{ctx}_i(t))/\beta)$:
- $\mathcal L_{job}=\mathrm{CE}(\ell_{ii},\pi^*_i)$, at round 0 and after the responses;
- $\mathcal L_{pred}=\mathrm{CE}(\ell^{(0)}_{ij},\pi^*_j)$, on the pairs where $i$ heard $j$ in the step;
- $\mathcal L_{int}$: the own job's decoded entry vs the entry reached 12 steps later.

Messages carry no gradient.

## 14. DyCon v4.2: v4's jobs with belief-row consensus, mode A

Code: `dycon42/explicit.py: V42Agent` (a subclass of `V42LatentAgent`, §13); config `dycon42/config/v42.yaml`
(`v42.jobs: explicit`, `v42.fixed_rounds: true`, `consensus.K: 3`); results `results_v42/tr_A_v42`. Results and the
ablation plan: `docs/TECHNICAL_REPORT.md` Research log §23 (Appendix A; current state in Parts 4.5, 5 and 6). Called "v6x" before 2026-12-15.

**Everything below the plan is v4 (§7):** the encoder, the map and its merge after every round, the GRU, the mixer
and job exploration among the available jobs. ψ = v4's 46 numbers + the per-step priority. **The plan is §13's claim
row, on v4's jobs:**

1. **Jobs:** v4's five named jobs $t\in\{$harvest R, G, B, intercept, scout$\}$ with v4's availability
   (`dycon4/tasks.py: availability`):
   - a harvest job needs a known present resource of that colour (or the agent carries it);
   - intercept needs a known invader;
   - scout is always allowed.

   Proposals, responses, exploration and $\pi^*$ use only allowed jobs.
2. **Round 0:** own proposal $\ell_{ii}=\pi_{self}(e_i,h_i^{t-1},\cdot)$, predictions $\ell_{ij}=\pi_{pred}(\cdot)$ of the
   teammates. Each claim is (job $a_{ij}$ = argmax, certainty $p_{ij}$ = its softmax probability at $T=1$, claimant, age).
3. **Three fixed rounds** (every agent sends in each):
   1. **fuse:** for each agent $j$, keep the claim with the largest $p\,\gamma^{age}$, with $\gamma=0.9$ and ties to the
      higher priority. The own entry too, so a more certain teammate can decide $i$'s job;
   2. **respond, then fuse:** $\ell_{ii}\leftarrow\pi_{self}+\Delta_{self}(e_i,h_i^{t-1},t,\tau_t,\mathrm{ctx}_i(t),\text{held own claim})$,
      re-issued only if it says something new;
   3. **announce:** the own job is frozen, so every neighbour ends the step knowing what each agent will do.
4. **Decoding:** v4's deterministic rule (`dycon4/tasks.py: decode_targets`), applied to the **claim table** and
   evaluated for every candidate own job ($\tau_t$, its map entry):
   - same-colour harvesters take different resources by greedy matching;
   - scouts spread on the guard ring;
   - an agent that carries an item goes home.

   A teammate's target $\tau_{ij}$ is decoded by $i$ from its own map and $j$'s cached position and held item. There is
   no learned decoder.
5. **Act:** $a_i$ = the diagonal claim after the rounds (exploration: a sampled allowed job, claimed with $p=1$), and
   $Q_i=\mathrm{MLP}([h_i;\mathrm{onehot}(a_i);\tau_i;\mathrm{ctx}_i(a_i)])$, where $\mathrm{ctx}_i$ attends over the
   teammates' claims (job, $p$, decoded target, map entry, priority bit, held item).

**Loss:** $\mathcal L_{TD}+0.1\,\mathcal L_{job}+0.1\,\mathcal L_{pred}+0.1\,\mathcal L_{int}$, as in §13, with the CE
restricted to the jobs allowed in the trained logits. v4's plan losses ($\mathcal L_{acc}$, coherence, MI,
balance, div, cap, and v4's own $\mathcal L_{job}$) are off.

**Message per round** (N = 5): $c_i$ (4) + ψ (47) + the claim row (3 per known agent) + alive = 67 numbers, plus
$\pi^*_i$ (5) in the last round. v4 sends 86.

**Replay:** float16 windows (`dycon42/install.py: compact_window`), 19.5 KB per window, against v4's 36 KB.

| | v4 (§7) | v4.2 |
|---|---|---|
| Plan state | averaged N × 5 logit copy | claim per agent: job, certainty, claimant, age |
| Agreement | approximate (averaging) | exact per agent within K hops (maximum) |
| Who decides an agent's job | its own row of the averaged plan | the most certain claim, its own or a teammate's, then its response |
| Critic input about teammates | none | ctx: their claimed jobs, certainty, targets |
| S5, same 6 seeds | 143.2 | **150.7** (+7.5, p = 0.23) |


## 15. DyCon v4.3: v4.2 with a fixed, proven consensus rule, mode A

Code: `dycon43/agent.py: V43Agent` (a subclass of v4.2's `V42Agent`, §14), `dycon43/consensus.py`; config
`dycon43/config/v43.yaml` (`v42.fixed_rounds: true`, `consensus.K: 3`, `v43.enabled: true`); package notes
`dycon43/README.md`. Requested by the user on 2026-12-17 ("a consensus with a proof"); the order is the user's decision
of 2026-12-18 (freshness first). **Status: not trained yet, no result file.** `scripts/chain_ablations_20261217.sh:56-60`
trains `tr_A_v43` (seeds 1001-1011) into `ablations/v4.3/_reference/data/` and writes `v43_paired.txt` (paired vs
`tr_A_v42`).

**Why.** In v4.2 the consensus is partly learned: in the middle round the agent re-scores its own job with
$\Delta_{self}$ (§14, step 3.2), and v4.2's fusion (`dycon42/belief.py: fuse`, lines 39-60) scores $p\,\gamma^{age}$ and
breaks ties by the route a claim came through. So nothing guarantees that the agents end a step with the same table. The
6-seed noCons arm also showed that v4.2's learned claim exchange gives no measurable gain: 152.6 without claims vs
150.7 with, paired +1.9 (p = 0.698, n = 6), `ablations/v4.2/noCons/data/v42_noCons_paired.txt`
(was `results_v42/v42_noCons_paired.txt`). v4.3 replaces the learned part of the rounds with a rule whose agreement can be
proven, keeping everything else of v4.2.

**What changes from v4.2 (§14):**
1. **$\Delta_{self}$ is removed.** It is built and then deleted (`dycon43/agent.py:37`), so every other module keeps
   v4.2's seeded initialisation.
2. **Round 0 is unchanged and still learned:** own proposal $\ell_{ii}=\pi_{self}(e_i,h_i^{t-1},z_i^{t-1})$, predictions
   $\ell_{ij}=\pi_{pred}(\cdot)$ of the teammates, each claim with its softmax certainty $p$ (`dycon43/agent.py:69-86`;
   job exploration: a sampled allowed job claimed with $p=1$, lines 78-82). They are fused with the held claims by v4.2's
   `fuse_with` (`dycon43/agent.py:87`), the only place where $\gamma$ (`v42.gamma_age`, 0.9,
   `dycon42/config/defaults.yaml:15`) still acts.
3. **Rounds $1..K$ ($K=3$) are a fixed rule with no parameters:** every agent sends its whole claim table in every round
   (`dycon43/agent.py:96-128`) and keeps, for every agent column $j$, the maximum of its own claim and the received ones
   under the total order below (`dycon43/consensus.py: fuse`, lines 46-63, called at `dycon43/agent.py:115-118`). No
   response, no announce round, no dynamic stop (`check_config` refuses `v42.fixed_rounds: false`,
   `dycon43/agent.py:190-191`).
4. **Committed job** = the diagonal claim $C_i[i]$ after the rounds (`dycon43/agent.py:139-141`); its target comes from
   v4's fixed decoding rule, as in v4.2.
5. **Loss:** $\mathcal L_{TD}+0.1\,\mathcal L_{job}+0.1\,\mathcal L_{pred}+0.1\,\mathcal L_{int}$ as in v4.2, but
   $\mathcal L_{job}$ is on the round-0 proposal only: the stored final logits are $\ell_{ii}$ itself
   (`dycon43/agent.py:90`), so v4.2's $(\mathrm{CE}(\ell^{(0)}_{ii})+\mathrm{CE}(\ell^{final}_{ii}))/2$ is
   $\mathrm{CE}(\ell^{(0)}_{ii},\pi^*_i)$.

**The total order (freshness first).** A claim is $c=(a,p,s,v,\text{age})$: job, certainty, claimant $s$, the claimant's
priority $v$ of the step it made the claim (`dycon43/agent.py:85`) and age. It is ranked by the lexicographic key, most
significant first, larger wins (`dycon43/consensus.py: order_keys`, lines 40-43):
$$\kappa(c)=\big(-\text{age},\ p,\ v,\ s,\ a\big).$$
- A younger claim always wins; among claims of the same age the larger $p$ wins; priority, claimant index and job only
  break exact ties.
- The key holds every field of a claim, so it is injective: $\kappa$ is a **total order** on claims, and $\max_\kappa$ is
  associative, commutative and idempotent (a semilattice). An empty entry (no claim) loses to every claim.
- There is no $\gamma$ in the key, and unlike v4.2 no tie-break by the route a claim came through (that would make the
  result depend on the order of fusion).

*Why freshness first, not certainty first.* The first key, $(p\,\gamma^{age},\ v,\ s,\ -\text{age},\ a,\ p)$, let an old
certain claim beat a fresh one. Reviewer finding of 2026-12-18 (`dycon43/consensus.py:17-22`): the teammates relay an
agent's old own claim back to it, for example an explored job claimed with $p=1$ one step earlier, score
$1\cdot 0.9=0.9$; it beats the agent's fresh round-0 proposal whenever that has $p<0.9$, so the agent commits to a job it
no longer proposes. With freshness first a claim made in this step (age 0) beats every older claim about the same agent,
whatever its $p$, **in the rounds 1..K**. Exception: round 0 still merges the held table with the fresh proposals by
v4.2's `fuse_with` (`dycon43/agent.py:87` → `dycon42/belief.py: fuse`), which drops only the same claimant's older
claims and otherwise ranks by $p\,\gamma^{age}$. A held step-old teammate claim about the agent ($p = 0.99$, score
0.891) therefore still beats a fresh own proposal with $p = 0.85$, and that proposal never enters the rounds
(report Part 4.6 "residual stale-claim case", Part 7.4 item 1; fixing it is an open user decision, report 7.8 #3). $p$ still decides among the claims of the same age: the agent's own proposal against the teammates'
predictions of it made in this step, so a more certain teammate can still decide an agent's job, as in v4.2.

**Theorem** (`dycon43/consensus.py:24-33`). *Assumptions:* during a step's rounds (a) every agent sends its whole table
in every round (and its claims are used: with `v42.exchange_claims: false`, which v4.3 still honours and
`check_config` does not refuse, every received claim is zeroed, `dycon43/agent.py:110-111`), (b) the receive graph $G$ is fixed and undirected, (c) there is no delay, so ages do not change while a
claim is relayed. Let $C_l^{(0)}[j]$ be agent $l$'s claim about $j$ after round 0 and $d(i,l)$ the hop distance in $G$.
Then after $r$ rounds
$$C_i^{(r)}[j]=\max_\kappa\{\,C_l^{(0)}[j]\ :\ d(i,l)\le r\,\}\qquad\text{for every agent } i \text{ and column } j.$$
*Proof* (induction on $r$). $r=0$: the ball holds only $i$. Step: one round sets
$C_i^{(r+1)}[j]=\max_\kappa\{C_l^{(r)}[j] : l=i \text{ or } l \text{ a neighbour of } i\}$. By the induction hypothesis each
$C_l^{(r)}[j]$ is the maximum over the ball of radius $r$ around $l$; the union of these balls over $i$ and its
neighbours is the ball of radius $r+1$ around $i$, and because $\max_\kappa$ is associative, commutative and idempotent,
the maximum of the maxima is the maximum over the union. $\square$

*Consequence.* After $D$ rounds, $D$ = the diameter of $i$'s connected component, the ball is the whole component, so
every agent of the component holds the same table, the component's maximum, column by column. In particular every
agent knows exactly which job each teammate of its component commits to (its diagonal claim). The requirement is
$D\le K=3$. The theorem holds for any total order; the order only decides *which* claim the component agrees on.

*Outside the assumptions* ($D>3$, a packet lost in a later round, message delay: received ages are increased by the
delay, `dycon43/agent.py:112`) agents can disagree. Two per-step counters measure it (`dycon43/consensus.py: comm_stats`,
lines 77-98, called at `dycon43/agent.py:134`): `diam_gt_K` (some component has diameter $>K$) and `cons_disagree` (two
alive agents of one component hold different (job, claimant) tables). Both are in `aux` and, averaged over the replayed
steps, in the training metrics (`dycon43/install.py:126-138`).

**Refused settings** (`dycon43/agent.py:186-196`): v4.3 needs `v42.enabled` and `v42.fixed_rounds: true`, and it does not
implement the v4.2 ablation switches `v42.predict_teammates`, `v42.certainty`, `v42.q_reads_ctx`, `v4.gru_reset_every`.

| | v4.2 (§14) | v4.3 |
|---|---|---|
| Round 0 (proposals, predictions, certainty $p$) | learned | learned, unchanged |
| Rounds 1..3 | fuse, learned response $\Delta_{self}$, announce | the same fixed max rule in every round |
| Fusion key | $p\,\gamma^{age}$, ties by priority and route | total order $(-\text{age}, p, v, s, a)$, no $\gamma$ |
| Agreement | not guaranteed | proven within a component of diameter $\le 3$ (theorem above) |
| $\mathcal L_{job}$ | on round 0 and after the response | on round 0 only |
| S5 result | 150.7 (6 seeds, `tr_A_v42`, `ablations/v4.2/_reference/data/v42_vs_v4_paired.txt`, was `results_v42/v42_vs_v4_paired.txt`) | not trained yet |
