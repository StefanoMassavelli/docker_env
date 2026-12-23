# DyCon v4.2 latent: consensus on a per-agent belief row (feasibility study)

> **Where things stand (2026-12-15):** the latent design below (v4.2 latent) failed its gate (§8). The same consensus on
> v4's explicit jobs with 3 fixed rounds, **DyCon v4.2**, is now the best DyCon on the same seeds: S5 150.7 ± 6.0
> against v4's 143.2 (§9). Its results, cost and ablation plan are in `docs/TECHNICAL_REPORT.md` Research log §23 (Appendix A), and its
> algorithm card is in `docs/ALGORITHMS.md` §14.

**Renamed 2026-12-15 (user):** DyCon v6 → **v4.2 latent** (latent jobs; tag `tr_A_v42_latent`), v6x → **v4.2** (v4's explicit jobs, 3 fixed rounds; tag `tr_A_v42`), package `dycon6` → `dycon42`, `results_v6` → `results_v42`, config section `v6:` → `v42:` (old configs with `v6:` still load). Names in older text, quotes included, were updated by `scripts/oneoff/rename_v6_to_v42.py`.
*Written 2026-12-11, revised the same day (revision 1). A study only: nothing here is implemented or trained. It answers
the user's specification "DyCon v4.2 latent: consensus on a per-agent belief row (fully latent roles)". Every number is taken
from `docs/TECHNICAL_REPORT.md` (sections given), and every code reference was checked in the repository on the date
above. Paths are relative to `src/marl-copa/`.*

> **Revision 1 (2026-12-11), user corrections:**
> 1. **Certainty is the softmax probability** of the proposed job, and it is the weight a claim gets in the consensus.
>    When agent 1 claims "agent 2 does x" with probability k1 and agent 2's own softmax gives k2, **the highest wins**,
>    so the better-informed agent's opinion counts more. This replaces the separate certainty head and the weighted
>    pool of the first version (§2, §3.3, §3.5).
> 2. **The diagonal is always shown at 100 %:** an agent always knows what it will do. Before the rounds it shows the
>    agent's own most probable job; after the rounds the job it will do, even when a teammate's claim decided it, with
>    a marker naming who decided. k2 is used as the own claim's weight but never shown as the diagonal's value (§3.6).
> 3. **Agreement means the team agrees on who does what, agent by agent.** It never means everyone does the same job:
>    complementary jobs across agents are exactly the problem v4.2 latent must solve (§2).
> 4. **The dashboard must draw the matrix as intended:** §3.6 is now a complete specification for the v4.2 latent page and GIF.
>
> **Revision 2 (2026-12-12), user addition:** the consensus rounds are **dynamic by default**: the agents exchange
> claims for as many rounds as they need to agree on the assignments. A fixed number of rounds is used only when a flag
> asks for it (§3.3a). The design was implemented the same day as package `dycon42/` (§7); results are in §8.
> The pilot of §5 (2 seeds × 3M steps, gate 0.40) was replaced by the user's decision: 12 seeds, and the training is
> killed after the first 3 seeds unless their mean same-target pairs are at most **0.25** (v4 level). The fallbacks of
> §4 are not implemented.

---

## 0. Summary

**The proposal.** Start from v5 FL and replace its plan:
- each agent holds **one row of N entries**: for every agent j, the latent job it believes j does and the softmax
  probability of that job (its certainty); its own entry is the job it intends;
- K consensus rounds fuse the claims: **for each agent separately, the most certain claim about it wins**. A teammate
  that is surer than I am of what I should do can therefore decide my job;
- the rows of all agents, stacked, form an **agents × agents** matrix used only for visualisation.

**The four aims and the verdict:**

| Aim | Verdict |
|---|---|
| 1. Rewards similar to v4, with latent roles | **Likely.** v5 FL already matches v4 on the same base (140.2 vs 134.1, §16.2). |
| 2. A larger role for the consensus | **Very likely.** The consensus now *assigns* jobs: a more certain teammate's claim decides an agent's job, and the copies agree exactly on each agent's job. |
| 3. Fix the v5 FL homogeneity (62 % same-target pairs) | **Plausible, not guaranteed.** The design removes the structural cause; the pressure towards complementary jobs must still come from the team reward. |
| 4. Decentralised execution *and* decisions in training | **Yes.** No coach, teacher or oracle; messages detached between agents; the mixer stays a training-only critic, as in v4 and v5. |

**The one real bet is aim 3.** §5 gives a pilot gate that shows within 2 seeds × 3M steps whether it is being met,
and two fallbacks that keep the decision decentralised.

---

## 1. Why v5 FL cannot be complementary today

Three facts from the code, each a necessary condition for complementarity that v5 FL does not meet.

**1. The job decoder is private.** `dycon5/jobs.py: LatentDecoder` turns latent job $t$ of agent $i$ into a map entry
with the query $W_q[e_i;\ \mathrm{emb}_t]$, where $e_i$ is agent $i$'s own encoding. No other agent has $e_i$, so
**agent $i$ cannot work out what a teammate's job means**: two agents can hold different job labels and go to the same
place, or the same label and go to different places, and no one can tell.

v4 avoids this only because its decoding is public: `dycon4/tasks.py: decode_targets` decodes every row from data
every holder has (the cached $\psi_j$ and its own map) and runs a nearest-pair matching. That matching, not the
consensus, is where v4's complementarity comes from (same-job pairs 0.47–0.53 in v4 and v5 alike, §16.4).

**2. Nothing couples the rows.**
- The proposal scorer $s_{ijt}$ (`dycon4/consensus.py: V4Consensus.proposal`) rates each pair (agent $j$, job $t$)
  without seeing what the other rows hold.
- Each row has its own softmax (`V4Consensus.plan`).
- The job loss (`dycon4/agent.py: V4Agent.job_loss`) pulls the own row towards the job that is best for **this agent
  alone**: $V_i(t) = \max_a Q_i([h_i; z_i; \tau_t])$ does not see teammates' jobs, so a duplicate costs nothing in it.
- The team-spread term is off in v4 and v5; v2's spreading losses ($\mathcal L_{div}$, $\mathcal L_{cap}$) made the
  rows uniform and were turned off on 2026-11-25.

**3. The consensus only averages.** `dycon/modules/consensus.py: PlanConsensus.round` is a fixed rule,
$L_i^{(k+1)}[j] = (1-\varepsilon)L_i^{(k)}[j] + \varepsilon\sum_l w_{il}L_l^{(k)}[j] + \varepsilon_{loc}[j=i]f_{loc}(e_i)$;
only the attention $w_{il}$, the scorer and $f_{loc}$ are learned. It makes the copies of one row agree; it never asks
whether two rows clash. In v4 it still matters (no consensus: −4.1, p = 0.45 with all 12 seeds; −12.1, p = 0.017
with outliers removed, §15) because it feeds the matching. In v5 there is no matching, so it has nothing to coordinate.

---

## 2. The specification, read precisely

**"Action" means a latent job, not a low-level move.** Predicting a teammate's next of 5 moves (stay / 4 directions)
says nothing about the division of labour. The row holds the latent jobs ("collect red", "defend" in the spec's
example are illustrations; the jobs stay unnamed). A job gets its meaning through a decoder that points to one map
entry (§3.1).

**Certainty is the softmax probability of the claimed job, on one common scale.** Agent $i$'s claim about agent $j$ is

$$
a_{ij} = \arg\max_t \ell_{ij}[t],\qquad p_{ij} = \mathrm{softmax}(\ell_{ij})[a_{ij}],
$$

and $p_{ij}$ is the weight of the claim in the consensus. For the maximum rule to compare like with like, two things
must hold for every row of every agent:
- **The same temperature.** Today the plan temperature $T_r$ is annealed from 1.0 to 0.3 (`T_r_start`, `T_r_end` in
  `dycon/config/dycon.yaml`). At 0.3 nearly every softmax is close to 1, claims tie, and the maximum says nothing.
  In v4.2 latent the certainty is always the softmax at **T = 1**; the annealed temperature is used only to pick the action.
  With the same number of latent jobs m for everyone (all always available in FL), every certainty lies in [1/m, 1],
  whatever the number of agents.
- **The same target.** The own row (k2) and a teammate's prediction of it (k1) are trained towards the **same**
  distribution (§3.5), so they are two estimates of one quantity made with different information. That is what makes
  "the highest wins" mean "the better-informed wins".

**Why the highest certainty favours the better-informed agent.** A softmax trained by cross-entropy towards a target
distribution $\pi^*$ estimates $\mathbb E[\pi^* \mid \text{what the agent knows}]$. An agent that knows less averages
over what it does not know, and averaging can only flatten a distribution: since the maximum is convex,
$\max_t \mathbb E[\pi^*(t)] \le \mathbb E[\max_t \pi^*(t)]$. So when one agent's information contains another's, the
better-informed one's top probability is higher **in expectation**. It is not guaranteed on every step, and it holds
only once the predictors are trained (early in training the claims are noise).

**The diagonal is always 100 %.** The agent always knows what it will do:
- before the rounds, the diagonal is its own most probable job;
- after the rounds, it is the job it will do, which may have been decided by a teammate's more certain claim.

The own softmax probability k2 is still the weight of the agent's own claim in the fusion; it is never the diagonal's
displayed value.

**Agreement is about who does what, never about everyone doing the same.** The consensus fuses, **separately for
each agent j**, the claims the holders make about j. At the end every agent holds the same answer to "what does agent
1 do, what does agent 2 do, …". The answers for different agents are independent and **should differ**: complementary
jobs across agents are the goal. The fusion removes disagreement about one agent's job; whether the agreed assignment
is complementary depends on the proposals and the response (§3.3), and that is the problem v4.2 latent is built to solve.

**Two parts of the specification hold on average, not strictly:**
- *"After the consensus the certainty must have increased."* With the maximum rule the fused certainty of an entry can
  only stay or rise within a step, except for the age discount (§3.3). It rises when a better-informed claim arrives;
  an agent that hears nobody gains nothing.
- *"Before the consensus the prediction is not tied to the real actions."* True by construction: round 0 uses only the
  agent's own observation, map, state and memory.

---

## 3. Proposed design: v4.2 latent = v5 FL with the plan layer replaced

Kept from v5 unchanged (`dycon5/agent.py`): the encoder, the rule-based map and its merge, $\psi_i$ (46 numbers), the
GRU with the carried state, job exploration (`dycon5/jobs.py: explore`), the A-QMIX mixer, the replay of the carried
state, and the join / leave / relay bookkeeping of rows (`known`, `age`, `PlanConsensus.expire`).

### 3.1 What an agent holds and sends

Agent $i$ holds a **belief row** over the agent slots it knows (masked, so its length follows N):

$$
B_i = \big\{(\ell_{ij} \in \mathbb R^m,\ a_{ij},\ p_{ij},\ \mathrm{src}_{ij},\ \mathrm{age}_{ij},\ \mathrm{known}_{ij})\big\}_j,
$$

where $(a_{ij}, p_{ij})$ is the current claim about $j$ (own proposal or fused winner) and $\mathrm{src}_{ij}$ the agent
whose claim it is. Only the claim is sent:

| Message field | Size | Content |
|---|---|---|
| $c_i$ | 4 | own characteristics (as v4) |
| $\psi_i$ | 46 | position, held colour, map (as v4; the maps are merged after each round) |
| $\mathrm{prio}_i$ | 1 | a per-step random priority (§3.3) |
| $\{a_{ij}, p_{ij}, \mathrm{age}_{ij}\}_j$ | 3N | the row: job, certainty, age for each known agent |
| alive | 1 | |
| $\pi^*_i$ | m | last round only: the agent's value-based job distribution, the training label of §3.5 |

**72 numbers in the last round and 67 in the others, for N = 5 and m = 5, against 86 in v4** (v4 sends its whole
N × m logit copy). The row grows with N, not with N × m.

**Public decoder.** v4.2 latent replaces `LatentDecoder` by $D(t,\ \psi_j,\ M_i)$: a pointer over the 8 map entries whose
query is the job embedding and $j$'s **cached** position and held item, and whose keys are the entries of $i$'s map.
Every input is something any holder of row $j$ has, so **any agent can decode any teammate's job into a target**
($\tau_{ij}$). The jobs stay fully latent: what job $t$ means is learned; only the decoder's inputs are restricted.

### 3.2 Round 0: the agent's own proposals (pre-consensus)

From local data only (own encoding $e_i$, GRU state, map, last step's row):

$$
\ell_{ii}^{(0)} = \pi_{self}\big(e_i,\ h_i^{t-1},\ B_i^{t-1}\big),\qquad
\ell_{ij}^{(0)} = \pi_{pred}\big(e_i,\ \psi_j,\ c_j,\ a_{ij}^{t-1},\ p_{ij}^{t-1},\ \mathrm{age}_{ij}\big),
$$

with $a_{ij}, p_{ij}$ read from the softmax at T = 1 and $\mathrm{src}_{ij} = i$. $\pi_{pred}$ is a learned model of
each teammate: what is best for $j$ to do, given where it is, what it holds and what $i$ knows. Because claims now
decide jobs (§3.3), it is a **proposal** for $j$ as much as a prediction.

### 3.3 Rounds k = 1..K (K = 3): fuse, respond, announce

**Fusion: for each agent $j$, the most certain claim wins.** Agent $i$ compares its current claim about $j$ with the
claims about $j$ received from its neighbours $l$, each discounted by its age:

$$
(a_{ij}, p_{ij}, \mathrm{src}_{ij}) \leftarrow \arg\max_{\text{claims about } j}\ p \cdot \gamma^{\mathrm{age}},
\qquad \gamma \approx 0.9,
$$

and ties are broken by the claimants' priority. $j$'s own fresh claim about itself has age 0 and no discount. The
**own entry is fused too**: if a teammate's claim about $i$ is more certain than $i$'s own k2, $i$ adopts it. This
is the spec's "telling someone else to do it".

Properties:
- **Exact agreement per agent.** Taking the maximum is order-independent and repeatable, so for each agent $j$ all
  holders within K hops of the winning claim end with the same claim about $j$. Averaging (v4) gives only approximate
  agreement. The agreement is about **each agent's own job**; different agents keep different jobs (§2).
- **Certainty never falls within a step** except through the age discount; it rises when a more certain claim arrives.
- **A stale claim cannot outlive the facts:** the discount makes an old relayed claim lose to a fresher one.

**Round schedule (K = 3):**
1. **Round 1, fuse:** claims are exchanged and fused.
2. **Round 2, respond and fuse:** the agent revises its own proposal from what the others are now believed to do,
   then the claims are fused again:

   $$
   \ell_{ii} \leftarrow \ell_{ii} + \Delta_{self}\Big(e_i,\ h_i,\ (a_{ii}, p_{ii}, \mathrm{src}_{ii}),\ \mathrm{Attn}\big\{\mathrm{emb}(a_{ij}),\ p_{ij},\ \tau_{ij},\ [\mathrm{prio}_j > \mathrm{prio}_i]\big\}_{j\neq i}\Big).
   $$

   The tokens carry the decoded target $\tau_{ij}$ of each teammate's job, so "a teammate is confidently going where I
   would go" is a simple pattern to learn. The priority bit (a hashed per-step random number, the same mechanism as the
   job-exploration seed `jseed`) breaks symmetric conflicts without a hand-written rule.
3. **Round 3, announce only:** the own job is frozen and the claims are exchanged once more, so every neighbour ends
   the step holding the job each agent will actually do.

**Fusing entry by entry can mix proposers.** Agent 1 may propose 2 → x and 3 → y, while agent 4 proposes 3 → x with
more certainty; then 2 and 3 both do x, and the whole team agrees on the clash. The round-2 response is what fixes
it, which is why it is kept. The number of clashes left after the rounds is a reported metric (§5).

**The spec's invader example under this design.** Two agents see the same invader:
1. round 0: each proposes jobs for itself and the other; one of them is surer the other should intercept;
2. round 1: the surer claim wins for that agent, and the whole neighbourhood agrees on it;
3. round 2: the other agent sees that its teammate will intercept and responds with a different job (the priority bit
   decides if both claims are equally certain);
4. round 3: the final jobs are announced: one intercepts, the other does something else.

### 3.3a Dynamic rounds (standard mode) and the fixed-rounds flag

**Dynamic rounds are the standard mode.** The consensus does not stop after a set number of rounds; it stops when the
team agrees on the assignments:
- in the first round every agent sends its row;
- from then on an agent sends only if its row changed in the previous round (a claim won by a new claimant, a new job,
  or its own response changed its job);
- **the step's consensus ends when nobody sends.** At that point no row changes any more, so every pair of linked
  agents holds the same claim about every agent: the assignment is agreed.

Each agent decides only from what it holds and receives: it stays silent when it has nothing new, and nobody needs a
global view to stop.

**Why it ends, and the safety cap.**
- Max fusion alone settles within as many rounds as the longest chain of links (the claim with the highest certainty
  about an agent needs one round per hop).
- The responses can in principle keep switching (two agents yielding to each other in turn). The priority bit breaks
  those ties, and a cap bounds the worst case: at most `consensus.K` = 6 rounds per step, which is also how many radio
  rounds the channel draws per step.
- Responses are allowed only up to the second-to-last available round, so the last round can always announce the final
  jobs.

**Fixed rounds, only with a flag.** With `v42.fixed_rounds: true` the consensus runs exactly `consensus.K` rounds,
with the revision-1 schedule (K = 3: fuse / respond and fuse / announce). It exists for ablations and for a fixed
message budget.

**Effects of dynamic rounds:**
- the number of messages varies with the situation: a quiet step costs one round, a contested one several. The mean
  number of rounds used is recorded as a metric;
- training replays the same rounds, because the stop depends only on the agents' inputs;
- an agent that hears nobody stops after the first round.

### 3.4 Acting

$$
a_i = a_{ii}\ \text{after round 2 (with job exploration)},\qquad
\tau_i = \tau\big(D(a_i, \psi_i, M_i)\big),
$$
$$
Q_i = \mathrm{MLP}\big([h_i;\ \mathrm{emb}(a_i);\ \tau_i;\ \mathrm{ctx}_i]\big),\qquad
\mathrm{ctx}_i = \mathrm{Attn}\{\mathrm{emb}(a_{ij}), p_{ij}, \tau_{ij}\}_{j\neq i}.
$$

Job exploration is applied before the announcement, so what is announced is what is done. The GRU input becomes
$[e_i;\ a_{prev};\ \mathrm{emb}(a_i^{t-1})]$. Every input is the agent's own row, observation, memory or a received
message: **execution is decentralised**.

### 3.5 Losses

Each agent's modules are trained only by its own losses; incoming messages are detached, so no agent's decision is
optimised through another agent's computation. All softmaxes below are at T = 1.

**The common target.** After the rounds, agent $j$ computes

$$
\pi^*_j = \mathrm{softmax}\big(V_j(t \mid \mathrm{ctx}_j)/\beta\big),\qquad V_j(t) = \max_a Q_j([h_j; \mathrm{emb}_t; \tau_t; \mathrm{ctx}_j]),
$$

the value-based job distribution v4's job loss already uses, but with the teammates' intentions in the critic.

| Loss | What it trains | Definition |
|---|---|---|
| $\mathcal L_{TD}$ | Q-head, encoder, GRU | as v5 (the mixer is a training-only critic) |
| $\mathcal L_{job}$ | own row ($\pi_{self}$, $\Delta_{self}$) | $\mathrm{CE}(\ell_{ii},\ \pi^*_i)$, at round 0 and after round 2 |
| $\mathcal L_{pred}$ | teammate rows ($\pi_{pred}$) | $\mathrm{CE}(\ell_{ij}^{(0)},\ \pi^*_j)$, with $\pi^*_j$ as received from $j$ |
| $\mathcal L_{int}$ | own row, decoder | Mag1's intent loss: the own job's decoded entry must be the entry the agent reaches 12 steps later |

- **k1 and k2 estimate the same thing.** The own row and every teammate's prediction of it are trained towards the
  same $\pi^*_j$, so their top probabilities are on one scale, and the maximum compares information, not
  calibration quirks. β is shared; it sets how peaked the targets are, and so how easily agents yield to each other.
- **No self-fulfilling loop.** If $\pi_{pred}$ were trained to predict $j$'s **committed** job, a confident claim
  would make itself true by winning the fusion, so confidence would inflate to 1 and "most knowledgeable" would become
  "most overconfident". $\pi^*_j$ is a value judgement that does not depend on who claimed what, so the loop cannot
  form.
- **Decentralised labels.** $\pi^*_j$ reaches $i$ in $j$'s last-round message (m numbers); a pair $(i, j)$ is used in
  training only when $i$ actually received it.
- **The change that matters most for aim 3 is the critic's context:** $\mathrm{ctx}_j$ contains the teammates'
  intentions, so "intercept while a teammate certainly intercepts" gets the low value the team reward gives it. In v5
  the critic could not represent this at all.
- **$\mathcal L_{int}$ (user decision, main arm)** makes the diagonal's "I know what I will do" true in behaviour.
  It reuses `dycon_mag1/install.py: IntentRecorder` and `intent_labels` (delayed window push, `int_delay` 8 + window 4
  = 12 steps) and `dycon_mag1/agent.py: mag1_losses`.

### 3.6 The agents × agents matrix (dashboard specification)

**Why the current page cannot show v4.2 latent.** The strategy matrix today assumes each cell is a full softmax vector:
- `dycon/strategy.py: replay` records `P_own [T, N, N, m]`;
- `dycon/dashboard.py: drawLetters` colours a cell by the argmax and prints its probability; `cellInfo` lists every
  role's percentage ("agent i believes agent j plays: …"); `ownRole` colours the agents in the animation by the
  argmax of the diagonal.

In v4.2 latent a cell is **one claim** (job, certainty, source), the diagonal is always 100 %, and the job an agent does may
have been decided by a teammate. Feeding v4.2 latent into the current page would show wrong certainties on the diagonal and
the wrong job for overridden agents.

**Recording** (`dycon42/viz.py`, hooked into `record_checkpoint` the same way; `load_json` passes the new keys through).
All arrays are `[T, 2, N, N]`, with index 0 = after round 0 and 1 = after the rounds:

| Key | Content |
|---|---|
| `B_job` | claimed latent job, −1 where the row is not held |
| `B_cert` | the claim's certainty (fused, age-discounted); **1.0 on the diagonal** |
| `B_src` | the agent whose claim it is (on the diagonal: who decided the agent's job) |
| `B_slot` | the map entry the job decodes to (0 home, 1–6 resources, 7 invader) |
| `own_soft` `[T, 2, N]` | k2, the own softmax probability used as the own claim's weight |

**Page** (`/strategy`, a v4.2 latent branch selected when `B_job` is present):
- a **round 0 | after the rounds** toggle, and an option to show both panels side by side;
- **cell (i, j)**:
  - colour = latent job, from a fixed categorical palette in job order (never cycled);
  - strength of the fill = certainty, through `temperature_rgb`;
  - the job index in large type, the certainty underneath;
  - a small glyph for the decoded entry (home / resource colour / invader), so latent jobs stay readable without names;
- **diagonal**: always **100 %**, with the orange frame used today;
  - round 0: the agent's own most probable job;
  - after the rounds: the job it will do, with a **source badge "←l"** when teammate l's claim decided it (no badge
    when its own claim won);
- **unknown cells** (row not held) are grey and empty; absent agents are dimmed;
- labels "row of agent i" (today "copy of i");
- **hover**: "agent i: agent j does job t (→ entry) with p = 0.83, from agent l's claim, age 1"; on the diagonal also
  "own weight k2 = 0.61";
- **animation**: agents are coloured by the job they will do (the diagonal after the rounds), not by the argmax of
  their own softmax;
- **GIF export** (`state_frames`, `export_gif`): the same cells, badges and glyphs;
- **variable N**: the grid follows the agents present (`letterGeom(N)` already scales the cells).

**Example for N = 4** (letters stand in for latent job indices only for reading; the jobs are unnamed):

```
             round 0 (own proposals)                 after the rounds
           j=1      j=2      j=3      j=4       j=1       j=2       j=3      j=4
  i=1    [A 100%] [B 0.40] [B 0.35] [ ?    ]  [A 100%]  [C 0.81]  [B 0.90] [D 0.60]
  i=2    [A 0.55] [B 100%] [B 0.30] [D 0.20]  [A 0.70]  [C 100%←3] [B 0.90] [D 0.60]
  i=3    [ ?    ] [C 0.81] [B 100%] [ ?    ]  [A 0.70]  [C 0.81]  [B 100%] [D 0.60]
  i=4    [A 0.62] [ ?    ] [D 0.25] [D 100%]  [A 0.70]  [C 0.81]  [B 0.90] [D 100%]

  ? = row not held (grey).  Agent 1's own claim (k2 = 0.70) wins its column.  Agent 2 proposed B for itself (k2 = 0.45, on hover); agent 3 claimed C for agent 2 with
  0.81, more certain, so agent 2 does C (badge ←3). After the rounds every holder agrees on each agent's job
  (column by column), and the four agents do four different jobs.
```

---

## 4. Feasibility per aim

| Aim | Mechanism in v4.2 latent | Main risk | How it is measured |
|---|---|---|---|
| **1. Reward ≈ v4** | Same base as v5 FL, which already matches v4 (FL 140.2 ± 15.4, 12 seeds, vs v4 134.1 ± 14.7, p = 0.33; §16.2). v4.2 latent adds only small modules; estimated 1.2–1.3× step time. | Slower learning: more heads; claims are noise early in training. | S5, 6 seeds, Welch against `+v4A_std`: no significant loss. |
| **2. Consensus matters more** | The consensus **assigns**: a more certain claim decides an agent's job, and the copies agree exactly on each agent's job. In v4 the plan barely reaches the action (z uniform: −0.1, p = 0.70; §16.3). | The response ignores the context; or one agent's claims dominate everywhere. | K = 0 knockout at test time and an ε = 0 training arm: a drop significantly larger than v4's (test-time ε = 0 in v4: −2.5, p = 0.003); the share of jobs decided by a teammate's claim. |
| **3. Fix FL homogeneity** | Public decoder (conflicts become visible), a critic and a response that see teammates' intentions, and a new route: one proposer's complementary row can win the fusion. Together they remove the structural cause of §1. | Nothing *forces* complementary jobs: the drive must come from the team reward through TD and $\mathcal L_{job}$. Entry-by-entry fusion can assemble a clash from two proposers. | Same-target pairs (v4 0.18, EB 0.53, FL 0.62; §16.4); invader coverage; clashes left after the rounds (§5). |
| **4. Decentralised** | Execution uses only the own row, observation and messages. Training has no coach, teacher or oracle; messages are detached; the prediction labels are received messages. The mixer is the only centralised part, as a training-only critic, as in v4 and v5. | — | A locality / leak unit test, as in v4. |

**What the maximum rule costs.**
- **It ignores agreement among weaker claims:** two agreeing claims at 0.6 lose to one dissenting claim at 0.7. This
  is the rule asked for, and its effect is measured (the share of fusions won against a majority).
- **It needs a common scale:** the fixed T = 1 and the common target $\pi^*$ of §3.5. Without them the maximum would
  reward whichever head happens to be most peaked.
- **β becomes important:** it sets how peaked every claim is, and so how readily agents defer. It is tuned at the pilot.

**Fallbacks if aim 3 fails at the pilot**, in this order. Both keep every decision with the agent:
- **(a) Counterfactual credit in $\mathcal L_{job}$:** score own job $t$ by the mixer's team value with $t$ minus its
  average over the agent's job distribution, so a duplicate's cost to the **team** reaches the target directly.
- **(b) A generic overlap input:** the certainty-weighted count of teammates whose decoded entry equals the
  candidate's. It is not task-specific (it only compares map entries), but it is a hint, not learned.

**Relation to existing work.** v4.2 latent is a form of intention sharing (Kim, Park and Sung, *Communication in multi-agent
reinforcement learning: intention sharing*, ICLR 2021) with one level of reasoning over the others' intentions
(as in recursive reasoning, Wen et al., ICLR 2019). Its fusion is a max-consensus (each agent's job is set by the most
certain claim in reach), with the certainty grounded in a shared value target.

**How it differs from the two arms now in training:**
- **Umbra1** allocates through learned prices distilled from a hindsight LP teacher and a claim round. v4.2 latent has no
  prices, no teacher and keeps the jobs latent.
- **Mag1** builds the action from a potential field shaped by the claims. In v4.2 latent the Q-head still chooses the move;
  the job reaches it through $\tau_i$, $\mathrm{ctx}_i$ and $\mathcal L_{int}$.

---

## 5. Experiment plan (for later; nothing is run by this study)

**Implementation.** A patch package `dycon42/` over `dycon5.install`, as `dycon_mag1/` is, writing to `results_v42/`:
`belief.py` (rows, fusion, response), `agent.py`, `install.py` (factory, labels, losses), `viz.py` (recorder and the
v4.2 latent branch of the strategy page and GIF), `config/{defaults,v42}.yaml`, `tests/`. About 800 lines of code and 300 of
tests; about one day of work.

**Tests before any training:**
- shapes and masks for N = 3, 4, 5 and joins / leaves;
- locality: agent $i$'s outputs change only with its own inputs and received messages;
- fusion:
  - the most certain claim wins, ties go to the higher priority, an older claim loses to an equally certain fresher one;
  - on a line of 4 agents, after K = 3 rounds every holder has the same claim about each agent, and agents given
    different jobs keep different jobs;
  - a teammate's more certain claim overrides the own job, and the announce round leaves no neighbour disagreeing;
- comparability: every certainty is the T = 1 softmax, independent of the annealed $T_r$;
- dashboard:
  - a synthetic recording with a known override (agent 3's claim decides agent 2's job) shows the diagonal at 100 %,
    the badge "←3" and agent 2 coloured with the decided job in the animation;
  - unknown and absent cells are grey; N = 3, 4, 5 render; the JSON round-trip through `load_json` keeps every key;
- a CPU smoke training with finite losses and gradients reaching every listed module.

**Pilot: 2 seeds × 3M steps. Go / no-go gate:**
- same-target pairs ≤ 0.40 (FL is 0.62);
- predictions after the rounds agree with the jobs done more often than at round 0;
- S5 Val at least v5 FL's at the same step.

If the first fails, add fallback (a); if it still fails, add (b). β is tuned on the pilot.

**Main: 6 seeds**, S5 plus S3, S4, S5_inv2 and S5_inv3. Arms:
- v4.2 latent (main);
- v4.2 latent with no fusion (each agent keeps its own proposals): the consensus ablation;
- v4.2 latent without $\mathcal L_{int}$.

**Metrics:**
- reward, Welch against `+v4A_std` and `+v5A_fl`;
- same-target pairs and same-job pairs;
- **invader coverage:** of the steps where at least two agents see the invader, the fraction where none, exactly one,
  or several of them target it (v4, v5 FL, v4.2 latent). This is the spec's example made into a number;
- the consensus at work: share of jobs decided by a teammate's claim; mean certainty at round 0 vs after the rounds;
  clashes left after the rounds; fusions won against a majority;
- K = 0 and plan knockouts at test time;
- plan–action consistency: how often a step reduces the distance to the agent's own declared target.

---

## 6. Verdict

**v4.2 latent is feasible, and it is a direct test of the open problem rather than a workaround.**
- Aims 1 and 4 are likely or hold by construction; aim 2 is very likely, since the consensus now decides jobs.
- Aim 3 is the open bet. v4.2 latent removes the two reasons v5 FL **cannot** be complementary: the private decoder and
  decisions blind to teammates. It also adds a route v4 does not have: a well-informed agent can hand out
  complementary jobs to its neighbours. Whether the agents **learn** to do so still depends on the team reward
  reaching the job choice. The pilot gate shows this within 2 seeds, and the fallbacks keep the decision decentralised.
- If v4.2 latent passes the gate, it answers problem 3 without a hand-coded allocation. If it fails even with both fallbacks,
  that strengthens the current reading of problem 3: an explicit allocation mechanism (as in v4) is needed.

---

## 7. Implementation (2026-12-12)

The design above was implemented as the patch package `dycon42/` over `dycon5.install` (as `dycon_mag1/`); nothing in
`dycon4/` or `dycon5/` is changed by it. Results go to `results_v42/`.

**Files:**
- `dycon42/belief.py`: the claim tables (`encode`, `decode`), the max fusion (`fuse`: per-claimant freshest claim,
  then the largest `p * gamma**age`, ties to the higher priority) and the change test (`changed`);
- `dycon42/agent.py`: `V42LatentAgent` (round-0 proposals, rounds with fusion and responses, public decoder, context
  attention, Q-head) and `v42_losses`;
- `dycon42/install.py`: config section, `results_v42/`, factory, intent labels (DyCon_Mag1's recorder), the losses in
  the learner, the v4.2 latent strategy recording;
- `dycon42/viz.py`: the recording of the claim tables and the GIF with the matrix;
- `dycon42/homogeneity.py`: the problem-3 measure and the gate;
- `dycon42/config/{defaults,v42}.yaml`, `dycon42/scripts/chain_v42_latent.sh`, `dycon42/tests/test_v42_latent.py`;
- additive edits to shared files: `dycon/strategy.py` (v4.2 latent keys in `load_json`, v4.2 latent GIF in `export_gif`),
  `dycon/dashboard.py` (the v4.2 latent matrix on `/strategy`), `dycon4/compare.py` (`results_v42`).

**Choices made while implementing (no change to the design's intent):**
- **The claim tensor** `[p · onehot(a); src + 1; ver]` replaces v4's plan logits in the carried state and in the
  messages, so the replay recorder and the learner are unchanged. `ver` is the round in which the claimant made the
  claim, so a claimant's newer claim within a step replaces its older one.
- **The priority** is a hashed per-step number from the carried job-exploration seed, sent as the 47th number of ψ.
- **A response re-issues the own claim only when it says something new** (another job, a certainty that moved by more
  than 0.01, or a teammate's directive to compete with). Without this, every response round counted as a change and the
  dynamic rounds never stopped early (found by the first test).
- **π\*_j as a label:** the learner uses j's value target of the same step for every pair (i, j) where i heard j
  directly in some round of the step. This stands for "π\*_j travels with j's latest message"; in dynamic mode the last
  round is usually silent, so "heard in the last round" would have left no labels.
- **The rounds always run up to the cap in the code**, with silent agents masked out (`torch.compile` needs a fixed
  graph). A silent round changes nothing, so the result equals stopping at quiescence; the metric `rounds_used`
  counts the rounds in which somebody sent.
- **Gradients:** the claims are detached (discrete jobs; messages between agents carry no gradient). `pi_self`, the
  response and `pi_pred` are trained by `L_job` and `L_pred`; the decoder by TD (straight-through) and `L_int`; the
  context attention by TD and through the response.
- **Strategy matrix:** recorded at every checkpoint (`strategy_matrix: true`); the GIF shows the scene next to the matrix
  after the rounds.

**Tests** (`python3 -B -m unittest discover -s dycon42/tests -t .`, 16 tests):
- the fusion rules;
- shapes;
- the diagonal at 1.0, and the certainty independent of `T_r`;
- a teammate's directive deciding a job, with every holder agreeing per agent;
- agreement per agent with different jobs;
- dynamic stop vs the fixed flag; K = 0;
- locality; losses reaching every module; refusals;
- the recording / JSON / GIF; legacy recordings unchanged;
- a CPU smoke training with an evaluation.

**Chain** (`dycon42/scripts/chain_v42_latent.sh`, after the 2026-12-11 campaign):
- 12 seeds, 3 at a time;
- **gate after the first 3 seeds** (user decision): mean same-target pairs at most 0.25, or the training is killed;
- S5 evaluations, tables, then section 8 below;
- commit 3 by `scripts/host_v42_latent_commit.sh`.

## 8. Results

*Filled in automatically by `dycon42/scripts/chain_v42_latent.sh` (S5, best_val; Welch on seed means).*

### Gate after the first 3 seeds (problem 3)

```
Homogeneous or complementary? Greedy replays, first 10 S5 scenarios, best_val, every seed.
target_pair_same: pairs of not-carrying agents heading to the same target (< 0.05); mean [min-max].

run       seeds   m      job_pair_same           all_same      distinct_jobs   target_pair_same
v4_std       12   5   0.48 [0.42-0.53]   0.15 [0.10-0.21]   2.29 [2.10-2.46]   0.18 [0.14-0.25]
v4_obs02     12   5   0.47 [0.34-0.56]   0.16 [0.05-0.25]   2.32 [2.07-2.75]   0.17 [0.08-0.21]
v5_FL        12   5   0.51 [0.42-0.60]   0.19 [0.10-0.32]   2.22 [1.94-2.48]   0.62 [0.51-0.71]
v5_EB         6   8   0.53 [0.44-0.60]   0.24 [0.12-0.34]   2.14 [1.96-2.41]   0.53 [0.43-0.58]
v42_3seeds     3   5   0.32 [0.29-0.36]   0.04 [0.02-0.07]   2.81 [2.73-2.97]   0.47 [0.42-0.53]

GATE FAILED: mean target_pair_same = 0.466 over 3 seeds (seed1001 seed1003 seed1005), threshold 0.25
```

### Reward (S5)

```
### tr_A_v42_latent - outliers removed (12 seeds: 2) - tier list, Welch vs +v4A_std
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +COPA_std                 10     169.4 +/- 10.7        5.6 +/- 0.4        0.8 +/- 0.2       20.2 +/- 1.3       18.2 +/- 1.2   +31.1 (p = 0.000)
                                   per seed: 1001: 164.3  1003: 153.6  1005: 186.7  1007: 158.5  1013: 173.4  1015: 173.8  1017: 176.9  1019: 176.0  1021: 174.4  1023: 156.0
                                   EXCLUDED seed 1009 (150.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 168.9, reward 150.5)
                                   EXCLUDED seed 1011 (134.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 168.9, reward 134.5)
   2 +v5A_fl                   10     145.1 +/- 11.1        5.1 +/- 0.8        1.2 +/- 0.5       22.1 +/- 1.1       20.0 +/- 1.0   +6.8 (p = 0.205)
                                   per seed: 1001: 145.3  1003: 162.9  1007: 133.1  1009: 157.9  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
                                   EXCLUDED seed 1005 (121.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 121.7)
                                   EXCLUDED seed 1011 (109.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 109.7)
   3 tr_A_mag1                  5      141.8 +/- 8.9        4.2 +/- 0.2        1.9 +/- 0.1       19.8 +/- 1.5       17.8 +/- 1.4   +3.5 (p = 0.536)
                                   per seed: 1001: 136.0  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
                                   EXCLUDED seed 1003 (163.1): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 140.1, reward 163.1)
   4 +v4A_std                  10     138.3 +/- 12.0        4.7 +/- 0.8        1.5 +/- 0.5       21.0 +/- 2.0       19.1 +/- 1.9
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2
                                   EXCLUDED seed 1013 (114.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 114.7)
                                   EXCLUDED seed 1023 (111.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 111.5)
   5 tr_A_v5_eb                 5      137.9 +/- 8.4        4.5 +/- 0.5        1.6 +/- 0.3       21.4 +/- 1.0       19.4 +/- 0.8   -0.3 (p = 0.953)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4
                                   EXCLUDED seed 1011 (120.8): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 136.0, reward 120.8)
   6 tr_A_v42_latent                    3     132.9 +/- 10.5        4.1 +/- 0.3        1.9 +/- 0.2       21.0 +/- 1.6       19.1 +/- 1.5   -5.4 (p = 0.497)
                                   per seed: 1001: 136.6  1003: 141.1  1005: 121.0
   7 +AQMIX_memComm            10      127.5 +/- 4.7        4.3 +/- 0.2        1.8 +/- 0.1       17.4 +/- 0.8       15.8 +/- 0.7   -10.8 (p = 0.022)
                                   per seed: 1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
                                   EXCLUDED seed 1001 (113.1): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 113.1)
                                   EXCLUDED seed 1013 (115.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 115.7)
   8 +AQMIX_std                10      108.3 +/- 7.0        3.9 +/- 0.2        2.1 +/- 0.2       15.7 +/- 1.0       14.1 +/- 1.0   -30.0 (p = 0.000)
                                   per seed: 1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1021: 113.4  1023: 104.6
                                   EXCLUDED seed 1001 (129.4): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 129.4)
                                   EXCLUDED seed 1019 (143.2): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 143.2)
   9 tr_A_umbra1                5       20.4 +/- 7.7        2.1 +/- 0.2        3.3 +/- 0.2        4.1 +/- 1.4        3.4 +/- 1.1   -117.8 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1009: 15.1  1011: 23.9
                                   EXCLUDED seed 1007 (39.1): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 22.3, reward 39.1)

### All seeds (no removal), Welch vs +v4A_std
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +COPA_std                 12     164.9 +/- 14.6        5.5 +/- 0.4        0.9 +/- 0.2       19.9 +/- 1.4       17.9 +/- 1.4   +30.8 (p = 0.000)
                                   per seed: 1001: 164.3  1003: 153.6  1005: 186.7  1007: 158.5  1009: 150.5  1011: 134.5  1013: 173.4  1015: 173.8  1017: 176.9  1019: 176.0  1021: 174.4  1023: 156.0
   2 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +11.3 (p = 0.103)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   3 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +6.1 (p = 0.332)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   4 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   +1.0 (p = 0.867)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   5 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   6 tr_A_v42_latent                    3     132.9 +/- 10.5        4.1 +/- 0.3        1.9 +/- 0.2       21.0 +/- 1.6       19.1 +/- 1.5   -1.2 (p = 0.881)
                                   per seed: 1001: 136.6  1003: 141.1  1005: 121.0
   7 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -8.8 (p = 0.079)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   8 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -21.1 (p = 0.001)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
   9 tr_A_umbra1                6      23.5 +/- 10.3        2.2 +/- 0.2        3.3 +/- 0.2        4.4 +/- 1.5        3.7 +/- 1.3   -110.5 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1007: 39.1  1009: 15.1  1011: 23.9

### All seeds, Welch vs +v5A_fl
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v5A_fl
---------------------------------------------------------------------------------------------------------------------------------------------
   1 +COPA_std                 12     164.9 +/- 14.6        5.5 +/- 0.4        0.9 +/- 0.2       19.9 +/- 1.4       17.9 +/- 1.4   +24.7 (p = 0.001)
                                   per seed: 1001: 164.3  1003: 153.6  1005: 186.7  1007: 158.5  1009: 150.5  1011: 134.5  1013: 173.4  1015: 173.8  1017: 176.9  1019: 176.0  1021: 174.4  1023: 156.0
   2 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +5.2 (p = 0.444)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   3 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   4 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   -5.1 (p = 0.419)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   5 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   -6.1 (p = 0.332)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   6 tr_A_v42_latent                    3     132.9 +/- 10.5        4.1 +/- 0.3        1.9 +/- 0.2       21.0 +/- 1.6       19.1 +/- 1.5   -7.3 (p = 0.383)
                                   per seed: 1001: 136.6  1003: 141.1  1005: 121.0
   7 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -14.9 (p = 0.008)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   8 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -27.2 (p = 0.000)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
   9 tr_A_umbra1                6      23.5 +/- 10.3        2.2 +/- 0.2        3.3 +/- 0.2        4.4 +/- 1.5        3.7 +/- 1.3   -116.6 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1007: 39.1  1009: 15.1  1011: 23.9
```

### Homogeneity, every trained seed

```
Homogeneous or complementary? Greedy replays, first 10 S5 scenarios, best_val, every seed.
target_pair_same: pairs of not-carrying agents heading to the same target (< 0.05); mean [min-max].

run       seeds   m      job_pair_same           all_same      distinct_jobs   target_pair_same
v4_std       12   5   0.48 [0.42-0.53]   0.15 [0.10-0.21]   2.29 [2.10-2.46]   0.18 [0.14-0.25]
v4_obs02     12   5   0.47 [0.34-0.56]   0.16 [0.05-0.25]   2.32 [2.07-2.75]   0.17 [0.08-0.21]
v5_FL        12   5   0.51 [0.42-0.60]   0.19 [0.10-0.32]   2.22 [1.94-2.48]   0.62 [0.51-0.71]
v5_EB         6   8   0.53 [0.44-0.60]   0.24 [0.12-0.34]   2.14 [1.96-2.41]   0.53 [0.43-0.58]
v42            3   5   0.33 [0.31-0.36]   0.03 [0.01-0.06]   2.78 [2.72-2.86]   0.48 [0.45-0.53]
```

## 9. DyCon v4.2: the same consensus on v4's explicit jobs (2026-12-14/15)

**What changes against the design above** (`dycon42/explicit.py`, `config/v42.yaml`):
- **jobs:** v4's five named jobs with v4's availability mask, instead of latent jobs;
- **decoding:** v4's deterministic decoding on the claim table, instead of the public decoder;
- **rounds:** 3 fixed rounds (fuse / respond and fuse / announce; user, 2026-12-14), instead of dynamic rounds;
- **replay:** float16 windows.

Fusion, responses, context and losses are as in §3. The first run with dynamic rounds (cap 6) was aborted by the RAM
incident of 2026-12-14 (`results_v42/_aborted_tr_A_v42_K6_20261214`).

**S5, 6 seeds, paired against v4 on the same seeds** (`results_v42/v42_vs_v4_paired.txt`):

| Seed | 1001 | 1003 | 1005 | 1007 | 1009 | 1011 | Mean |
|---|---|---|---|---|---|---|---|
| v4.2 | 141.9 | 154.5 | 149.8 | 146.6 | 158.6 | 153.1 | **150.7 ± 6.0** |
| v4 | 143.4 | 123.1 | 151.3 | 150.4 | 144.4 | 146.6 | 143.2 ± 10.3 |

- The paired difference is +7.5 (p = 0.23): DECISION NOT_WORSE, so v6x was renamed v4.2.
- Defence success 80.4 % against 77.3 %; collected 22.9 against 21.7; delivered 20.9 against 19.8.

**Against the latent version** (seeds 1001 / 1003 / 1005):

| Version | Reward | Defence success |
|---|---|---|
| v4.2 | 148.7 | 84.4 % |
| v4 | 139.3 | 75.4 % |
| v4.2 latent | 132.9 | 68.0 % |

The explicit jobs are what makes the claim consensus work.

**Homogeneity** (`results_v42/v42_homogeneity.txt`):
- same-job pairs 0.46 and distinct jobs 2.33, the same as v4;
- **same-target pairs 0.32 [0.27–0.38]**, 0.29 of them on resources, against v4's 0.18 / 0.17.

This is above the old 0.25 gate, so v4.2's gain does not come from more complementary targets.
The cause is an open question (`docs/TECHNICAL_REPORT.md` Research log §23.4; now Part 7.3.3).

**Radius 0.2 L** (6 seeds, final 2026-12-16): 155.8 ± 3.4 against v4's 155.3 ± 3.9 at the same radius and seeds,
paired +0.5 (p = 0.85): equal. The gain of v4.2 shows at radius 0.1 L only (`results_v42/v42_obs02_paired.txt`).

**Running:** `+v42A` (12 seeds). **Planned:** the v4 ablations repeated on v4.2 (`docs/TECHNICAL_REPORT.md` Research log §23.7; status now in Part 6.14).

