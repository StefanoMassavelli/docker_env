# DyCon dashboard: what every value means

The dashboard (`bash scripts/dashboard.sh` from the host: it starts the dashboard and TensorBoard, opens
http://localhost:8088 and http://localhost:6006, and Ctrl+C stops both) shows **one launch at a time**: the
newest `bash scripts/dycon_train.sh --tag TAG`, or the tag you pass to the script. Everything it shows is read
from `results/<TAG>/`. This page explains every number, curve and drawing on it, plus the progress bars in
the training terminal.

Two words used throughout:

- **Step / environment step.** One time step of one simulated environment. Each run simulates 8 environments in
  parallel, so one tick of the simulation counts as 8 steps. A run of 7,500,000 steps (the default) is therefore 937,500 ticks.
- **Episode.** One game of 145 ticks: a team collects resources, brings them home and defends home from an invader.

---

## 1. Header

| Element | Meaning |
|---|---|
| **DyCon Live Dashboard · TAG** | Name of the launch shown (the folder `results/TAG`). |
| **FOLLOWING NEWEST LAUNCH** / **FIXED TAG** | Following: the page jumps to a new launch as soon as one starts, and the old one disappears. Fixed: you started the dashboard with a TAG and it stays on it. |
| **LIVE** / **DISCONNECTED** | Whether the page can reach the dashboard server. The page refreshes by itself every 3 s, and the episode videos every 1 s. |
| **Results: …** | Folder on disk where this launch is stored. |

---

## 2. "Runs of this launch" table

One row per training run, i.e. one method and one seed (e.g. `dycon/seed1001`).

| Column | Meaning | How to read it |
|---|---|---|
| **Run** | `<method>/seed<N>`: the algorithm and the random seed. | Seeds differ only in their randomness. Compare seeds to see how stable a result is. |
| **Started / Elapsed / Ended** | Start and end time of the run (local time of `assumptions.display_timezone` = Asia/Tokyo, or `$TZ`; with seconds), and the time it has been running. Elapsed stops growing once the run ends. Full ISO 8601 times (local and UTC) are in `<run>/run_meta.json`. | The header shows the same for the whole launch. |
| **State** | `training`: learning. `validating`: pausing to evaluate a checkpoint on the Val set (takes ~30 s, normal). `completed`: finished. `failed`: crashed (see `results/TAG/logs/`). `stopped`: interrupted with Ctrl+C. `stale`: no sign of life for 10 minutes. `finished` / `stopped` / `crashed`: final status written by the run itself when it ends (normal end / Ctrl+C or stop / error). `crashed (no heartbeat)`: the run was killed without being able to write its end (e.g. `kill -9`, power loss): it still says running on disk, but its process is gone and it has not updated `progress.json` for 2 minutes. | `failed` and `stale` need attention. |
| **Steps (done / total)** | Environment steps done, over the planned total, with a bar and a percentage. | The total is rounded down to whole iterations (8 episodes), so it can be a little below the number you asked for. |
| **Reward (100 ep)** | Average **team score per episode** over the last 100 training episodes. | **Higher is better.** Noisy early on: training episodes are partly random (see *epsilon*). |
| **Best Val M1** | Best validation score so far (see §4), and **@** the step at which it was reached. | **Higher is better.** This checkpoint is kept in `best_val/` and is the one used for testing. |
| **Last Val M1** | Validation score of the most recent checkpoint. | If it stays well below *Best*, the run may be getting worse. |
| **Speed** | Environment steps per second of this run. | With 3 runs in parallel on the RTX 5090, about 450–500 each. Drops briefly while validating. |
| **ETA** | Estimated time left = steps left ÷ average speed so far. | Includes the time spent validating. |
| **Last checkpoint** | Step of the newest saved checkpoint. A checkpoint is saved and validated every 100,000 steps. | |
| **Updates** | Number of learning steps (gradient updates) done. There is one every 100 environment steps. | |
| **Obs / K / Reconnect** | Observation mode (`A` = sees everything within its radius; `B` = onboard sensor with a 120° field of view and detection noise) / number of consensus rounds per step (nominal 3) / reconnection of isolated agents (`rule` = default: an agent that heard no message for more than 3 steps is steered towards home; `off` = the brief's DyCon; `obs`, `shaping` = variants). | Lets you tell ablation runs apart. Runs with different Reconnect values are different methods. |

The text above the table on the right counts runs per state, e.g. `3 running`.

### Team score (reward) in this task

Per episode, the team earns:

- **+10 × skill** for every resource picked up. Skill is the agent's efficiency for that colour, from 0.1 to 0.9.
- **+1** for every resource delivered home.
- **+4** when an agent catches the invader.
- **−4** when the invader reaches home.

A team that only loses against the invader can therefore score clearly negative. Values around zero or below are
normal at the start of training.

---

## 3. "Training curves" chart

X axis: environment steps. Choose the curve with **Metric**. One line per run. Tick **mean ± std over seeds** to
see, for each method, the average over its seeds with a shaded band of ± one standard deviation. A narrow band
means the seeds agree.

| Metric | What it measures | What you want to see |
|---|---|---|
| `reward_per_step` | Team score per step (episode return ÷ episode length), averaged over the last 100 training episodes. Same as `reward / 145` normally; the comparable number when `--length_curriculum` makes episodes longer over time. | Going **up**. |
| `episode_length` | Only with `--length_curriculum`: training episode length T(step), growing linearly from 60 to 300. A schedule, not a result. Val and tests always use 145 steps. | A straight line going up. |
| `T_r` | **Role temperature**: how "soft" role choices are. Lowered on purpose from 1.0 to 0.3 during training (0.3 is used for testing). | A straight line going down; this is a schedule, not a result. |
| `balance_loss` | **Team role balance (L_bal)** = −`team_role_entropy`; on by default, `--no_role_balance` removes it. | Going **down** towards −1.10. |
| `acc_loss` | **Agreement loss (L_acc)**: how differently neighbouring agents see the team plan (role table), measured on agents within radio range. Jensen–Shannon divergence; 0 = identical plans, ln 2 ≈ 0.69 = completely different. | Low (close to 0): the agents agree on who does what. |
| `coh_loss` | **Coherence loss (L_coh)**: how much an agent's role changes from one step to the next (switched off for 4 steps after a team change). | Low: roles are stable. |
| `epsilon` | **Exploration**: probability that an agent takes a random action during training, 1.0 → 0.05. | A curve going down; also a schedule. This is why early training rewards are low. |
| `grad_norm` | Size of each learning update before clipping (clipped at 10). The colour head's update is clipped separately and is not included. | No fixed target. Repeated large spikes mean unstable learning. |
| `mi_loss` | **Role-meaning loss (L_MI)**: `mi_nll − 0.1 × role_entropy`. It pushes roles to mean something visible in behaviour. | Going **down**. |
| `mi_nll` | How hard it is to guess an agent's role from its next 4 steps of behaviour. ln 3 ≈ 1.10 = no better than guessing at random. | **Below 1.10** means the roles produce recognisably different behaviour. |
| `q_loss` | **TD error**: how wrong the team's value estimates are about the rewards they then receive. It is the main learning signal. | Rises at first as rewards appear, then settles. It does not need to reach 0. |
| `reward` | Team score per episode, averaged over the last 100 training episodes (same as the table). | Going **up**. |
| `role_purity` | At each checkpoint, the share of agent-steps whose role matches the behaviour it is named after (collect / defend / deliver, see §5). | Higher = clearer roles. Below 0.5 the names are only shown as hints (`role k (~name)`). |
| `role_entropy` | Uncertainty of each agent's own role, from 0 (sure) to ln 3 ≈ 1.10 (undecided). | Decreases as training goes on and the role temperature drops. |
| `team_role_entropy` | How spread the roles are **across the team**: entropy of the team's average role, 0 = everyone holds the same role, ln 3 ≈ 1.10 = an even split. Logged with or without the balance term. | High (well above 0). Near 0 = role collapse: the team uses one role. |
| `target_acc` | Share of training samples where the colour head guesses right. Its labels come from what the agent actually picked up or approached in the next 4 steps. | Going **up**. |
| `target_loss` | Loss of the **colour head**, a small read-only network that guesses which resource colour each agent is going for (red / green / blue / none). It never changes how the agents act. | Going **down**. |
| `total_loss` | `q_loss + λa·acc_loss + λm·mi_loss + λc·coh_loss + λbal·balance_loss` (the λ weights are in the config; the last term only with the role balance on). | Mostly follows `q_loss`. |
| `val_D_colour_conflict_rate` | On Val: per step, how often more agents chase a colour than there are free resources of that colour. | **Low**. The colour is not part of the consensus, so this is not prevented. |
| `val_D_colour_switch_rate` | On Val: how often an agent's colour target changes from one step to the next. | **Low**: agents stick to a target. |
| `val_D_role_spread` | On Val: per step, entropy of the histogram of the agents' own roles (argmax), averaged over steps. 0 = all agents in one role; ln 3 ≈ 1.10 = three roles evenly used. | **Not near 0**. |
| `val_D_target_acc` | On Val: colour head vs the colour the agent visibly heads to. | Going **up**. |
| `val_M1` | Validation score at each checkpoint (see §4). | Going **up**. |

---

## 4. "Validation" chart

Every 100,000 steps, each run plays the 200 fixed **Val** episodes with **no random actions**. The Val episodes
have teams of 3, 4 or 5 agents, like training. The point is the average team score: **Val M1** (M1 = mean
episodic reward). Because the 200 episodes are always the same, points can be compared over time and between
runs. The highest point is the "best" checkpoint kept for testing. The final reported results use other, separate
test sets, which the dashboard never shows.

---

## 5. Live episodes (the three videos)

Each video is a full episode played by the run's **latest policy**. Its length grows with training: T = 60
steps at step 0, up to 300 at the end (`assumptions.length_T0` / `length_Tmax`), so early policies get short
clips. Start the dashboard with `--fixed_length` for 145-step videos. The footer shows the length. The policy is saved by training every
~15 seconds; the footer shows from which step. The policy acts with no random actions. When a video ends, the
next one is a **new random episode** with the newest policy. If none is ready yet, the same video plays again.
Use **Run** to choose which seed to watch. The videos are made by separate low-priority processes, so they do not
slow training.

| View | What it shows |
|---|---|
| **Training-like (3–5, fixed)** | 3, 4 or 5 agents that stay the whole episode, like training. |
| **Large team (6–8)** | 6 to 8 agents: more than ever seen in training, a test of how the policy scales. |
| **Dynamic team (3–5)** | Agents join and leave every 8–12 steps (team size stays 3–5), a test of re-agreeing on roles. |

### What is drawn

| Element | Meaning |
|---|---|
| **Orange dots** with a **number** | **Agents** (always orange); the number is the agent's id. |
| **White dot** inside an agent | The agent is carrying a resource home. |
| Big **black** circle in the centre | **Home**: resources must be brought here; the invader is heading here. |
| Black **rhombus** (diamond) | **Invader**: catch it before it reaches home (+4), otherwise −4. |
| **Red / green / blue** circles | **Resources** of three colours. Each agent has a different skill per colour. A new one appears when one is picked up. |
| **Ring** around an agent | **The colour the agent is going for**, as guessed by the colour head: **red**, **green**, **blue**, or **grey** = none (delivering, defending or wandering). |
| **Dashed** ring | The colour head disagrees with what the agent visibly does (the behavioural readout). |
| **Thin coloured line** from an agent to a resource | The resource the agent is visibly heading to: the closest free resource within its view that its velocity points at. |
| **Tag** under an agent (`collect` / `defend` / `deliver`) | The agent's **role**. DyCon learns 3 roles without names; each one is named after the behaviour it matches best (`role_names`). `role k (~name)` = weak match. |
| Light **white halo** around an agent | What the agent can see (observation radius, 0.1 × map side). |
| **Light-amber lines** between agents | Radio messages delivered this step: they exchange their role plans. **Thick** = both directions, **thin** = only one direction (the other was lost). No line = out of radio range (0.4 × map side) or message lost. |
| Top bar: `t= / agents= / return=` | Step of the episode (0–145), agents currently in the team, team score so far. |
| Strip under the arena | The legend of all the symbols above. |
| **Events** strip at the bottom | Timeline of the episode: ▲ green = an agent joins, ▼ red = an agent leaves; the orange bar is the current step. |
| Expanding **green ring**, "*k* joined" | An agent has just joined (fades in over 8 frames). |
| Shrinking **red ring** around a faded dot, "left" | An agent has just left; it is shown at its last position for 8 frames. |
| Footer, left: `agents N (+k changes) · return R` | Team size at the start, number of join/leave events in this episode, final team score. |
| Footer, right: `policy @ S steps (live / checkpoint)` | Training step of the policy being shown, and where it was loaded from. |

**Reading the colours and roles honestly.** The ring, the line and the role names *describe* what the
agents do. They do not drive it: the colour is chosen inside the agent's Q-head, and the team plan agrees
only on collect / defend / deliver, not on colours. Two collectors can therefore chase the same colour;
`val_D_colour_conflict_rate` counts how often.

The COPA / A-QMIX baselines have no roles and no colour head. Their videos show no role tags, and their
rings come from the behavioural readout, so they are never dashed.

Slower playback: start the dashboard with `--fps 6` (default 12), or render with `--fps`.
To render chosen stored scenarios of a checkpoint to GIF or MP4 with the same drawing (the slow-event sets
`D3to5_slow`, `D5to3_slow` and `Dvar_slow` work too):
`bash scripts/dycon_render.sh --checkpoint results/TAG/dycon/seed1001/best_val --scenario_set S5 --count 3 --format mp4`.

---

## 5b. "Strategy matrix" page (button in the header, or http://localhost:8088/strategy)

Shown only for runs trained with `--strategy_matrix`, or backfilled afterwards with
`python3 -B -m dycon.strategy --run results/TAG/dycon/seed1001`.

At every checkpoint, the run replays **one fixed val35 scenario** (a static team, like training) with
no random actions. It records every agent's own copy of the team plan at every step.

| Element | Meaning |
|---|---|
| **Checkpoint** slider | Which checkpoint (training step) to look at. Move it to see how the plan changes as training goes on. |
| **Step t** slider / **Play** | Time inside the 145-step episode; Play animates it (4 / 10 / 25 steps per second). |
| **Letter matrix** | One square per (row i, column j): the role that **agent i believes agent j plays** in i's own copy of the plan, i.e. the most probable role of row j of P_i. **c** = collect, **D** = defend, **r** = deliver (retrieve). The diagonal (outlined) is each agent's own role. A blank square = agent i has not heard about agent j yet, or one of them is absent. Hover a square to see the three probabilities behind the letter. A column with the same letter all the way down = the team agrees about that agent. |
| **D_t** curve | Consensus disagreement at each step: mean Jensen–Shannon divergence between the copies of agents in radio range, on rows both hold. **0 = they agree**; ln 2 ≈ 0.69 = completely different. `n/a` when no two agents are connected. Click to jump to a step. |
| **Role over time** strip | One line per agent: the colour of the role it gives *itself* (its own row's argmax) at each step; brighter = more certain; black = absent; white line = current step; ▲ / ▼ = join / leave (none in this static scenario). The bottom line **team** stacks the share of active agents in each role: one colour only = all agents in the same role (collapse). |
| Role names | The latent roles named after the behaviour they match best at that checkpoint (`role_names.json`); a role matched to no behaviour shows its number instead of a letter. |

**What the numbers behind the letters are.** Every agent keeps its own copy of the team plan: a table
P_i with one row per agent and one column per role, where each row is a probability distribution
(softmax of the plan logits at the role temperature, summing to 1). P_i[j, r] = how likely agent i thinks
it is that agent j plays role r. The letter shows the largest of the three. The consensus makes the copies
of the *same row* agree between agents; it does not make different rows differ.

**Why runs before the role balance show one letter everywhere.** In T_run1 every agent gives itself the
same role 65–95 % of the time. Nothing in the original loss rewards a team for spreading its roles, and
L_MI alone is even minimised when everyone holds one constant role (a constant is trivially predictable).
The team role balance (`loss.use_balance`, on by default for new runs) adds −H(mean role of the team),
which turns L_MI into a true mutual information: roles must differ across agents and be visible in
behaviour. Watch `team_role_entropy` and `val_D_role_spread` to check it works.

---

## 6. Terminal progress (`bash scripts/dycon_train.sh --tag TAG`)

Redrawn every 2 seconds:

```
dycon/seed1001  [██████░░░░░░░░░░░░░░░░░░] 1,234,560 / 5,000,000 ( 24.7%)  rew   -3.21  bestVal   -2.80   480 st/s  ETA 2h11m  training
dycon/seed1003  [██████░░░░░░░░░░░░░░░░░░] 1,232,240 / 5,000,000 ( 24.6%)  rew   -4.02  bestVal   -3.10   478 st/s  ETA 2h11m  validating
TOTAL           [██████░░░░░░░░░░░░░░░░░░] 2,466,800 / 10,000,000 ( 24.7%)
```

| Field | Meaning |
|---|---|
| bar + `done / total (%)` | Environment steps done / planned for that run. **TOTAL** sums all runs. |
| `rew` | Reward (100 ep), as in the table. |
| `bestVal` | Best Val M1 so far (`-` before the first checkpoint). |
| `st/s` | Steps per second. |
| `ETA` | Time left for that run. |
| last word | `starting`, `training`, `validating`, `completed`, `failed` or `stopped`. |

The block is redrawn **in place**: each redraw erases the previous one. Lines are cut to the window width
(ending in `…`) so they never wrap; widen the terminal to see the full line. Lines such as `START …`,
`DONE …` and `FAIL …` appear above the bars when a run starts or ends. The full output of
each run is in `results/TAG/logs/<method>-seed<N>.log`.
