# dycon45/: DyCon v4.5, shared values and one exact assignment

*User 2027-01-01 (plan of the paper ladder). Code 2027-01-01, not trained yet.*

## In short

### What it does
Ladder step 5 (A-QMIX + memory + own map + shared map, `dycon4/aqmix_comm.py`) plus a plan. Every step:
1. each robot scores every task it knows (6 resources, up to 3 invaders): how much would the **team** gain if I took it,
   compared with my private option (scout, or bring my load home);
2. three radio rounds: each robot sends its map and a table "robot x task"; per robot the newest row wins;
3. every robot runs the **same exact solver** on its table: one robot per target, best total gain. Home is the only target that
   several robots may share;
4. the robot's own job and target enter its Q-network, as in v4.

**Theorem** (checked in `tests/test_v45.py`): no message loss, no delay, and every robot within 3 hops of the others it is connected
to: all of them hold the same table, so they compute the same plan, and no two of them go to the same target. With a delay d
a robot plans with its own row of d steps ago, the version its neighbours hold (`v45.sync_delay`); this keeps the agreement for
robots that hear each other directly.

### What it needs (inputs)
- Observations: the local keys of v4, mode A; mode B runs with `--ego`, not trained. Own skills are an input of the values and of the encoder (they were not in v4 to
  v4.4, report problem 30).
- Message per round: map, skills, and up to 6 rows of 20 numbers (position, held colour, skills, 9 gains).
- Config: one of `config/*.yaml` below.

| Config | Arm |
|---|---|
| `v45.yaml` | v4.5, encoder of ladder step 5 (map and teammates are tokens) |
| `v45_local.yaml` | the same with v4.2's information flow: map and teammates reach the action only through the plan |
| `v45_goal.yaml` | the action network reads only the robot itself, the teammates in sight and its task, so the robot needs its plan (`docs/PLAN_NEEDED_PROPOSAL.md`) |
| `v45_twin.yaml`, `v45_local_twin.yaml`, `v45_goal_twin.yaml` | twin: gains are not sent, every robot predicts its teammates and solves alone (ladder step 6) |
| `v45_hand.yaml`, `v45_local_hand.yaml`, `v45_goal_hand.yaml` | hand-written values, same solver (ladder step 7) |

### Where the learning is
- **Value network**, shared by all robots and tasks. Target: `dQ_tot/dQ_i x (max Q_i(task) - max Q_i(private option))`, so the
  gains of different robots can be compared. Measured in units of 0.05, the usual gap between two jobs in trained agents.
  MSE, weight 0.1.
- **Predictor** of a teammate's gains, for robots not heard for more than 6 steps (and for the twin). MSE, 0.1.
- **Intent loss**: a second output of the value network predicts the first landmark the robot really uses in the next 12 steps.
  The label comes from the environment (`touch`), recorded before a taken resource reappears elsewhere. Cross-entropy, 0.1.
- The solver has no parameters. Exploration: with probability epsilon a robot claims one random task.

### What it achieves
S5, 6 seeds, all kept: encoder `tokens` 125.7, as A-QMIX with shared maps (125.3); v4.2 has 150.7 on the same seeds. The trained robots
do not use their plan: a random task costs nothing (`scripts/oneoff/plan_follow_test.py`). Encoder `goal` answers this; not trained yet.

## Files
`agent.py` (step, values, losses), `solver.py` (exact assignment), `tasks45.py` (task list, features, hand-written values),
`install.py` (patches on top of `dycon44/install.py`), entry modules `train`, `run_seeds`, `final_eval`, `evaluate`, `periodic_eval`.

## Limits
- Agreement is guaranteed inside 3 hops only. The counter `cons_disagree` in `episodes.csv` measures the rest, `same_target` how
  often two robots share a target.
- At most 3 invaders; training sees one.
- One robot per task: two slow robots cannot be sent to the same invader.

Tests: `python3 -B -m unittest dycon45.tests.test_v45 dycon45.tests.test_solver`.
