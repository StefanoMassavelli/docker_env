# dycon46/: DyCon v4.6, learned negotiation

*User 2027-01-01 (plan of the paper ladder). Code 2027-01-01, not trained yet.*

## In short

### What it does
DyCon v4.5 with one part exchanged: the exact solver is replaced by a negotiation that is learned. Map, encoder, tasks, values
and losses are v4.5's (`dycon45/README.md`). Every step:
1. a robot starts with its own gains per task as scores, and a hidden message of 16 numbers;
2. after radio rounds 1 and 2 it reads the messages it heard with attention, one question per task, and changes **its own**
   scores and message. Nobody changes the scores of another robot, and a score moves by at most 5 (five usual gaps
   between two jobs); without this limit the scores grew without end in the first 200k-step test;
3. round 3 carries the final scores;
4. last check, without parameters: a robot takes its best task, unless a teammate it knows claims that task with a higher score;
   then its next best one.

### What it needs (inputs)
As v4.5. A row on the radio has 37 numbers instead of 20 (version and hidden message added).

| Config | Arm |
|---|---|
| `v46.yaml`, `v46_local.yaml` | v4.6 with the encoder of ladder step 5, or with v4.2's information flow |
| `v46_goal.yaml` | with v4.5's encoder `goal`: the action network sees only its own state, teammates in sight and its task |
| `v46_twin.yaml`, `v46_local_twin.yaml`, `v46_goal_twin.yaml` | twin: no scores and no hidden messages are sent |

### Where the learning is
v4.5's three losses, plus two paths into the messages:
- the TD loss of the team, through a straight-through choice of the task;
- `L_neg`: the expected team pay-off of the choices, when a target claimed by two robots goes to the higher score. It teaches a
  robot to leave a task to a teammate that gains more, and to look for another one. **Added to the approved design**: the TD loss alone makes Q more accurate, but
  does not prefer better choices.
  Weight 1.0 (`v46.lambda_neg`), with the TD path on: chosen on 2027-01-02 from 200k-step probes with one seed. Without the TD path the
  reward and the disagreement were the same, but more scores fell below 0.

The last layer starts at 0, so an untrained v4.6 begins with v4.5's values as scores.

### What it achieves
Not trained yet.

## Limits
- No guarantee of the best plan. The last check gives one plan to robots that all hear round 3 of each other; a robot two or
  three hops away may hold older scores.
- The other limits of v4.5 apply.

Tests: `python3 -B -m unittest dycon46.tests.test_v46`.
