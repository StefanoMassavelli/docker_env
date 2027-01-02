# Proposal: robots that need their plan (2027-01-02)

**Approved by the user on 2027-01-02** (encoder `goal` and the pilot). The pilot runs after ladder step 4.

## The problem
A consensus can only pay if the robots act on the plan. Today they hardly do (S5, trained robots, paired):

| Method | Seeds x episodes | Own plan | Random plan | No plan |
|---|---|---|---|---|
| v4.2 | 6 x 300 | 150.7 | +0.2 (p 0.74) | -1.2 (p 0.03) |
| v4 | 6 x 300 | 143.6 | -3.2 (p 0.001) | -10.1 (p 0.04) |
| v4.5, encoder `tokens` | 2 x 100 | 131.6 | +0.9 | +0.9 |
| v4.5, encoder `local` | 3 x 100 | 112.8 | -2.9 | -3.6 |

The action network reads the robot's whole view and memory next to the target. It can choose a good move without the target,
so training has little reason to use the target.

## The change: one more encoder, `goal`
The action network loses what makes the plan superfluous. Everything else of v4.5 stays (map, radio, values, solver, losses).

| Part | Reads today | Reads with `goal` |
|---|---|---|
| Values "robot x task" | memory, task features | the same |
| Action network | memory (everything seen), job, target | own position, velocity, load, skills; visible teammates; job, target |

Resources and invaders reach the action only through the chosen task. Nothing the robot sees is lost: its own sightings are in
its own map, so they are in its own task list. Scouting stays the private option.

- **Code:** one value of `v45.encoder`, a small network in place of the encoder's landmark tokens, and no access of the action
  network to the memory. The twin, the hand-written values and v4.6 use the same switch.
- **Ladder:** steps 7 and 8 minus step 6 then compare robots that all depend on their plan.

## Pilot before any long training
1. 3 seeds of `goal` with exchange and 3 seeds of its twin, 7.5 M steps, normal map: about 10 h in total (measured: 4.7 h per 3 seeds).
2. Plan test (`scripts/oneoff/plan_follow_test.py`) and S5.
3. Go on only if all three hold:
   - a random plan costs at least 15 points (the robots need the plan);
   - the mean is at least 125 (not worse than A-QMIX with shared maps);
   - the version with exchange is above its twin.

These limits are my proposal. With 3 seeds the last one is a hint, not a proof.

## Risks
- **The level may fall.** Scripted robots that only walk to agreed targets reach 117 on S5; v4.2 reaches 150. A result such as
  "consensus pays, but robots without a plan are better" is possible.
- **Ladder step 6 no longer adds only the plan:** it also takes something away from the action network. The paper must say so.
- **Values must be learned well**, because every mistake of the plan now costs reward. v4.5's values are small so far.

## Other ways, not recommended
| Idea | Why not |
|---|---|
| A bonus for following the plan | changes the objective; robots may follow bad plans for the bonus |
| Hide the plan's alternative only sometimes (dropout) | adds a parameter to tune; the robots can still ignore the plan at test time |
| Training on harder maps | excluded by decision Q9; robots could ignore the plan there too |
