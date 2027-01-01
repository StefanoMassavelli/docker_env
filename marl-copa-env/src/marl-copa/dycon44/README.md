# dycon44/: DyCon v4.4, agents share observations, not maps

*User 2026-12-19 (plan and decisions D1-D19: [`docs/DYCON44_PLAN.md`](../docs/DYCON44_PLAN.md)), code 2026-12-23,
trained 2026-12-24.*

## In short

### What it does
A thin layer in front of v4.3 (`rule` arm) or v4.2 (`learned` arm). Every step:
1. each agent updates its own map: memory, lifetimes (resource 60 steps, invader 30, "gone" 10) and its own sightings;
2. **observation round**: each agent sends what it sees *now*; receivers write it into their own maps, at the age of the
   message delay and never over a fact that is as new or newer. No map is sent, relayed or merged, and nothing here is
   learned (`agent.py`, `observe_reported`);
3. the map entries are the encoder's landmark tokens, so map and observation are encoded together (a visible object is
   an entry of age 0);
4. the claims come from that encoding, followed by the 3 claim rounds of the base version.

### What it needs (inputs)
- Observations: mode A, the local keys of v4.2.
- Observation message: position, held colour, skills `c`, this step's sightings. Claim message: position, held colour,
  `c`, claims.
- Config: `config/v44_rule.yaml` or `config/v44_learned.yaml`. `consensus.K: 4` = 1 observation round + 3 claim rounds;
  `v4.share_map` must be false.

### Where the learning is
As in the base version, with one change: the encoder has a map-token input (`MapTokenEncoder`, `dycon4/agent_noplan.py`)
instead of the visible-landmark input. `rule`: the consensus has no parameters. `learned`: v4.2's response `Delta_self`.

### What it achieves
S5, 6 seeds, all kept: **clearly worse than v4.2**, on every seed (`ablations/v4.4/<arm>/data/v44_<arm>_paired.txt`).

| Rank | Run | Reward | Paired vs v4.2 |
|---|---|---|---|
| 1 | v4.2 (`tr_A_v42`) | 150.7 ± 6.0 | |
| 2 | v4.4 `rule` | 128.4 ± 2.8 | −22.3 (p = 0.0001) |
| 3 | v4.4 `learned` | 127.7 ± 3.4 | −23.0 (p < 0.0001) |

The two arms are equal (−0.7, p = 0.23), so the kind of consensus is not the cause. The maps are poorer than v4.2's (22 % of the
objects known against 28 %), but better than v4.2's without map sharing (10 %), which still scores 138.1. Messages and encoder
input were changed together, so the cause is not separated: report Part 4.10. `python3 -B -m dycon44.map_quality --tags ...`
measures the maps.

## Limits
- One hop: a teammate two hops away, or its past, never reaches my map.
- One invader slot. Mode B runs (with `--ego`) but was never trained.
- 4 radio rounds per step instead of 3 (decision D9), so the comparison with v4.2 / v4.3 also gives v4.4 one more chance
  per step to hear a teammate under packet loss.
- The communication-volume metric counts the full message size in every round, so it overstates v4.4: its claim
  messages carry no landmarks.

Tests: `python3 -B -m unittest dycon44.tests.test_v44`.
