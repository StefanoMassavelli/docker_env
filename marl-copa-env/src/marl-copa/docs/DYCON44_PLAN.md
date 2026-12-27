# DyCon v4.4: plan and decisions

Branch `v4.4`, from `reorg-v43` (263d651). Worktree `/home/msmarl3/docker_env_v44`. Status: planned
2026-12-19 (grilling, D1-D19). **Code written 2026-12-23** on the user's request ("write code for v4.4 before starting the
campaign on 4.3; train 6 seeds of v4.4 after training 4.3"): package `dycon44/`, both arms right after v4.3 in
`scripts/chain_ablations_20261217.sh`.

**Result (2026-12-24): clearly worse than v4.2** (128.4 and 127.7 against 150.7, 6 seeds), so by D19 no 12-seed run. Report Part 4.10.

### As built (2026-12-23), where it differs from the plan below
- `observe_reported` is a new function in `dycon44/agent.py`; the encoder is the existing `MapTokenEncoder`
  (`dycon4/agent_noplan.py`) without its visible-landmark tokens.
- Map quality (D17) is a replay tool, `dycon44/map_quality.py`, not a training metric: the agent must never receive the
  simulator's truth, and this way v4.2 and v4.3 are measured with the same code. It also reports coverage.
- The later ablations (D18) have no flags yet, except (d), which is a change of the three `v4.ttl_*` values.
- Claim messages repeat position, held colour and `c`, so an agent whose observation message was lost can still use the
  sender's claims.

## The user's request (2026-12-19, as given)
> So the map now gets encoded with the observation. And based on that comes the claim, and then there's the consensus
> on the claim that can either be handcoded or learned. So how does the map update? No more map merging. The map is
> single for every agent, and it keeps the memory, and after a certain time the objects disappear from the map because
> they are found to be non-reliable information. [...] Also, on the communication rounds, I want the agent to exchange
> information of the observation. What comes from other agents' observation can come inside the map. Doesn't matter if
> it's solid or not. Doesn't need no merge, no learn things. Just put it inside the map. That's it. And what they can
> communicate is their own observation. No map, observation only.

## What changes from v4.2 / v4.3 (facts from the code, 2026-12-19)
| Part | v4 / v4.2 / v4.3 today | v4.4 (user) |
|---|---|---|
| Map | one per agent, 8 fixed slots (0 home, 1-6 resources, 7 invader) × (info, present, x, y, age) (`dycon4/tasks.py:11-12`) | one per agent, keeps memory |
| Own update | `observe()` (`dycon4/tasks.py:116-156`): age +1, invader predicted moving home, expiry by TTL (resource 60, invader 30, absent 10), own sighting, seen-empty (mode A), home fixed | same idea: memory + objects disappear after a time |
| Messages | psi = own position + held colour + the whole MAP (46-d) + claims | **own observation only** (no map) + claims |
| Teammates' info | `merge()` (`dycon4/tasks.py:178-209`): per landmark the freshest entry of the received maps wins | **no merge**: teammates' observations are written straight into the receiver's map |
| Encoder | encodes the local observation; the map reaches the claims through hand-built proposal features / availability | **map encoded together with the observation**; the claim comes from that encoding |
| Consensus | v4.2 learned response / v4.3 fixed rule | **switch: hand-coded (v4.3 rule) or learned (v4.2)** |

## Decisions
### Round 1 (2026-12-19, user accepted every recommendation)
| # | Topic | Decision |
|---|---|---|
| D1 | Map format | v4's 8 fixed slots (home, 6 resources, 1 invader) × (info, present, x, y, age); 1-invader limit kept |
| D2 | Message = own observation | sender's own position + this step's sightings in absolute positions (slot, present); exactly the input of its own `observe()`; no history, no map |
| D3 | Teammate observation → my map | through the same `observe()` rule as my own sighting (sighting + seen-empty), at age = message delay (0-2); an entry is overwritten only if the incoming one is not older; own sighting wins ties. No learning, no map comparison |
| D4 | Forgetting | fixed per-type lifetimes as v4: resource 60, invader 30, absent 10 steps; tunable (ablation) |
| D5 | Invader motion model | kept (moves straight home); dropping it = later ablation |
| D6 | Map + observation encoding | the 8 landmark tokens of the attention encoder carry the MAP entry (position, present, age); mask = known in my map (a visible object = an entry of age 0) |
| D7 | Claims | as v4.2/v4.3 (own job + predictions of teammates, 5 explicit jobs, softmax certainty) from the new encoding; rule availability mask kept |
| D8 | Consensus | switch `v44.consensus: rule | learned` (v4.3 freshness-first rule / v4.2 learned response); both trained |
| D9 | Rounds per step | 1 observation round (maps update, then encode + claim) + 3 claim rounds; message count reported |
| D10 | Relaying | none: an agent sends only its own observation (1 hop per step) |
| D11 | Training | after the ablation chain; both arms, 6 seeds (1001-1011), 3 parallel, S5, paired vs v4.3 and v4.2; results in `ablations/v4.4/` |
| D12 | Code layout | package `dycon44/` over `dycon43`/`dycon42`; configs `v44_rule.yaml`, `v44_learned.yaml` |

### Round 2 (2026-12-19, user accepted every recommendation)
| # | Topic | Decision |
|---|---|---|
| D13 | Message extras | observation + own position + held colour + characteristics `c` + claims (the claimant priority travels inside the claim, as v4.3); no map, no teammate data |
| D14 | GRU | kept (as v4.2/v4.3), so the comparison changes only map + communication |
| D15 | Observation mode | mode A only for now ("seen empty" exists only in mode A) |
| D16 | Teammates in the encoder | agent tokens stay masked by my own visibility; teammates out of view reach the claims through their messages (v4.2 path) |
| D17 | Map-quality metrics | logged for v4.4 and (for comparison) v4.2/v4.3: fraction of correct entries, mean position error, fraction of stale entries, against the simulator's truth; diagnostics only |
| D18 | Later ablations (listed, not trained in the first batch) | (a) no observation round; (b) encoder without map (current observation only); (c) always overwrite; (d) one lifetime for all; (e) no invader motion model; (f) 2-hop relay |
| D19 | After the 6-seed results | 12 seeds (like `+v42A`) only if not significantly worse than v4.2 paired on S5 (the v6 -> v4.2 rule); the user picks the arm |

### Defaults that follow from the decisions (no question asked)
- The observation round uses the same radio as every other round: range, packet loss and per-episode delay 0-2
  (`dycon/config/dycon.yaml:47`).
- Joiners and episode start: the map starts empty except home (`tasks.init_map`), GRU h = 0, as v4.
- Losses: as v4.2 (TD + L_job + L_pred + L_int); nothing about the map is learned.
- A seen-empty or expired entry: the token keeps present = 0 while the entry is known (so "gone" is information); an
  expired entry is masked out.
- No code before the user's go after the reminder.

## Implementation plan (for when the user says go)
1. **`dycon44/` package** over `dycon43` (rule arm) and `dycon42` (learned arm), the same install / entry-module
   pattern (`dycon43/install.py`).
2. **Messages** (`forward_step`): an observation round before the claim rounds. Payload =
   `[own position 2; held colour 4; c; sightings 8 × (seen, present, x, y)]`, replacing `psi` (no map). The claim
   rounds carry the claims as v4.2/v4.3. The `cc` / `cpsi` caches keep the teammate position, held colour and `c` from
   the observation message (prediction inputs, D13).
3. **Map update:**
   - `observe()` for my own inputs.
   - Then the same rule once per received observation (the sender's sightings and view at age = delay; never older
     than the held entry; on equal age my own wins).
   - `merge()` is no longer called. A small pure function `observe_reported(M, report, delay, prm)` reuses the
     sighting / seen-empty code of `dycon4/tasks.py:136-148`.
4. **Encoder:** the landmark tokens are fed from the map (x, y, present, age / age_scale) with mask = info, instead of
   the current visibility (D6). This is done in a subclass of `dycon.modules.encoder.LocalEncoder` (mode A branch).
5. **Claims and consensus:** unchanged code paths. The switch `v44.consensus` selects the v4.3 rule (`V43Agent`) or the
   v4.2 learned response (`V42Agent`).
6. **Metrics (D17):** map vs truth in the recorder, plus `msgs_per_step` (4 rounds: 1 observation + 3 claim).
7. **Configs:** `dycon44/config/v44_rule.yaml`, `v44_learned.yaml` (v4.2 / v4.3 configs plus `v44:`). Each D18
   ablation is a flag, default off.
8. **Chain:** `scripts/chain_v44_<date>.sh` on the `chain_arm.sh` pattern: 2 arms × 6 seeds, 3 parallel, paired vs
   `tr_A_v43` and `tr_A_v42`, into `ablations/v4.4/<arm>/data/`.

## Tests (to write with the code)
- A teammate's sighting appears in my map at age = delay. An older report never overwrites a newer entry. My own
  sighting wins ties. A teammate's seen-empty clears an entry.
- Lifetimes: entries expire at 60 / 30 / 10. The invader prediction still runs.
- No map content leaves an agent: the message holds only own-step data (shape and contents checked).
- Encoder: a remembered, unseen landmark reaches `e_i` (gradient / masking test). With the map off (D18 b) it does not.
- Both consensus arms build and step. The rule arm keeps v4.3's theorem tests green.
- Map-quality metrics on a hand-built case.

## Verification and cost
- Unit tests in the container (unittest, CPU). Then a 200k-step probe per arm (seed 1001), with the map metrics
  logged.
- The cost per 6-seed arm should be like v4.2's (about 10.5-12 h at 3 parallel, measured for noCons / lmerge). The
  extra round adds message work, not network size.
- RAM: about 11 GB per training (v4.2); 3 at once is allowed.
- 2 arms ≈ 21-24 h of training after the ablation chain (that chain ends about 2026-12-26/27).

## Risks
- Observation-only sharing gives less coverage than map sharing: information travels 1 hop per step, and nothing from
  a teammate's past reaches me. Expect a worse map (D17 measures it). The campaign's `noMap` (no map sharing) arm is
  the closest existing evidence.
- The message is bigger than psi on steps with many sightings (8 × 4 + 6 + |c| vs 47). This matters only for the
  report.
- The 1-invader slot limit is still there (known restriction).

## Open questions
None after round 2. The plan is complete pending the user's confirmation. Reminder: daily check from 2026-12-26 for the
ablation chain's end (session cron + memory note `project-dycon-v44-plan`).
