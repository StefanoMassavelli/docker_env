# Review of DyCon v4 and v4.2, strictness 1 of 3 (workshop)

- **Date:** 2026-12-27
- **Git commit reviewed:** `0e9f661a` (`git rev-parse --short HEAD`)
- **What was reviewed:** `docs/TECHNICAL_REPORT.md` (called "the report" below; Parts 1, 4.4, 4.5, 4.10, 5, 6 and 7 in detail, the other
  parts by search), the READMEs of `dycon4/`, `dycon42/` and `ablations/v4.2/`, the start of `docs/ABLATION_PLAN_LEARNING_LAYERS.md`,
  the parts of the code that a claim depends on, and the stored S5 results. Paths are relative to `src/marl-copa/`. The reviewer read no
  other review. A separate checker then tested every claim and wrote the last two sections; only the checker read the
  workshop review of 2026-12-23.
- **Standard applied.** I read as a constructive reviewer for a specialised workshop. I ask three things. Is the idea clear and
  interesting? Do the main claims have basic support? Can a reader follow the text? I accept 6 to 12 seeds, results that are not
  significant, and open questions, if they are stated honestly. I report what would confuse or mislead a reader, and I propose a
  concrete change for each point. When the report already admits a weakness, I say so and judge only what remains.

**Terms.** *S5* is the main test set (5 agents, 1000 episodes per seed). *memComm* is the baseline `+AQMIX_memComm`: A-QMIX with memory,
map and the same radio, but no plan. *noCons* is an arm without the agreement step. *Skill per pick-up* is the mean skill of the agent
for the colour it picks up; the reward of a pick-up is 10 times this number. *Conflict rate* is the project's `M3_conflict_rate`: how
often two connected agents hold a different job for the same agent. Proofs marked **[script]** are lines of the output in the appendix,
where the full script and command are given.

---

## 1. Summary and recommendation

**Summary.** A team of robots collects coloured resources and stops an invader. Each robot sees a small disc and has an unreliable
radio. DyCon gives each robot a shared map and five named jobs (three harvest colours, intercept, scout). The robots exchange who does
what, and a fixed rule turns the job into a target that the action network reads. v4 averages the robots' plans. v4.2 exchanges claims
(a job with a certainty) and keeps the strongest one. On 12 seeds v4 scores 134.1 and v4.2 scores 144.6. A-QMIX scores 113.0, memComm
125.3, and COPA, whose coach sees everything, 164.9. Training without the agreement step costs nothing measurable, in v4 and in v4.2.
Switching it off in a trained v4 costs 2.5 points (p = 0.0026, report line 2944). The named jobs with visible targets matter more while
the agents learn. The shared map possibly matters too (−12.6 without it, p = 0.077).

**Recommendation: minor revision.** Three reasons decided it.
1. The idea is clear, the comparison with the baselines is good, and the ablations are reported honestly, also when they go against the
   method (S1 to S4). This is useful for a workshop.
2. The story does not yet match the evidence. The method is presented as a consensus method, but no measurable gain in training comes
   from the consensus (M1), and the agents do not choose colours by skill, which is the first motivation given for the task (M2).
3. The text contradicts itself in several places, because updates were added without correcting the old sentences (M5).

All major concerns can be resolved with text changes and with data that already exist. No new training is required for acceptance.

---

## 2. Strengths

### S1. The report states its negative result openly
The report says at the start that the agreement is worth little in reward, and it repeats this in the results and in the ablations.
- **Proof:** report line 237: "**The agreement itself is worth little in reward.**"; line 670: "**The consensus is not where the reward
  is.**"; line 2949, on the claim that v4.2 needs its claim exchange: "**not supported**"; line 3568, in the ablations: "switching off
  the agreement step costs nothing measurable".
- **Why it matters:** A reader can trust the other claims more, and other groups can avoid the same wrong expectation.

### S2. The baseline memComm asks the right question
It gives A-QMIX the same map, memory and radio as v4, but no plan. So the comparison is not "communication against no communication".
v4.2 beats this baseline clearly. This is the strongest result against a baseline with the same kind of information, and the report does
not state it: its tables test memComm against v4, not against v4.2.
- **Proof:** the design is at report line 2467: "v4's information (memory, map, messages) without the plan and the consensus".
  **[script]** `reward: v4.2 - memComm = +19.332 [12.361, 26.303] p = 0.0001, higher on 11 of 12`. A search for `+19.3` in the report
  (`grep -n '+19\.3' docs/TECHNICAL_REPORT.md`) finds only two lines, 2798 and 6097, and both are about v4 against A-QMIX on S3.
- **Why it matters:** This is the best answer to "why not just communicate?". It should be in the main results, together with the remark
  that v4.2 keeps its reward without the claim exchange (M1).

### S3. The ablations are broad, paired and corrected for multiple tests
Each v4.2 arm of the chain switches off a named part (`noMem` switches off two memories) and uses the same 6 seeds. Part 6.15 gives
intervals and corrected p-values, and it warns that the reference seeds are favourable.
- **Proof:** report line 3790: "**The reference seeds are favourable.** `tr_A_v42` averages 150.7 on these 6 seeds, `+v42A` 144.6 on
  12." The table T6.15 (lines 3757 to 3770) has the columns "95 % interval" and "p / Holm".
- **Why it matters:** The reader can see what 6 seeds can show and what they cannot show.

### S4. The result about visible targets is useful
If v4's plan does not reach the action network, the reward falls to 114.7. An extra critic that reads the plan does not repair this
(117.4). The report concludes that the agents must see the job and the target while they learn. The two arms support this, but they also
change other things, for example the encoder input. The report itself calls its explanation "an interpretation; no arm tests it
directly".
- **Proof:** report lines 467 and 468: `tr_A_v4_auxQ` "117.4 ± 3.7 | −16.6 (0.003)" and `tr_A_v4_noplanQ` "114.7 ± 21.4 | −19.4
  (0.083)". On the same 6 seeds the second loss is "−28.6 on the same 6 seeds (p = 0.021)" (line 537). Line 3238 lists what `noplanQ`
  changes: the Q-head input, the GRU input, the map as encoder tokens, the skills in the encoder, and `L_job` off. The quoted
  interpretation is at line 3282.
- **Why it matters:** This is a positive message that other people can use, and it is not about the agreement: "noplanQ and auxQ still
  run the consensus" (line 545).

### S5. The main numbers can be recomputed from the stored episodes
I recomputed the 12-seed means of six runs from the stored episodes, and all of them agree with the report.
- **Proof:** **[script]** gives v4 134.1, v4.2 144.6, v4 noCons 130.0, A-QMIX 113.0, memComm 125.3, COPA 164.9. The table in Part 5.2
  (report line 2489 and following) has the same six values.
- **Why it matters:** A reader can check the main table without a new training.

---

## 3. Major concerns

### M1. The method is named and motivated as a consensus method, but the evidence supports another message
The report admits that training with the agreement adds no measurable reward, and that switching it off in a trained v4 costs only 2.5
points. What remains is the framing. The name ("decentralised consensus", line 101), Part 1.3 and the v4.2 README still present the
agreement as the central idea. The stored data make the case stronger than the report says. In episodes without message delay, v4.3
(fixed consensus rule) reaches almost perfect agreement and shows no gain, while v4.2 noCons has by far the highest conflict rate of
these runs and a reward that is not measurably different from v4.2.
- **Proof:**
  - Framing: report line 342: "DyCon replaces the coach with an agreement among the robots."; `dycon42/README.md:15`: "the aim is
    complementary jobs and more reward".
  - **[script]**, columns "delay 0: reward conflict": `noCons 151.3 0.476`, `v4.3 136.8 0.006`. Over all delays the conflict rate is
    0.478 for noCons **[script]** and 0.262 for v4.2 on the same 6 seeds (T6.15, reference row). The report measures the agreement of
    v4.3 by delay (lines 4278 to 4282: 9.1 % of the steps differ without delay), but it does not give the reward by delay.
  - **[script]** `conflict: v4.2 - noCons = -0.215 [-0.249, -0.181] p = 0.0000`: the claim exchange does create agreement. Its reward
    effect is "paired difference +1.9 (sd 11.3, t = 0.41, p = 0.698, n = 6)" in favour of noCons
    (`ablations/v4.2/noCons/data/v42_noCons_paired.txt`).
- **Limits of this proof:** 6 seeds, and v4.3 differs from noCons in more than the agreement. The reward difference between them without
  delay is not significant (−14.5, p = 0.080).
- **Why it matters:** A workshop reader will remember "consensus helps", which the evidence does not support.
- **What would resolve it:** Give the paper a title and an abstract with the supported message, for example "Named jobs with decoded
  targets help a decentralised team; agreeing on them does not measurably help". Show conflict rate and reward side by side for v4, v4
  noCons, v4.2, v4.2 noCons and v4.3. The data exist.

### M2. v4 and v4.2 do not choose colours by skill, and this is where most of the gap to COPA lies
The report's first example of the allocation problem is that a robot should pick the colour of its best skill. Both methods pick colours
almost as if at random. The baselines, also A-QMIX without any radio, do better. The report admits the fact for v4 and v4.2 (line 1200:
"**Colour choice is where COPA wins.**"; line 1201: "v4 and v4.2 pick at exactly that level") and gives a cause for v4.2 to v4.4 (Part
7.3.8). Two points remain.
(a) The cause that Part 7.3.8 gives, "The skills were lost in that step" (from v4 to v4.2), is not sufficient, because v4's plan scorer
reads the skills and v4 has the same problem.
(b) Parts 5.2 and 7.3.5 still explain the gap to COPA as missing information about the world. They do not mention the missing input, and
they quote a skill value of an older DyCon version.
- **Proof:**
  - Motivation: report line 260: "**Colour.** Picking the colour of one's best skill instead of a random one is worth up to ...".
  - Report, Part 7.3.8: "A random colour choice gives 0.497"; line 4221: "The skills were lost in that step."; line 4232 lists v4 with
    0.503. v4's scorer does read the skill (`dycon4/tasks.py:235`, `proposal_features`: "j's matching characteristic (colour skill;
    ...").
  - **[script]**, 12 seeds, column "skill": v4 0.504, v4.2 0.497, A-QMIX 0.563, memComm 0.590, COPA 0.645. `skill: A-QMIX - v4 = +0.059
    [0.041, 0.077] p = 0.0000, higher on 12 of 12`.
  - **[script]**, reward parts of COPA minus v4.2: pick-ups 128.5 − 109.8 = +18.7, deliveries 17.9 − 20.1 = −2.2, defence 18.5 − 14.7 =
    +3.8. The total is 20.3. COPA earns more from pick-ups although it makes fewer of them (19.9 against 22.1).
  - Report line 4162: "the gap is an information gap, not a learning gap"; line 2583: "0.651 against 0.554 for DyCon" (3-seed runs from
    before v4). But a robot's own skills are local information, and A-QMIX uses them without a radio (`copa/modules/agent.py:188`:
    `torch.cat([o, c, prev_a], -1)`).
- **Limits of this proof:** The points show where the gap is, not what a fix would give. The report says that better colours go together
  with fewer pick-ups and that "The gain from a fix may therefore be small" (line 4241). memComm shows this: skill 0.590, but 17.0
  pick-ups.
- **Why it matters:** At least a part of this weakness comes from a design choice (`dycon4/config/defaults.yaml:5`, `c_in_encoder:
  false`), because agents without a coach can choose colours better. Parts 5.2 and 7.3.5 tell the reader only about the missing global
  view.
- **What would resolve it:** Move the finding from Part 7.3.8 to Parts 1, 4.5 and 5.2. Replace 0.554 by the v4 and v4.2 values. Say that
  v4 picks at the random level although its plan scorer reads the skills. The proposed run with `c_in_encoder: true` would be very
  valuable, for v4.2 and if possible for v4, but an honest statement is enough for a workshop.

### M3. The stated reason for v4.2's fusion rule is "exact agreement", but v4.2's agents disagree twice as often as v4's
Part 4.5 says that keeping the strongest claim gives exact agreement, where averaging gives only approximate agreement. The report
already limits this in other places: "nothing guarantees that two neighbours end a step with the same table" (lines 1935 and 1936), "not
guaranteed" (line 2286), and "The first is now in doubt" (line 2644, because `noCons` loses nothing). What remains is that the measured
conflict rate is not used, although it is the direct evidence. It is higher in v4.2 than in v4 on every seed, also without message
delay. Table T6.15 shows both numbers, but no sentence compares them.
- **Proof:**
  - Report lines 1852 and 1853: "max fusion gives exact agreement per agent within the hops covered, where averaging gives only
    approximate agreement".
  - **[script]** `conflict: v4.2 - v4 = +0.139 [0.131, 0.147] p = 0.0000, higher on 12 of 12` (0.258 against 0.119) and `conflict, delay
    0: v4.2 - v4 = +0.049 [0.042, 0.056] p = 0.0000, higher on 12 of 12`.
  - Report line 3765 gives v4 a conflict rate of 0.127 on the 6 seeds; the v4.2 row of the same table gives 0.262.
- **Why it matters:** The project's own measure does not show the better agreement that was the design reason. A reader who sees the
  higher reward of v4.2 will think that better agreement caused it.
- **What would resolve it:** Add two sentences to Part 4.5: the design reason was a hypothesis, and the measured conflict rate went up.
  Name the likely causes that can be checked (message delay, the response in round 2) and check that the measure treats v4's averaged
  rows and v4.2's claims in a comparable way.

### M4. The intent loss is described as working, but its labels are known to be almost always missing for pick-ups
The intent loss `L_int` should teach an agent to claim what it will really do. The report admits in two places that its labels miss
almost all pick-ups: the register of open problems (Part 7.2) and the limits of Part 6.15 (lines 3794 and 3795). The part that describes
the loss (4.5) and the part that tests its weight (6.13) do not say so.
- **Proof:**
  - Report line 4006: "**The labels of the intent loss `L_int` miss 98 to 99 % of the pick-ups** ... the λ_int arms (Part 6.13) do not
    test what they were meant to test".
  - Report line 1923 (Part 4.5): "It grounds the claim in what the agent then does."; line 3714 (Part 6.13): "**The intent loss is the
    lead to follow.**" Neither part mentions the defect, although the register points the reader to Part 6.13.
  - The code agrees with the register: `dycon42/install.py:69-71` compares the agent's position with the resource positions of the same
    step, and `copa/environment/mpe84.py:11` says "Picked-up resources respawn immediately elsewhere". I did not measure the 98 to 99 %
    myself.
- **Why it matters:** A reader of Part 4.5 believes that claims are honest by training. A reader of Part 6.13 plans new runs on a loss
  that does not do what its description says for pick-ups.
- **What would resolve it:** Put the warning in Parts 4.5 and 6.13, and write there what the loss still teaches (home, the invader, and
  resources that are near but not taken). Withdraw "the lead to follow" until the labels are repaired.

### M5. The current parts of the report contradict themselves
The report says that Parts 1 to 7 describe the current state (line 158). Many old sentences remain in the present tense next to later
updates, and some statements are wrong. The report warns about a part of this. Line 3 says that the chain is finished and that v4.3 is
trained, line 2388 repeats it for v4.3 at the start of Part 5, and the paragraph "Status date" sends the reader to the final results of
campaign 2026-12-17. The old sentences themselves were not corrected, and no warning covers the team size, the generalisation sets or
the agreement measures.
- **Proof:**

| Statement in the report | What contradicts it |
|---|---|
| Line 2755: "The models are always **trained with 5-agent teams**"; line 2790: "none was trained with 3 or 4 agents" | Lines 280 and 281: "Training sees team sizes 3 to 5"; `dycon/config/dycon.yaml:33`: `n_t_train: [3, 5]`; the v4 run's own `effective_config.yaml` has 3 and 5 too |
| Line 608: `noPred` "is configured but has no result file" | T6.15: `tr_A_v42_noPred` 147.7 ± 10.7 |
| Lines 1970 to 1972: the arms `noGRU`, `noMem`, `noPred`, `flatCert`, `noCtxQ`, `vdn` are "not started" | Part 6.15: all are finished |
| Line 2993: "**no results at all for v4.3**" | Part 6.15: 139.6 ± 12.6 |
| Line 3741: the generalisation sets for v4.2 are "not started" | Part 5.6 has v4.2 results on S3, S4, S5_inv2 and S5_inv3 |
| Lines 4091 and 4092: "fewer job switches ... No arm has recorded these"; lines 3910 and 3911: no agreement ablation "has been measured for agreement-specific benefits" | Line 4004: "the job-conflict rate is in every `episodes.csv`"; the same files have the column `M4_switch_rate`. (Conflicts between *targets* are really not recorded.) |

- **Why it matters:** The first row changes a conclusion: S3 and S4 do not test new team sizes, only new robots. The other rows make the
  reader doubt which number is valid.
- **What would resolve it:** Rewrite Parts 1 to 7 once, with final results only. Move all dated updates ("20:12 JST", "training now") to
  the research log in Appendix A. The rule "no sentence is deleted" (line 4505) protects the old text in Appendix A, not Parts 1 to 7.

---

## 4. Minor concerns

### m1. "v4.2 removes v4's bad runs" is not shown by the seed-by-seed table
The report says that the gain is largest where v4 trained badly, and calls this the main effect of v4.2. The same pattern can come from
chance alone: a run that was unlucky once is usually better the next time.
- **Proof:** report line 2635: "**The gain is concentrated where v4 trained badly.**"; line 2637: "v4.2's main effect is to **remove
  v4's bad runs**". **[script]** The correlation between the difference and v4's score is −0.75 for v4.2. It is −0.76 for v4 noCons,
  which is not better than v4 at all (−4.1).
- **Why it matters:** The sentence gives a mechanism that this table cannot separate from chance.
- **What would resolve it:** Say only that v4.2's mean is higher (+10.6, p = 0.023) and that its spread over seeds is smaller in this
  sample (10.2 against 14.7).

### m2. "Prediction substitutes for agreement" is stated too strongly
The report concludes that agents can predict their teammates, so they need no exchange. But the arm without predictions also loses
nothing measurable. The arm that removes both has not been trained, so the data also fit "teammates' intentions are not needed". The
report admits the gap in Part 6.15 (both together are not tested), and in Part 7.3.1, which calls the sentence only "the likely reading"
(line 4040). Part 1.6 does not.
- **Proof:** report line 673: "**Prediction substitutes for agreement when the observations are shared.**"; T6.15: `noPred` −3.1,
  interval [−17.2, 11.1]; line 3781: "both together are not tested".
- **Why it matters:** Part 1 is what most readers will read, and it gives one of two possible explanations as the result.
- **What would resolve it:** Write it as a hypothesis in Part 1.6 and name the missing arm `noCons_noPred` there.

### m3. The need for learned job scores is argued, not tested
The map, the jobs, their availability and the target rule are written by hand. Inside the plan, the part that is learned is who takes
which job. A simple hand-written job choice with the same map and the same target rule is missing as a baseline. The report knows this
arm: it is on the list of further arms and not scheduled.
- **Proof:** report line 380: "**Why not hand-code the scores.**" gives reasons but no result; line 1827: "The complementarity of v4's
  targets comes from the decoding's greedy matching, not from the consensus"; lines 3871 and 3872: "`piSelfRule` (a hand-written
  proposal rule)", under "Further arms, not in the chain"; also line 4479.
- **Why it matters:** Both methods choose colours like a random choice (M2), so a reader will ask what the learned job choice adds.
- **What would resolve it:** One evaluation without training: take a trained v4.2 and replace its job choice by a rule, such as "nearest
  known resource, weighted by skill; the nearest agent intercepts". If this is not possible, state it as a limit.

### m4. The report is too long for a new reader, and it has no related work
Parts 1 to 7 have about 63 000 words (tables included). They have one flow diagram of an environment step (line 1209) and no picture of
the method or of a result. Each run has several names. The report does offer reading paths and a list of names ("How to read this
report"), so what remains is the length, the missing pictures and the missing related work.
- **Proof:** `sed -n 225,4534p docs/TECHNICAL_REPORT.md | wc -lw` gives `4310 62953`; `grep -c '!\[' docs/TECHNICAL_REPORT.md` gives
  `0`. v4.2 is called "DyCon v4.2", `tr_A_v42` and `+v42A` (line 2462), and its stored episodes say `tr_A_v6xK3` (first column of
  `ablations/v4.2/_reference/data/tr_A_v42/dycon/seed1001/evals/S5_best_20261215-095514/episodes.csv`). A search of Parts 1 to 7 for "et
  al", "arXiv", "CBBA" and "related work" finds no citation (the only hit is "target all" at line 2168).
- **Why it matters:** v4.2's rule (keep the strongest claim) is close to known work on auctions with consensus, for example Choi, Brunet
  and How, "Consensus-Based Decentralized Auctions for Robust Task Allocation" (2009). A workshop audience will ask about it.
- **What would resolve it:** A paper of 4 to 8 pages with one figure of the method, one figure of an episode, one main table, one
  ablation table, one name per method, and a short related-work section.

### m5. The READMEs are more positive than the report
The v4 README shows the table with outliers removed first. The report calls the table with all seeds the main result. The v4 README does
say below its table that the lead over noCons "is significant only with outliers removed" (line 50), so only the order remains a
problem. The v4.2 README gives both p-values in its table (line 56), but its sentence states the gain over v4 as a fact, while the
report calls it suggestive.
- **Proof:** `dycon4/README.md:49`: "Outliers removed (2 of 12 seeds per `+` run ...)" describes the main table, where v4 noCons is
  −12.1 (0.017); with all seeds it is −4.1 (p = 0.453) (`dycon4/README.md:50`). `dycon42/README.md:62`: "v4.2 beats v4 on the same
  seeds"; report line 2945 (Part 5.10, row 6): "**suggestive**: consistent in sign, never p < 0.01".
- **Why it matters:** Many people read only the README. In the first table of the v4 README the consensus looks significant.
- **What would resolve it:** Put the all-seeds table first in `dycon4/README.md`, and use the word "suggestive" in `dycon42/README.md`.

---

## 5. Missing evidence

1. **Conflict rate next to reward for the consensus arms.** T6.15 has no row for `noCons`. Its conflict rate is 0.478 **[script]**,
   against 0.262 for v4.2 (T6.15). It shows that the arm really lowers the agreement, so the null result is not about a switch without
   effect.
2. **v4.2 against memComm** as a stated result with its test (S2).
3. **A run with the agents' own skills as an input** (M2). It is proposed in Part 7.3.8 and not scheduled.
4. **An arm without claims and without predictions** (m2), and more seeds for `noMap` (−12.6, p = 0.077), because the shared map is the
   report's leading explanation for the gain (line 4029: "**Probably from the shared map**").
5. **v4.2 under radio loss.** The report calls robustness "the clearest advantage of the plan layer" (line 646, with two caveats), but
   v4.2 was not tested ("No robustness tests exist yet for v4.2", line 2861). This needs only evaluation.
6. **Teams that change during an episode.** This is the situation for which agreement was built, and no current model was evaluated on
   it. The report admits this (Part 5.6, last point). For M5: only these dynamic sets are really missing for v4.2.

## 6. Questions to the authors

1. If you had to give the method a name without the word "consensus", what would it be? Which part would you keep if you could keep only
   one: the map, the named jobs, or the claim exchange?
2. v4's scorer receives the skill for each harvest job. Why does its plan still choose colours like a random choice?
3. Why is the conflict rate of v4.2 twice that of v4? Is it the delay, the response in round 2, or the measure itself?
4. v4.3 agrees almost perfectly when there is no delay, but its reward is not higher in those episodes. What do you conclude from this?
5. What does the intent loss teach now, if most pick-ups have no correct label?
6. v4.2 without claims keeps its reward. Would you still send the claims on a real robot, where the radio costs energy and time?

---

## Appendix: script and output for the proofs marked [script]

It reads only the stored `episodes.csv` files, uses the CPU, and runs in a few seconds. Save it on the host as `/tmp/ws2.py` and run:

```bash
docker exec -i copa_lab_rtx50 bash -c 'cd /root/marl-copa && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 nice -n 10 python3 -B -' < /tmp/ws2.py
```

```python
import csv,glob,numpy as np
from scipy import stats
R={'v4':'results/2026-12-04_seeds12/data/+v4A_std','v4.2':'results/2026-12-16_v42-seeds12/data/+v42A','v4 noCons':'ablations/v4/noCons_12seeds/data/+v4A_noCons','A-QMIX':'results/2026-12-06_seeds12/data/+AQMIX_std','memComm':'results/2026-12-06_seeds12/data/+AQMIX_memComm','COPA':'results/2026-12-06_seeds12/data/+COPA_std','noCons':'ablations/v4.2/noCons/data/tr_A_v42_noCons','v4.3':'ablations/v4.3/_reference/data/tr_A_v43'}
D={}
for n,p in R.items():
  for f in sorted(glob.glob(p+'/**/seed*/evals/S5_best_*/episodes.csv',recursive=True)):
    rows=list(csv.DictReader(open(f))); g=lambda k:np.array([float(r[k] or 'nan') for r in rows])
    r,c,dl,df,d,m=g('M1_reward'),g('M2_collected'),g('M2_delivered'),4*(g('M2_caught')-g('M2_breaches')),g('delay'),g('M3_conflict_rate')
    pk=r-dl-df; z=d==0
    D.setdefault(n,{})[int(f.split('/seed')[-1].split('/')[0])]=[r.mean(),c.mean(),pk.mean(),dl.mean(),df.mean(),pk.sum()/10/c.sum(),m.mean(),r[z].mean(),m[z].mean()]
print('run        n reward pick-ups pick-pts deliver defence skill conflict | delay 0: reward conflict')
for n,o in D.items():
  a=np.array(list(o.values())).mean(0); print(f'{n:10s}{len(o):2d} {a[0]:6.1f} {a[1]:8.1f} {a[2]:8.1f} {a[3]:7.1f} {a[4]:7.1f} {a[5]:.3f} {a[6]:8.3f} |          {a[7]:6.1f} {a[8]:8.3f}')
def T(a,b,k,l):
  s=sorted(set(D[a])&set(D[b])); x=np.array([D[a][i][k] for i in s]); y=np.array([D[b][i][k] for i in s]); d=x-y; h=stats.t.ppf(.975,len(s)-1)*d.std(ddof=1)/len(s)**.5
  print(f'{l}: {a} - {b} = {d.mean():+.3f} [{d.mean()-h:.3f}, {d.mean()+h:.3f}] p = {stats.ttest_rel(x,y).pvalue:.4f}, higher on {(d>0).sum()} of {len(s)}, corr(diff, {b}) = {np.corrcoef(d,y)[0,1]:+.2f}')
T('v4.2','v4',0,'reward'); T('v4 noCons','v4',0,'reward'); T('v4.2','memComm',0,'reward'); T('v4','memComm',0,'reward'); T('v4 noCons','memComm',0,'reward')
T('v4.2','v4',6,'conflict'); T('v4.2','v4',8,'conflict, delay 0'); T('v4','v4.2',5,'skill'); T('memComm','v4',5,'skill'); T('A-QMIX','v4',5,'skill')
T('v4.3','noCons',7,'reward, delay 0'); T('v4.2','noCons',7,'reward, delay 0'); T('v4.2','noCons',6,'conflict')
```

Output (tests are paired t-tests over the shared seeds, with 95 % intervals; "pick-pts" = reward from pick-ups):

```
run        n reward pick-ups pick-pts deliver defence skill conflict | delay 0: reward conflict
v4        12  134.1     20.5    103.2    18.6    12.3 0.504    0.119 |           133.1    0.074
v4.2      12  144.6     22.1    109.8    20.1    14.7 0.497    0.258 |           142.8    0.122
v4 noCons 12  130.0     19.6    102.7    17.8     9.6 0.525    0.425 |           128.9    0.408
A-QMIX    12  113.0     16.0     90.5    14.5     8.0 0.563      nan |           112.0      nan
memComm   12  125.3     17.0    100.1    15.4     9.9 0.590      nan |           125.3      nan
COPA      12  164.9     19.9    128.5    17.9    18.5 0.645      nan |           163.6      nan
noCons     6  152.6     23.0    114.4    20.8    17.4 0.498    0.478 |           151.3    0.476
v4.3       6  139.6     21.1    104.9    19.2    15.5 0.498    0.263 |           136.8    0.006
reward: v4.2 - v4 = +10.573 [1.722, 19.425] p = 0.0234, higher on 8 of 12, corr(diff, v4) = -0.75
reward: v4 noCons - v4 = -4.079 [-14.897, 6.739] p = 0.4243, higher on 5 of 12, corr(diff, v4) = -0.76
reward: v4.2 - memComm = +19.332 [12.361, 26.303] p = 0.0001, higher on 11 of 12, corr(diff, memComm) = -0.42
reward: v4 - memComm = +8.759 [-1.113, 18.630] p = 0.0767, higher on 8 of 12, corr(diff, memComm) = -0.34
reward: v4 noCons - memComm = +4.680 [-4.800, 14.160] p = 0.3005, higher on 6 of 12, corr(diff, memComm) = -0.71
conflict: v4.2 - v4 = +0.139 [0.131, 0.147] p = 0.0000, higher on 12 of 12, corr(diff, v4) = -0.17
conflict, delay 0: v4.2 - v4 = +0.049 [0.042, 0.056] p = 0.0000, higher on 12 of 12, corr(diff, v4) = -0.02
skill: v4 - v4.2 = +0.008 [0.004, 0.011] p = 0.0003, higher on 11 of 12, corr(diff, v4.2) = -0.41
skill: memComm - v4 = +0.086 [0.074, 0.097] p = 0.0000, higher on 12 of 12, corr(diff, v4) = -0.49
skill: A-QMIX - v4 = +0.059 [0.041, 0.077] p = 0.0000, higher on 12 of 12, corr(diff, v4) = -0.09
reward, delay 0: v4.3 - noCons = -14.457 [-31.421, 2.507] p = 0.0800, higher on 1 of 6, corr(diff, noCons) = -0.66
reward, delay 0: v4.2 - noCons = -2.676 [-14.738, 9.386] p = 0.5931, higher on 3 of 6, corr(diff, noCons) = -0.85
conflict: v4.2 - noCons = -0.215 [-0.249, -0.181] p = 0.0000, higher on 0 of 6, corr(diff, noCons) = -0.99
```

---

## Compared with the review of 2026-12-23

This section was written by the checker. The old review is `_review/2026-12-23_strictness-1-workshop.md`; "old M1" is its concern M1.
Line numbers without a file name are lines of today's report.

**The recommendation did not change:** minor revision, then and now. The new experiments confirm the old picture. The main reasons are
the same: an honest report, a message that does not match the evidence, and colour skills that the agents do not use.

**Major concerns of 2026-12-23**

| Old concern | State now | Evidence |
|---|---|---|
| Old M1: a v4.2 robot does not use its own colour skills, and the text gives the opposite impression | **Mostly answered in the text, open in the method.** The report corrected its design table and added a section and an open problem. The new arm is not trained, and Parts 5.2 and 7.3.5 do not mention the cause. The rest is now M2 | Line 827: "**Correction (2026-12-23):** in v4.2, v4.3 and v4.4 nothing else gives an agent its own skills"; Part 7.3.8; line 4005: "**open**: cause known, a one-setting fix exists, not trained" |
| Old M2: the stored evaluations do not show the better agreement that is given as a reason for v4.2 | **Partly answered.** T6.15 now has a conflict column, and the agreement of v4.3 was measured by delay. The two criticised sentences are unchanged. The rest is now M3, and one row of M5 | Lines 3757 to 3770; lines 4278 to 4282; unchanged: lines 1852 and 1853, and line 4092: "No arm has recorded these" |
| Old M3: the main message is hard to find, and the text is hard to follow | **Remains.** It is now M1 (message) and M5 (contradictions). Most of the old examples are still there | Line 342 is unchanged; line 1958 still says "**training now**" (the same entry gives the result later); line 3741 still says "not started"; line 4171 still says that the skill decomposition "has not been redone for v4 or v4.2 on 12 seeds", although lines 1190 to 1195 contain it |

**Major concerns that are new at this level**

- **M4 (intent loss)** is new. The report took the finding from the strictest review of 2026-12-23 (line 3795 cites
  `2026-12-23_strictness-3-top-journal.md`, M4) and added open problem 31. Parts 4.5 and 6.13 were not corrected.
- **M5** is not new in kind. The wrong team size in training was old m1 and is still there (lines 2755 and 2790). The statements about
  the chain arms and v4.3 (lines 608, 1972, 2993) became wrong when the chain finished.

**Minor concerns and missing evidence of 2026-12-23**

- *Answered:* the arms that were missing are finished: `noGRU`, `noMapMem`, `noMem`, `noPred`, `flatCert`, `noCtxQ`, `vdn`, v4.3 and
  v4.4 (T6.15). The old review asked most for `noPred` and `noCtxQ`. Both are not significant (−3.1 and −8.2).
- *Remain and are in this review:* the order of the tables in the v4 README (old m3, now m5) and the missing related work (old m4, now
  m4).
- *Remain, but this review does not repeat them:* the direct test of `noMap` against `noCons` is not in the report (old m2; recomputed
  from the two `v42_*_paired.txt` files: −14.5, paired p = 0.016, 6 seeds). The report still says "no p-value has been computed" for the
  radio test (old m5; line 646). The plan input is still graded "supported" at line 663 and "strong" at line 3888 (old m6).
- *Still missing:* `noMap` on 12 seeds, v4.2 under radio loss, teams that change during an episode, and v4.2 with its own skills as
  input.

---

## Verification

This section was written by the checker, who did not write the review.

**Method.** Every quoted line was opened. The script in the appendix was run again in the container, and its output is identical to the
printed output. The conflict rates of the other v4.2 arms, the config files, the code lines and the two READMEs were checked too.

**Checked: 22 claims.** These are 5 strengths, 5 major concerns, 5 minor concerns, the summary with the recommendation (1), and 6 points
of missing evidence. **Unchanged: 4** (missing evidence 2, 3, 4 and 6; point 4 only got a line reference). **Corrected: 18. Dropped as a
whole: 0.** All numbers from the script were right. Most corrections concern wording that said more than the proof, or an admission of
the report that the review had missed.

**Corrected**

1. *Summary:* "no measurable effect" is now limited to training, because switching off the averaging in a trained v4 costs 2.5 points (p
   = 0.0026). "Probably the shared map" became "possibly" (p = 0.077).
2. *S1:* a proof line for the ablations was missing and was added.
3. *S2:* "strongest result for a decentralised method" is now limited to baselines with the same kind of information.
4. *S3:* "one named part" was wrong for `noMem`, which removes two memories.
5. *S4:* the two arms change several things at once, and the report calls its explanation an interpretation. Both are now said.
6. *S5:* the title now says what was done (recomputed from stored episodes), and an unproven sentence of praise was removed.
7. *M1:* the admitted test-time effect was added. "The opposite of the finding" became "not supported". The advice no longer speaks of
   an existing abstract, because the report has none.
8. *M2:* the title said that the colour choice "explains" the gap; the proof only shows where the points are. The admissions at lines
   1200, 1201 and 4241 were added.
9. *M3:* the admissions at lines 1935, 2286 and 2644 were added, and "contradicted" was weakened.
10. *M4:* the admission in Part 6.15 (lines 3794 and 3795) was added.
11. *M5:* one line number was completed, the warnings at lines 3 and 2388 and in "Status date" were added, and the last row was
    corrected: conflicts between targets are really not recorded, but job switches are.
12. *m1:* "almost any second set of runs" was more than one example can show.
13. *m2:* the admission in Part 7.3.1 was added.
14. *m3:* "Only the choice of the job is learned" was wrong as written (the encoder, the GRU and the Q-head are learned too). It is now
    limited to the plan. The review now says that the report already lists the arm.
15. *m4:* "no figure" was wrong: there is one flow diagram (line 1209). The reading guide of the report is now mentioned.
16. *m5:* the warnings that both READMEs already give were added.
17. *Missing evidence 1:* "proves that the arm removes the agreement" became "shows that it lowers the agreement".
18. *Missing evidence 5:* "only v4 was tested" was wrong, because A-QMIX with radio was tested too.

**Dropped statements inside claims that stay**

- M2: "the text below the table does not discuss v4". Part 3 of the report does discuss v4 (line 1201).
- M2: "not a limit of decentralised control". No trained arm shows this for DyCon.
- M3: "The design reason is contradicted". The sentence in Part 4.5 speaks only of agents "within the hops covered".

**Not checked by a new measurement:** the 98 to 99 % of missing pick-up labels in M4. The report gives the number, and the code supports
the reason.

**Effect on the recommendation:** none. All five major concerns stay, in a weaker wording, and each can be resolved with text changes.

