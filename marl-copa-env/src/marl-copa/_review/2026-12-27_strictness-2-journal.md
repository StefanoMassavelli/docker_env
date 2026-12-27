# Review of DyCon v4 and v4.2, strictness 2 of 3 (journal)

**Date:** 2026-12-27. **Git commit reviewed:** `0e9f661a` (branch `results-v4`).

**What was reviewed.** The methods DyCon v4 (`dycon4/`, Part 4.4) and DyCon v4.2 (`dycon42/`, Part 4.5) as presented in `docs/TECHNICAL_REPORT.md` (Parts 1-7), the ablation plan, the package READMEs, the code, and the per-seed and per-episode result files. The results of v4.3 and v4.4 (Parts 4.10 and 6.15) are used only as evidence about v4 and v4.2. Paths are relative to `src/marl-copa/`. "Report" means `docs/TECHNICAL_REPORT.md`; "Report:662" means its line 662.

**Standard applied.** I judged the work as a submission to a good specialised journal. I asked for correct statistics with enough training seeds, baselines that get the same information and the same training budget, ablations that change one cause at a time, definitions that match the code, a repeatable setup, and clear limits. I recomputed the main statistics from the per-seed files. The scripts are in the appendix, with their outputs. When the report already admits a weakness, I say so and judge only what remains.

**Terms.** *S5* is the main test set (1000 stored episodes, teams of 5). *Val* is the set `val35`, used to choose checkpoints. A *seed* is one full training. An *arm* is one trained variant. *memComm* is `+AQMIX_memComm`, A-QMIX with memory, map and radio. *Holm* is a correction of p-values for several tests.

---

## 1. Summary and recommendation

**Summary.** A team of robots collects coloured resources and stops an invader. Each robot sees only a small disc and talks over a radio with losses and delays. DyCon lets the robots agree on named jobs without a central coach. In v4 each robot averages copies of a team plan with its neighbours. In v4.2 each robot keeps a table of claims, and the most certain claim wins. A hand-written rule turns the job into a target, and a learned Q-network chooses the movement. On S5 with 12 seeds, v4.2 scores 144.6, v4 134.1, memComm 125.3, A-QMIX 113.0 and the centralised COPA 164.9. Removing the agreement step costs nothing measurable in v4 or v4.2. The authors conclude that shared information and the named jobs matter more than the agreement.

**Recommendation: major revision.** Three reasons decided it:
1. The title idea, a *consensus*, has no shown effect on reward. In the v4.2 family the conflict data in the files point the same way: less disagreement does not go with more reward (M1).
2. The 6-seed ablations of v4.2 cannot support a reading by part. The seed results are better described by two groups than by one normal distribution, and none of the six reference seeds is below 140 (M2). The paired test does not repair this (M3).
3. The comparisons that should isolate the "plan layer" change several things at once, and both methods make almost no use of the skills that the task is about (M5, M6).

The work is honest and careful in many places, so I believe these points can be repaired.

---

## 2. Strengths

**S1. The recomputed numbers agree with the report, and unfavourable results are kept.** I found no wrong headline number.
- Proof: appendix A1 gives v4.2 − v4 = +10.6, paired p 0.0234, Welch p 0.0536, as in Report:2945. The report itself writes that consensus in v4 is "**not established**" and that the need for the claim exchange is "**not supported**" (Report:2948-2949, claims 9 and 10).
- Why it matters: a reader can trust the tables, and can disagree with the interpretation using the authors' own data.

**S2. There is a serious communication baseline.** memComm gets a carried memory, the same map rule and the same radio, and it is trained in the same learner as DyCon.
- Proof: `dycon4/config/aq_comm.yaml:2-3`: "Same paradigm as A-QMIX: one Q-network per agent, COPA's A-QMIX mixer, TD only (no plan, no consensus, no jobs). Trained in the DyCon learner, which stores the carried state at the window start".
- Why it matters: many papers compare only with a baseline that has no memory and no radio.

**S3. v4.2 as a whole package is clearly better than memComm.** This is the strongest result for v4.2, stronger than the comparison with v4.
- Proof: A1: `+v42A - +AQMIX_memComm n 12 diff +19.3 [+12.4, +26.3] paired p 0.0001`, Wilcoxon p 0.001.
- Why it matters: this result survives a Bonferroni correction for the 41 comparisons that the report counts (41 × 0.000077 = 0.003). M5 explains what it does not isolate.

**S4. The final evaluation is well controlled.** Every method plays the same 1000 stored episodes, and the stored files are protected by a hash.
- Proof: `dycon/env/scenario.py:327`: "Read scenario set ``name`` and verify its SHA-256 against ``MANIFEST.json``". Report:1550-1551 says that the `best_val` checkpoint of every seed plays all 1000 episodes once.
- Why it matters: noise from the test episodes is small, so the number of seeds is the real limit, as the report says (Report:1564).

**S5. v4 is more robust than the communication baseline when the radio is cut.** The two groups of seeds do not overlap.
- Proof: `ablations/A-QMIX/_tables/data/fair_robustness_S5.txt`, column K0. `tr_A_v4`: −3.2, −8.8, −3.4, −7.2, −8.2. `tr_AQ_comm`: −10.5, −15.4, −21.6, −16.3, −31.0. With complete separation of 5 against 5 seeds, the exact two-sided permutation p is 2/252 = 0.008.
- Why it matters: this is a practical benefit, and the report has not yet tested it ("no p-value has been computed", Report:646). The report also gives a limit that I share: the held state that protects v4 includes the map, so this is not evidence for the *agreement* (Report:646-649). The test uses only the first five seeds.

---

## 3. Major concerns

**M1. The agreement step has no shown value for the reward, and the conflict data do not rescue it.** The report admits the missing reward effect (Report:2948-2949). It now also prints the conflict rates of the last ten arms (T6.15). What remains is that it does not print them for the two arms that cut the exchange (`noCons`, `noMap`), and that it never compares conflicts with reward.
- Proof (a), reward: A1: v4 − v4 without consensus = +4.1 [−6.7, +14.9], p 0.42, 12 seeds. v4.2 without claim exchange − v4.2 = +1.9 [−10.0, +13.8], p 0.70, 6 seeds.
- Proof (b), conflicts: Report:3910-3911 says "none of the agreement ablations has been measured for agreement-specific benefits such as fewer conflicting targets". Target conflicts are indeed not measured, but the conflict rate between *jobs*, `M3_conflict_rate`, is in every `episodes.csv` (the report says so itself in open problem 29, Report:4004). It is the share of comparisons in which two connected robots hold different jobs for the same robot. A2 gives (conflict rate / reward, seeds 1001-1011):

| Run | Delay 0 | Delay 1 | Delay 2 |
|---|---|---|---|
| `tr_A_v42_noCons` | 0.476 / 151.3 | 0.479 / 154.7 | 0.478 / 151.9 |
| `tr_A_v42` | 0.128 / 148.6 | 0.301 / 153.2 | 0.355 / 150.3 |
| `tr_A_v43` | 0.006 / 136.8 | 0.390 / 143.2 | 0.387 / 138.7 |

  The claim exchange lowers the conflict rate at every delay, but the arm without it does not score lower. v4.3 agrees almost perfectly without delay (0.006), but there it is still 11.8 points below v4.2. Its gap is similar with a delay of 1 or 2 (10.0 and 11.6), where the agreement often fails. Over v4.2, v4.3 and 19 v4.2 arms, a higher conflict rate goes with a *higher* mean reward, not a lower one (A6: r = +0.43 over 21 runs).
- Limits of this proof: (1) The runs differ in more than their agreement, so the correlation is a description, not a cause. (2) A low conflict rate is not always agreement: in `noMap`, `noMapMem` and `noMem` it is 0.04 to 0.05, but there the spread of jobs in the team is also about half (0.34 to 0.41 against 0.69, A6). Robots that nearly all hold the same job cannot disagree. (3) In v4 the direction is the opposite: with consensus the conflict rate is 0.119 and the reward 134.1, without it 0.425 and 130.0 (12 seeds, A6). That reward difference is the +4.1 of proof (a), so it is not established.
- Why it matters: the paper presents a consensus method. The present evidence says that the exchange does create agreement, and that no reward gain from this agreement is shown in this task.
- What would resolve it: report the conflict rate, the spread of jobs and the reward together, per delay, for all arms. Then either present the paper as a study of structured jobs and shared maps with a negative result on consensus, or show a setting where agreement pays (joins and leaves, several invaders, or poor predictions of teammates) with a consensus ablation in that setting.

**M2. The seed results look like two groups, and no reference seed is in the low range. The result of a 6-seed ablation depends mostly on how many of its seeds are low.** The report admits that "The reference seeds are favourable" (Report:3790), and it speaks of "v4's bad runs" (Report:2637). It does not describe the two groups, which matter because the t-test at n = 6 assumes normal data.
- Proof: A1 pools `+v42A` and its 19 arms other than `vdn` (126 trainings). Two normal distributions fit much better than one: `BIC 944.2` against `983.1` (lower is better), with means 131.2 and 152.4 and weights 0.36 and 0.64. One skewed normal distribution lies between the two (BIC 957.1, A6), so two groups are the best of these three descriptions. The histogram from 115 in steps of 5 is `[2 6 12 12 10 7 20 33 21 3]`. Seeds below 140: reference `tr_A_v42` 0 of 6; `+v42A` 3 of 12, all three among the later six seeds; `noMap`, `int0` and `int3` 4 of 6. In the 19 arms the number of seeds below 140 (1 to 4 of 6) explains most of the arm mean (r = −0.85, A6). Their share is 0.34, so six seeds above 140 in a row have a chance of about 0.08. One reference seed (1001, 141.9) lies between the two groups. The pool mixes different arms, so this is a description and not a formal test of one method.
- Why it matters: the reference mean of 150.7 is about 6 points above the 12-seed mean of 144.6. The report's own check shows that, against the 12-seed mean, the first seven arms lie between −5.0 and +3.5 (Report:3790-3792). Therefore the ranking inside T6.13 and T6.15, and the idea that the shared map "looks like what carries" the information of v4.2 (Report:242), rest on one to four low seeds per arm. Only `vdn` and v4.4, with 6 of 6 seeds in the lower group, are clear.
- What would resolve it: 12 seeds for the reference and for the arms that support a statement in the text (`noCons`, `noMap`, `noCtxQ`, v4.3, `int0`). Show every seed as a point. Report the share of failed trainings with an interval next to the mean, and study what happens in training when a seed ends in the lower group.

**M3. The paired test is called the main test because it "removes the seed effect", but the data show no shared seed effect between v4.2 and its arms.** The report says that this assumption "is not checked" (Report:2423) and "not verified" (Part 5.11, point 6). I checked it, and the 6-seed arms give no support for it.
- Proof: Report:1572 "It removes the seed effect shared by two runs (same seed, same episodes) and is the main test for the v4.2 and v4.3 arms". A1: over the 23 arms, the correlation of the seed rewards with `tr_A_v42` has median +0.02 and is negative in 11 of 23. For `noMap` it is −0.41, for `flatCert` −0.55, and for v4 on these six seeds −0.31. One correlation from six seeds is noisy, so the median over the arms is the relevant number. In fairness, some arms do correlate (`vdn` +0.80, `v44_learned` +0.69, `int0` +0.63), and over 12 seeds v4 and v4.2 do correlate (+0.42), so for that one pair the pairing helps.
- Why it matters: without a positive correlation, pairing removes no noise and only loses degrees of freedom. This explains cases such as `noMap` (paired p 0.077, Welch p 0.033). The decision rule "WORSE only if p < 0.05 in the paired test" then depends on an arbitrary matching of seed numbers. One possible reason is that GPU training is not repeatable bit by bit (Report:1565-1566). The paired test stays valid; it is only not the more sensitive one here.
- What would resolve it: choose one main test in advance. I suggest Welch or a permutation test on unpaired seeds, with an interval of the difference. Keep pairing only where the same checkpoint is evaluated twice, where it is correct.

**M4. The claim "v4.2 beats v4" was obtained on the test set that also guided the development, after several other candidates.** The report calls the result "suggestive" in Part 5.10, which is fair, and it warns that about 41 comparisons have no correction (Part 5.11, point 5). But Part 1.5.6 answers "yes at 0.1 L, from fewer bad seeds" (Report:662), and the report does not list as a limit that S5 also chose the methods.
- Proof (a), S5 was used for decisions: `scripts/chain_20261217.sh:5`: "field corr >= 0.8 AND S5 >= 134.1 -> "MAG3 PASS"". `docs/DYCON44_PLAN.md`, D19: "12 seeds (like `+v42A`) only if not significantly worse than v4.2 paired on S5 (the v6 -> v4.2 rule)". The report's statement "Test sets never choose a checkpoint" (Report:1546) is true, but the test set did choose methods and seed numbers.
- Proof (b), several candidates: Report Part 5.9 lists seven other successors compared with v4 on S5 (Mag1, v5 FL, v5 EB, v4.2 latent, Mag3, Umbra1, Mag2). With v4.2 this makes eight. A simple Bonferroni correction gives 0.0234 × 8 = 0.19.
- Proof (c), the seeds came in two steps: the first six seeds gave +7.5, p 0.23 (Report:2945). The last of them (1011) was evaluated on S5 on 2026-12-15 at 10:18 (`eval.json`), and seed 1013 started on 2026-12-16 at 00:30 (`run_meta.json` of `+v42A`). The report says only that the later seeds "were trained later" (Report:2615).
- Why it matters: the p-value of 0.023 is valid for one planned comparison, not for the best of several candidates on a set that was looked at many times. S3, S4, `S5_inv2` and `S5_inv3` use the same checkpoints, so they do not repeat the experiment, as the report says (Report:2787-2788).
- What would resolve it: freeze both methods, generate a new test set, train new seeds for both (for example 12 seeds after 1023), and make this one comparison with a rule fixed before the training.

**M5. The comparison of v4 with memComm does not isolate the "plan layer".** The report says that memComm has "the same information as DyCon v4" and that the difference "measures what the plan layer adds beyond the information" (Report:317-319). In the same lines it admits that memComm also lacks the target decoding. What remains is that this decoding is counted as part of the plan layer without a separate test, and that two further differences are not mentioned there.
- Proof: (1) memComm gives the robot's own skills to its action network (`dycon4/aqmix_comm.py:139`: `ha = self.agent_encode(torch.cat([obs['o'] * a1, c, a_oh], -1))`), while DyCon gives zeros (`dycon4/config/defaults.yaml:5`: "characteristics c enter the PLAN only; the encoder gets zeros as c"). The table in Part 7.3.8 shows this difference, but the comparison does not use it. (2) DyCon receives hand-written task knowledge that memComm does not: named jobs, greedy matching of robots to resources, a ring of guards and an interception point (`dycon4/tasks.py`, `decode_targets`). (3) DyCon has an additional loss that trains the job choice with the critic; memComm uses "TD only" (`dycon4/config/aq_comm.yaml:2`). The effect itself is uncertain on 12 seeds: +8.8 [−1.1, +18.6], p 0.077 (A1).
- An indication about hand-written knowledge: the project has no scripted policy as a reference; a fixed proposal rule, `piSelfRule`, is only a later option (`docs/ABLATION_PLAN_LEARNING_LAYERS.md:594`). I wrote a simple policy with the same map, radio and decoding (appendix A5). It scores 102.6 on the first 400 S5 episodes, where A-QMIX scores 112.5, memComm 125.2, v4 134.2 and v4.2 144.4. So the rules alone do not explain DyCon's result, which speaks for the authors. But they already reach 76 % of the reward of v4 on these episodes (102.6 of 134.2), and this script is not tuned.
- Why it matters: the reader cannot know whether the gain comes from planning, from hand-written targets, from the additional loss or from hiding the skills.
- What would resolve it: add memComm with the decoded target of a fixed rule as an input; add v4 with `c_in_encoder: true`; and add a properly tuned scripted policy as a lower reference.

**M6. v4.2 chooses colours at chance level and v4 almost at chance level, although matching robots to colours by skill is a main reason given for the plan.** The report admits this for v4.2 (Part 7.3.8, open problem 30) and gives the numbers for v4 (Report:1200-1202 and 4232). It also says that every v4.2 arm was trained with this defect (Report:3794-3795). What remains is that v4's plan does receive the skills and hardly uses them, without an explanation, and that Part 1.4 presents the skill as a reason for learned scores without this result.
- Proof: A2: the mean skill in S5 is 0.497 and the mean best skill is 0.698. Skill per pick-up, 12 seeds: COPA 0.645, memComm 0.590, A-QMIX 0.563, v4 without consensus 0.525, v4 0.504, v4.2 0.497. v4 is above chance on all 12 seeds (p 0.0003), but only by 0.007; v4.2 is not above chance (p 0.29, A6). In v4.2 the own proposal reads only `[e, h_prev, z_prev]` (`dycon42/agent.py:217`), and `e` is computed with zeros for the skills (`:191`). Report:374-375 says "The right score depends on $j$'s skill for the colour".
- Why it matters: a pick-up pays 10 × skill and pick-ups give about three quarters of the reward (Report:1198). The allocation problem of Part 1.1 is therefore only half solved: DyCon collects more, but it does not decide who should collect what. Every ablation of v4.2 is also conditional on this missing input. The report rightly warns that better colours go together with fewer pick-ups, so the gain from a repair may be small (Part 7.3.8).
- What would resolve it: train v4.2 with `v4.c_in_encoder: true`, as Part 7.3.8 proposes, but on 12 seeds and not on 6. If it helps, repeat the main ablations. Explain why v4's trained scorer makes so little use of the skill feature. State the result in Part 1.4.

**M7. For pick-ups, the intent loss of v4.2 does not do what the method section says.** The report now admits this in open problem 31 ("miss 98 to 99 % of the pick-ups", Report:4006) and in the limits of Part 6.15. What remains is that Part 4.5 and Part 6.13 still describe and interpret the loss as if the labels were correct, and that no repair is trained.
- Proof: Report:1862 defines the label as "the map entry the agent reaches 12 steps later". The label function looks for a landmark within 0.1 of the robot (`dycon42/install.py:67-74`). A resource that is picked up is moved in the same step, before the next observation (`copa/environment/mpe84.py:270`, called at `copa/multiagent-particle-envs/multiagent/environment.py:136`, after the rewards). My independent count (A4) with robots that walk to the nearest resource: `pick-ups 1471 label names any resource in that step 13`, that is 0.9 %.
- Why it matters: for harvest jobs the label almost never contains the event it should describe. A robot has radius 0.04, a resource 0.05, and contact starts at 0.10 (`copa/environment/mpe84.py:59,83,313-315`), so a free robot within 0.1 of a resource has already taken it. A resource can be a label mainly when the robot is already carrying something and only passes by. Part 6.13 calls this loss "the lead to follow" and sees "the shape of an optimum near 0.1 to 0.2" (Report:3714-3716). Open problem 31 itself says that these arms "do not test what they were meant to test", so the two statements should not stand in Part 6.13; both p-values also disappear after correction (the report: 0.31 and 0.38 over nine arms; A1: 0.69 and 0.91 over 23 arms).
- What would resolve it: make the label from the event log (which robot picked up which landmark), retrain v4.2 and the `int0` arm, and until then remove the interpretation of the λ_int arms.

---

## 4. Minor concerns

**m1. v4.3 is still called "the clean test" of learned against fixed consensus, although it changes three things.** The report admits the three changes in open problem 23 and in Part 6.15, but the heading of Part 1.7 and Report:247 keep the word "clean".
- Proof: Report:692 "Why v4.3 is the clean test of "is learning the consensus itself necessary""; Report Part 6.15: "**v4.3 changes three things at once**".
- Why it matters: the result (−11.1 [−24.5, +2.3], p 0.086) can be read neither for nor against the learned response of v4.2.
- What would resolve it: rename the section and run the planned `noDelta` arm if the question stays in the paper.

**m2. The report says that the models were trained only with teams of 5. The configuration says 3 to 5.** The generalisation claim built on this is wrong.
- Proof: Report:2755 "The models are always **trained with 5-agent teams**" and Report:2790 "No method collapses although none was trained with 3 or 4 agents". But `dycon/config/dycon.yaml:240`: `train_scenarios: {start_n: [3, 4, 5], n_range: [3, 5], ...}`, and Report:1265 "5 agents is the largest training team".
- Why it matters: S3 and S4 test new robot skills and speeds, not new team sizes. No team size outside the training range has been evaluated.
- What would resolve it: correct Part 5.6, and evaluate a team size outside 3 to 5 if the claim is wanted.

**m3. A result cannot be traced to a code version.** No run stores a commit or a code hash, and the reference runs are older than the first commit that contains their code.
- Proof: `grep -rlniE '(git_|commit|code_hash|sha256)'` on `run_meta.json`, `effective_config.yaml`, `completed.json` and `assumptions.txt` of `tr_A_v42` seed 1001 and `+v4A_std` seed 1001 finds nothing. The same search finds nothing in all 458 `run_meta.json` and 66 `launch.json` files under `results/` and `ablations/`. v4 seed 1001 started on 2026-11-26, but the first commit is `473293dc` of 2026-11-29. v4.2 seed 1001 started on 2026-12-14, but the first commit with `dycon42/` is `f40521ec` of 2026-12-15 15:42. The arms of T6.15 ran from 2026-12-23, after a reorganisation of the code (`99308b5b`).
- Why it matters: every arm is compared with a reference trained by an earlier code state. There is a test that the arms start from the same seeded weights as v4.2 (`dycon42/tests/test_v42_ablations.py:49-55`), but no retrained reference.
- What would resolve it: store the commit and a "modified files" flag in `run_meta.json`, and retrain two or three reference seeds with the present code.

**m4. Training stops while the methods still improve.** In Parts 1-7 the report mentions this only for v4.2 (open problem 14 and Report:950).
- Proof: A3, mean Val reward from 6.0-6.5 M to 7.0-7.5 M steps: v4 +6.3 (11 of 12 seeds rise), v4.2 +5.5 (10 of 12), memComm +4.7 (11 of 12), COPA +4.6 (11 of 12).
- Why it matters: the differences are differences at 7.5 M steps. A rise of about 6 points in the last million steps is not small next to the 10.6 points between v4.2 and v4. A longer training could also reduce the group of failed seeds (M2).
- What would resolve it: train v4, v4.2 and memComm longer (for example 15 M steps) on a few seeds, or state the limit next to the main table.

**m5. Some main tables show only results after outlier removal, although the report says that the all-seeds table is the main result.** The rule removes the seeds farthest from the median, separately for each run. This makes the spread of each run smaller, and it can move a verdict.
- Proof: Part 5.6 uses 10 of 12 seeds for all five test sets and says so (Report:2756-2757), while Report:2433 says "The all-seeds table is the main result" and Report:1580-1581 says "Every main table is given twice, with and without removal". Part 5.6 has no all-seeds table. A1 gives the missing numbers with all 12 seeds, v4.2 − v4: S4 +9.6 (Welch p 0.044), S3 +7.6 (0.056), `S5_inv2` +12.0 (0.042), `S5_inv3` +12.4 (0.038). The conclusion does not change here. The Welch p-values also change little after removal; only S5 crosses 0.05 (0.054 becomes 0.049). For consensus in v4 the verdict does change: −4.1 (p 0.45) becomes −12.1 (p 0.017), as the report itself explains (Report:2594-2598).
- Why it matters: with two groups of seeds (M2), the low "outliers" are the failed trainings, which are part of the method's behaviour.
- What would resolve it: use all seeds in every main table, and move the tables after removal to an appendix.

**m6. The text on the `vdn` arm goes further than the test.** The result is strong, but the comparison with memComm uses different seeds, and the arm removes more than one property of the mixer.
- Proof: Report:3777-3778 says that v4.2 "falls below A-QMIX with memory and radio (125.3 on 12 seeds)". On the same six seeds memComm has 124.0 (Report Part 6.4, T6.4a) against 121.8, a gap of only 2.2 points. The report's own rule is to compare "never a 6-seed mean against a 12-seed mean" (Part 5.2, reading 8). The A-QMIX mixer has state-dependent weights and also a state-dependent offset `mb2` (`copa/modules/mixer.py:129-131`); the plain sum has neither (`dycon/learner.py:70-73`).
- Why it matters: Report:4052 reads the arm as "state-conditioned credit assignment", "essential, but shared with v4". This is one possible explanation; the missing offset is another one.
- What would resolve it: correct the comparison, and add an arm with a plain sum plus a learned state value.

**m7. The report contradicts itself, because old status texts stay next to new results.**
- Proof: Report:2993 "**no results at all for v4.3**" and Report:989 "v4.3 has not been trained" stand without an update, although Part 6.15 has the finished result. The status note at the start (Report:211-214) covers only the arms of campaign 2026-12-17, not v4.3. Report:4171 says that the skill per pick-up "has not been redone for v4 or v4.2 on 12 seeds", but Report:1190-1202 derives it from those runs (10 of the 12 seeds), and Part 7.3.8 gives it on six seeds.
- Why it matters: a reader who opens one part gets a wrong picture. For a journal, the text must describe one state of the work.
- What would resolve it: a short paper version with one status date. Keep the history in the change log.

---

## 5. Missing evidence

1. A setting in which agreement should matter, with a consensus ablation in that setting. The sets with joins and leaves (D3to5, D5to3, Dvar) have not been evaluated on any current model (Report Part 5.6, last point).
2. 12 seeds for the v4.2 ablations that carry an argument (M2), and an arm that removes the claim exchange and the predictions together. The report says that this pair is "not tested" (Part 6.15, point 2).
3. Robustness tests and test-time knockouts for v4.2. Report Part 5.7: "No robustness tests exist yet for v4.2".
4. memComm on S3, S4, `S5_inv2` and `S5_inv3`. I found evaluations of memComm only on S5 (`find . -path "*AQMIX_memComm*" -name eval.json` lists 12 files, all in `S5_best_*`), so the strongest fair baseline is missing from the generalisation table of Part 5.6.
5. v4.2 with the own skills as an input (M6) and with correct intent labels (M7).
6. A test on data that never guided a decision (M4).

## 6. Questions to the authors

1. What differs in training between a seed that ends near 131 and one that ends near 152? Is it visible early, for example in the job distribution or in the first interceptions?
2. v4.3 agrees almost perfectly without delay, but is still about 12 points below v4.2 there. Do you have an explanation other than the six reference seeds?
3. The scorer of v4 reads the skill for each colour. Why does the trained plan make so little use of it? Is the loss that trains the job choice blind to skills, because the critic that gives its target does not see them?
4. v4 without consensus reaches a higher skill per pick-up than v4 (0.525 against 0.504). Does averaging the plans remove individual preferences?
5. Was the extension of v4.2 from 6 to 12 seeds planned before you saw the first six results?
6. If agreement has no measurable value in this task, what is the main claim of the paper?

---

## Appendix: scripts and outputs

Save a script as a file and run it from the host (CPU only, nothing is written to the project):

```
docker exec -i copa_lab_rtx50 bash -c 'cd /root/marl-copa && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python3 -B -' < SCRIPT.py
```

### A1. Seed statistics (S1, S3, M1 to M5, m5)

```python
import numpy as np
from scipy import stats
from dycon4.compare import seed_means
def R(t,s='S5'):
    return {k:v['reward'] for k,v in sorted(list(seed_means(t,s,include_excluded=True).values())[0].items())}
def cmp(a,b,s='S5'):
    A,B=R(a,s),R(b,s); k=[i for i in A if i in B]; x=np.array([A[i] for i in k]); y=np.array([B[i] for i in k]); d=x-y
    lo,hi=stats.t.interval(.95,len(d)-1,d.mean(),stats.sem(d))
    p=stats.ttest_rel(x,y).pvalue; r=np.corrcoef(x,y)[0,1]
    print('%-8s %-17s - %-14s n %2d diff %+6.1f [%+.1f, %+.1f] paired p %.4f Welch p %.4f Wilcoxon p %.3f r %+.2f'%(s,a,b,len(k),d.mean(),lo,hi,p,stats.ttest_ind(x,y,equal_var=False).pvalue,stats.wilcoxon(d).pvalue,r))
    return p,r
for s in ('S5','S4','S3','S5_inv2','S5_inv3'): cmp('+v42A','+v4A_std',s)
for a,b in (('+v4A_std','+AQMIX_memComm'),('+v42A','+AQMIX_memComm'),('+v4A_std','+AQMIX_std'),('+v4A_std','+v4A_noCons'),('+v42A','+COPA_std')): cmp(a,b)
arms=['noCons','noMap','lmerge','K5','noGRU','noMapMem','noMem','noPred','flatCert','noCtxQ','vdn']+[a+b for a in('job','pred','int') for b in '023']
print('--- 23 arms against tr_A_v42')
res={t:cmp(t,'tr_A_v42') for t in ['tr_A_v42_'+a for a in arms]+['tr_A_v43','tr_A_v44_rule','tr_A_v44_learned','+v4A_std']}
r=[v[1] for t,v in res.items() if t!='+v4A_std']; print('seed correlation r with tr_A_v42 over the %d arms: median %+.2f, negative in %d'%(len(r),np.median(r),sum(x<0 for x in r)))
o=sorted((v[0],t) for t,v in res.items() if t!='+v4A_std'); m=0
for i,(p,t) in enumerate(o[:7]): m=max(m,min(1,(len(o)-i)*p)); print('Holm over %d: %-18s p %.4f -> %.3f'%(len(o),t,p,m))
print('--- distribution of the seed rewards of +v42A and its 19 non-vdn arms')
nov=[a for a in arms if a!='vdn']; pool=np.concatenate([list(R('+v42A').values())]+[list(R('tr_A_v42_'+a).values()) for a in nov]); n=len(pool)
for k in (1,2):
    mu=np.quantile(pool,np.linspace(.2,.8,k)); sd=np.full(k,pool.std()); w=np.full(k,1/k)
    for _ in range(3000):
        d=w*stats.norm.pdf(pool[:,None],mu,sd); q=d/d.sum(1,keepdims=True); w=q.mean(0); mu=(q*pool[:,None]).sum(0)/q.sum(0); sd=np.sqrt((q*(pool[:,None]-mu)**2).sum(0)/q.sum(0))
    ll=np.log((w*stats.norm.pdf(pool[:,None],mu,sd)).sum(1)).sum(); print('n',n,'normals',k,'BIC %.1f'%(-2*ll+(3*k-1)*np.log(n)),'weights',w.round(2),'means',mu.round(1),'sds',sd.round(1))
print('histogram, 5-point bins from 115:',np.histogram(pool,bins=np.arange(115,170,5))[0])
low=lambda t:(sum(v<140 for v in R(t).values()),len(R(t)))
print('seeds below 140:',{t:low(t) for t in ('+v4A_std','+v42A','tr_A_v42','tr_A_v42_noCons','tr_A_v42_noMap','tr_A_v42_int0','tr_A_v42_int3','tr_A_v43','tr_A_v44_rule','tr_A_v44_learned','tr_A_v42_vdn')})
q=np.mean([v<140 for a in nov for v in R('tr_A_v42_'+a).values()]); print('share below 140 in the 19 arms %.2f; chance of 6 good seeds in a row %.3f'%(q,(1-q)**6))
print('Fisher v4 6/12 low vs v4.2 3/12 low: p %.2f'%stats.fisher_exact([[6,6],[3,9]])[1])
```

Output:

```
S5       +v42A             - +v4A_std       n 12 diff  +10.6 [+1.7, +19.4] paired p 0.0234 Welch p 0.0536 Wilcoxon p 0.034 r +0.42
S4       +v42A             - +v4A_std       n 12 diff   +9.6 [+1.6, +17.6] paired p 0.0226 Welch p 0.0440 Wilcoxon p 0.027 r +0.36
S3       +v42A             - +v4A_std       n 12 diff   +7.6 [+1.0, +14.2] paired p 0.0286 Welch p 0.0559 Wilcoxon p 0.034 r +0.37
S5_inv2  +v42A             - +v4A_std       n 12 diff  +12.0 [+2.2, +21.9] paired p 0.0211 Welch p 0.0419 Wilcoxon p 0.021 r +0.37
S5_inv3  +v42A             - +v4A_std       n 12 diff  +12.4 [+2.4, +22.5] paired p 0.0195 Welch p 0.0378 Wilcoxon p 0.012 r +0.36
S5       +v4A_std          - +AQMIX_memComm n 12 diff   +8.8 [-1.1, +18.6] paired p 0.0767 Welch p 0.0785 Wilcoxon p 0.110 r +0.09
S5       +v42A             - +AQMIX_memComm n 12 diff  +19.3 [+12.4, +26.3] paired p 0.0001 Welch p 0.0000 Wilcoxon p 0.001 r +0.20
S5       +v4A_std          - +AQMIX_std     n 12 diff  +21.1 [+7.1, +35.1] paired p 0.0069 Welch p 0.0012 Wilcoxon p 0.007 r -0.27
S5       +v4A_std          - +v4A_noCons    n 12 diff   +4.1 [-6.7, +14.9] paired p 0.4243 Welch p 0.4531 Wilcoxon p 0.424 r +0.16
S5       +v42A             - +COPA_std      n 12 diff  -20.3 [-33.9, -6.6] paired p 0.0074 Welch p 0.0008 Wilcoxon p 0.012 r -0.48
--- 23 arms against tr_A_v42
S5       tr_A_v42_noCons   - tr_A_v42       n  6 diff   +1.9 [-10.0, +13.8] paired p 0.6980 Welch p 0.6940 Wilcoxon p 0.688 r +0.02
S5       tr_A_v42_noMap    - tr_A_v42       n  6 diff  -12.6 [-27.3, +2.0] paired p 0.0773 Welch p 0.0329 Wilcoxon p 0.094 r -0.41
S5       tr_A_v42_lmerge   - tr_A_v42       n  6 diff   -6.2 [-15.3, +2.9] paired p 0.1390 Welch p 0.0720 Wilcoxon p 0.156 r -0.34
S5       tr_A_v42_K5       - tr_A_v42       n  6 diff   -0.3 [-11.5, +10.9] paired p 0.9492 Welch p 0.9443 Wilcoxon p 0.844 r -0.16
S5       tr_A_v42_noGRU    - tr_A_v42       n  6 diff   -4.7 [-16.5, +7.2] paired p 0.3604 Welch p 0.3647 Wilcoxon p 0.688 r +0.10
S5       tr_A_v42_noMapMem - tr_A_v42       n  6 diff   -6.2 [-20.8, +8.4] paired p 0.3221 Welch p 0.3540 Wilcoxon p 0.438 r +0.25
S5       tr_A_v42_noMem    - tr_A_v42       n  6 diff   -4.6 [-18.5, +9.4] paired p 0.4390 Welch p 0.4960 Wilcoxon p 0.688 r +0.38
S5       tr_A_v42_noPred   - tr_A_v42       n  6 diff   -3.1 [-17.2, +11.1] paired p 0.5996 Welch p 0.5561 Wilcoxon p 1.000 r -0.24
S5       tr_A_v42_flatCert - tr_A_v42       n  6 diff   -2.6 [-18.6, +13.4] paired p 0.6955 Welch p 0.6311 Wilcoxon p 1.000 r -0.55
S5       tr_A_v42_noCtxQ   - tr_A_v42       n  6 diff   -8.2 [-25.4, +8.9] paired p 0.2723 Welch p 0.2435 Wilcoxon p 0.312 r -0.11
S5       tr_A_v42_vdn      - tr_A_v42       n  6 diff  -29.0 [-37.0, -20.9] paired p 0.0003 Welch p 0.0008 Wilcoxon p 0.031 r +0.80
S5       tr_A_v42_job0     - tr_A_v42       n  6 diff   -9.7 [-24.0, +4.7] paired p 0.1442 Welch p 0.1748 Wilcoxon p 0.156 r +0.32
S5       tr_A_v42_job2     - tr_A_v42       n  6 diff   -1.4 [-11.9, +9.1] paired p 0.7472 Welch p 0.7709 Wilcoxon p 1.000 r +0.25
S5       tr_A_v42_job3     - tr_A_v42       n  6 diff   -2.4 [-19.2, +14.3] paired p 0.7230 Welch p 0.6750 Wilcoxon p 1.000 r -0.45
S5       tr_A_v42_pred0    - tr_A_v42       n  6 diff   -5.2 [-16.0, +5.5] paired p 0.2673 Welch p 0.2345 Wilcoxon p 0.312 r -0.04
S5       tr_A_v42_pred2    - tr_A_v42       n  6 diff   -5.1 [-21.8, +11.6] paired p 0.4667 Welch p 0.4270 Wilcoxon p 1.000 r -0.20
S5       tr_A_v42_pred3    - tr_A_v42       n  6 diff   -9.9 [-24.8, +5.1] paired p 0.1515 Welch p 0.0870 Wilcoxon p 0.219 r -0.40
S5       tr_A_v42_int0     - tr_A_v42       n  6 diff  -15.0 [-28.3, -1.7] paired p 0.0343 Welch p 0.0667 Wilcoxon p 0.062 r +0.63
S5       tr_A_v42_int2     - tr_A_v42       n  6 diff   -2.2 [-15.7, +11.3] paired p 0.6961 Welch p 0.6837 Wilcoxon p 1.000 r -0.06
S5       tr_A_v42_int3     - tr_A_v42       n  6 diff  -14.7 [-29.2, -0.2] paired p 0.0478 Welch p 0.0508 Wilcoxon p 0.062 r +0.24
S5       tr_A_v43          - tr_A_v42       n  6 diff  -11.1 [-24.5, +2.3] paired p 0.0858 Welch p 0.0910 Wilcoxon p 0.062 r +0.21
S5       tr_A_v44_rule     - tr_A_v42       n  6 diff  -22.3 [-27.5, -17.2] paired p 0.0001 Welch p 0.0001 Wilcoxon p 0.031 r +0.57
S5       tr_A_v44_learned  - tr_A_v42       n  6 diff  -23.0 [-27.6, -18.5] paired p 0.0000 Welch p 0.0000 Wilcoxon p 0.031 r +0.69
S5       +v4A_std          - tr_A_v42       n  6 diff   -7.5 [-21.6, +6.6] paired p 0.2296 Welch p 0.1619 Wilcoxon p 0.438 r -0.31
seed correlation r with tr_A_v42 over the 23 arms: median +0.02, negative in 11
Holm over 23: tr_A_v44_learned   p 0.0000 -> 0.001
Holm over 23: tr_A_v44_rule      p 0.0001 -> 0.002
Holm over 23: tr_A_v42_vdn       p 0.0003 -> 0.005
Holm over 23: tr_A_v42_int0      p 0.0343 -> 0.685
Holm over 23: tr_A_v42_int3      p 0.0478 -> 0.908
Holm over 23: tr_A_v42_noMap     p 0.0773 -> 1.000
Holm over 23: tr_A_v43           p 0.0858 -> 1.000
--- distribution of the seed rewards of +v42A and its 19 non-vdn arms
n 126 normals 1 BIC 983.1 weights [1.] means [144.8] sds [11.5]
n 126 normals 2 BIC 944.2 weights [0.36 0.64] means [131.2 152.4] sds [6.4 4.6]
histogram, 5-point bins from 115: [ 2  6 12 12 10  7 20 33 21  3]
seeds below 140: {'+v4A_std': (6, 12), '+v42A': (3, 12), 'tr_A_v42': (0, 6), 'tr_A_v42_noCons': (1, 6), 'tr_A_v42_noMap': (4, 6), 'tr_A_v42_int0': (4, 6), 'tr_A_v42_int3': (4, 6), 'tr_A_v43': (3, 6), 'tr_A_v44_rule': (6, 6), 'tr_A_v44_learned': (6, 6), 'tr_A_v42_vdn': (6, 6)}
share below 140 in the 19 arms 0.34; chance of 6 good seeds in a row 0.081
Fisher v4 6/12 low vs v4.2 3/12 low: p 0.40
```

### A2. Skill per pick-up, conflicts and reward by delay (M1, M6)

```python
import csv, numpy as np
from dycon import paths
from dycon.env.scenario import load_set
c=np.array([[x[:3] for x in s['chars'][:5]] for s in load_set('S5')]); print('S5 mean skill %.3f, mean best skill %.3f'%(c.mean(),c.max(-1).mean()))
def ep(t):
    return {int(r.name[4:]):list(csv.DictReader(open(sorted(r.glob('evals/S5_best_*/episodes.csv'),key=lambda p:p.parent.name)[-1]))) for r in sorted(paths.find_run(t).glob('*/seed*'))}
for t in ['+COPA_std','+AQMIX_memComm','+AQMIX_std','+v4A_noCons','+v4A_std','+v42A']:
    v=[]
    for q in ep(t).values():
        g=lambda k:sum(float(x[k]) for x in q); v.append((g('M1_reward')-g('M2_delivered')-4*(g('M2_caught')-g('M2_breaches')))/(10*g('M2_collected')))
    print('%-15s n %d skill per pick-up %.3f (sd %.3f)'%(t,len(v),np.mean(v),np.std(v,ddof=1)))
print('--- seeds 1001-1011: conflict rate / reward by message delay')
for t in ['+v4A_std','+v4A_noCons','tr_A_v42','tr_A_v42_noCons','tr_A_v42_noMap','tr_A_v43']:
    E={s:q for s,q in ep(t).items() if s<=1011}; out=[]
    for d in '012':
        f=lambda k:np.mean([np.nanmean([float(x[k] or 'nan') for x in q if x['delay']==d]) for q in E.values()]); out.append('delay %s: %.3f / %.1f'%(d,f('M3_conflict_rate'),f('M1_reward')))
    print('%-16s'%t,'  '.join(out))
```

Output:

```
S5 mean skill 0.497, mean best skill 0.698
+COPA_std       n 12 skill per pick-up 0.645 (sd 0.023)
+AQMIX_memComm  n 12 skill per pick-up 0.590 (sd 0.017)
+AQMIX_std      n 12 skill per pick-up 0.563 (sd 0.028)
+v4A_noCons     n 12 skill per pick-up 0.525 (sd 0.020)
+v4A_std        n 12 skill per pick-up 0.504 (sd 0.005)
+v42A           n 12 skill per pick-up 0.497 (sd 0.001)
--- seeds 1001-1011: conflict rate / reward by message delay
+v4A_std         delay 0: 0.077 / 141.9  delay 1: 0.129 / 145.4  delay 2: 0.174 / 142.4
+v4A_noCons      delay 0: 0.415 / 129.5  delay 1: 0.433 / 131.7  delay 2: 0.453 / 129.2
tr_A_v42         delay 0: 0.128 / 148.6  delay 1: 0.301 / 153.2  delay 2: 0.355 / 150.3
tr_A_v42_noCons  delay 0: 0.476 / 151.3  delay 1: 0.479 / 154.7  delay 2: 0.478 / 151.9
tr_A_v42_noMap   delay 0: 0.009 / 137.7  delay 1: 0.038 / 140.1  delay 2: 0.069 / 136.5
tr_A_v43         delay 0: 0.006 / 136.8  delay 1: 0.390 / 143.2  delay 2: 0.387 / 138.7
```

### A3. Is the training finished? (m4)

```python
import csv, numpy as np
from dycon import paths
for t in ['+COPA_std','+AQMIX_memComm','+v4A_std','+v42A']:
    o=[]
    for r in sorted(paths.find_run(t).glob('*/seed*')):
        q=list(csv.DictReader(open(r/'val_history.csv'))); s=np.array([float(x['env_steps']) for x in q]); y=np.array([float(x['val_M1_mean']) for x in q])
        o.append([y[(s>=a)&(s<a+5e5)].mean() for a in (6e6,7.01e6)])
    d=np.diff(np.array(o))[:,0]; print('%-15s Val reward, 6.0-6.5 M: %.1f, 7.0-7.5 M: %.1f, rise %+.1f (se %.1f), rising in %d of %d seeds'%(t,*np.mean(o,0),d.mean(),d.std(ddof=1)/len(d)**.5,(d>0).sum(),len(d)))
```

Output:

```
+COPA_std       Val reward, 6.0-6.5 M: 146.2, 7.0-7.5 M: 150.8, rise +4.6 (se 1.4), rising in 11 of 12 seeds
+AQMIX_memComm  Val reward, 6.0-6.5 M: 106.0, 7.0-7.5 M: 110.7, rise +4.7 (se 0.9), rising in 11 of 12 seeds
+v4A_std        Val reward, 6.0-6.5 M: 101.7, 7.0-7.5 M: 108.0, rise +6.3 (se 1.5), rising in 11 of 12 seeds
+v42A           Val reward, 6.0-6.5 M: 110.8, 7.0-7.5 M: 116.4, rise +5.5 (se 1.4), rising in 10 of 12 seeds
```

### A4. Intent labels at pick-up (M7)

```python
# reproduce label check on random env w/out script: minimal
import numpy as np
from dycon42.install import install, intent_labels; install()
import dycon.config as C
from dycon import paths; paths.setup()
from dycon.env.dynamic_env import DynamicResourceEnv
from dycon.env.scenario import load_set
cfg=C.load('dycon42/config/v42.yaml',dict(device='cpu')); e=DynamicResourceEnv(cfg); ok=n=0; U=np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]])
for s in load_set('S5')[:60]:
    o=e.reset(s)
    for t in range(145):
        p=o['pos'][:,None]; T=np.where((o['hold']>0)[:,None],0,o['e'][1:7,:2][np.linalg.norm(p-o['e'][None,1:7,:2],axis=-1).argmin(-1)])
        a=(U[None]@np.eye(2)*1.0*(T-o['pos'])[:,None]).sum(-1).argmax(-1)
        o,_,_,i=e.step(a); L=intent_labels(o,.1)
        for q in i['events']:
            if q['event']=='collect': n+=1; ok+=L[q['agent_id']] in range(1,7)
print('pick-ups',n,'label names any resource in that step',int(ok))
```

Output:

```
pick-ups 1471 label names any resource in that step 13
```

### A5. A simple scripted policy (M5)

An indication only, not a tuned baseline. The first line holds the settings: number of episodes, weight of the skill, radio on, comparison on; then the set, the patrol period and the two patrol radii. On Val, `ARGS=[200,0.5,1];SET='val35'` gives 89.3 (se 2.3). The other settings that were tried on Val are not recorded here, so the choice cannot be checked. The run time at the end of the first line changes from run to run.

```python
ARGS=[400,0.5,1,1];SET='S5';PER=120;R1=.7;R2=.7
import sys, time, csv, numpy as np, torch
from dycon42.install import install; install()
import dycon.config as C
from dycon import paths; paths.setup()
from dycon.env.dynamic_env import DynamicResourceEnv
from dycon.env.scenario import load_set
from dycon4 import tasks
torch.set_num_threads(4)
NE,SKILL,RADIO=int(ARGS[0]),float(ARGS[1]),int(ARGS[2])
cfg=C.load('dycon42/config/v42.yaml',dict(device='cpu')); prm=tasks.MapParams.from_cfg(cfg); K=3
scs=load_set(SET)[:NE]; envs=[DynamicResourceEnv(cfg) for _ in scs]
obs=[e.reset(s) for e,s in zip(envs,scs)]
B,N=NE,cfg.env.n_slots; T=lambda k:torch.as_tensor(np.stack([np.asarray(o[k]) for o in obs])).float()
M=tasks.init_map(B,N,'cpu'); hist=[]; cp=torch.zeros(B,N,N,46); cc=torch.zeros(B,N,N,4); hage=torch.full((B,N,N),99.)
R=np.zeros(B); eye=torch.eye(N).unsqueeze(0); ev={}; idx=torch.arange(N)
lab_ok=lab_n=0
from dycon42.install import intent_labels
U=torch.tensor([[0,0],[-1.,0],[1,0],[0,-1],[0,1]])
t0=time.time()
for t in range(cfg.env.max_steps):
    al=T('alive'); c=T('c'); d=torch.as_tensor([int(o['delay']) for o in obs]); links=T('links')
    ob=dict(o=T('o')*al[...,None],e=T('e'),m=T('m'))
    inp=tasks.local_inputs(ob,'A',al); M=tasks.observe(M,inp,prm,al); hage=hage+1; psis=[]
    psi=tasks.psi_from_map(inp['own'],inp['hold'],M,prm)
    for k in range(K if RADIO else 0):
        psis.append(psi)
        p_in=psi.clone(); ok=torch.ones(B)
        for b in range(B):
            q=int(d[b])
            if q>0:
                if len(hist)>=q: p_in[b]=hist[-q][k][b]
                else: ok[b]=0
        direct=links[:,k]*al[:,None]*al[...,None]*ok.view(B,1,1)*(1-eye)
        w=direct[...,None]; cp=w*p_in[:,None]+(1-w)*cp; cc=w*c[:,None]+(1-w)*cc; hage=torch.where(direct>0,d.view(B,1,1).float(),hage)
        M=tasks.merge(M,p_in,direct,d,prm,al); psi=tasks.psi_from_map(inp['own'],inp['hold'],M,prm)
    hist.append(psis); hist=hist[-2:]
    cp=torch.where(eye[...,None]>0,psi[:,:,None],cp); cc=torch.where(eye[...,None]>0,c[:,:,None],cc); hage=torch.where(eye>0,torch.zeros(1),hage)
    kn=((hage<=3).float()*al[...,None])
    # --- hand rule: value rate of every harvest job, nearest known agent intercepts, else scout
    pj=cp[...,:2]; hj=cp[...,2:6]; v=(cc[...,3]*0.1).clamp_min(.01); x=M[...,2:4]; av=M[...,0]*M[...,1]
    dist=(x[:,:,None]-pj[:,:,:,None]).norm(dim=-1); home=x.norm(dim=-1)
    S=torch.full((B,N,N,5),-1e6); S[...,4]=0.
    for tt,(a1,a2) in enumerate(tasks.HARVEST_LM):
        for a in (a1,a2):
            s=(SKILL*(10*cc[...,tt]-5)+6)/((dist[...,a]+home[:,:,None,a])/v+3)
            S[...,tt]=torch.where(av[:,:,None,a]>0,torch.maximum(S[...,tt],s),S[...,tt])
    for tt in range(3): S[...,tt]=torch.where(hj[...,1+tt]>0,torch.tensor(1e3),torch.where(hj[...,0]>0,S[...,tt],torch.tensor(-1e6)))
    J=S.argmax(-1)
    # intercept: time to meet the predicted invader
    inv=x[:,:,7]; tm=torch.full((B,N,N),1e3)
    for s in range(30,0,-1):
        q=tasks.advance_invader(inv,torch.full((B,N),float(s)),prm.speed); hit=((q[:,:,None]-pj).norm(dim=-1)-0.07<=v*s)&(q.norm(dim=-1)>.1)[:,:,None]
        tm=torch.where(hit,torch.tensor(float(s)),tm)
    tm=torch.where(kn>0,tm,torch.tensor(1e3)); best=tm.argmin(-1); has=(av[...,7]>0)&(tm.min(-1)[0]<1e3)
    J=torch.where((idx.view(1,1,N)==best[...,None])&has[...,None],torch.tensor(3),J)
    P=torch.nn.functional.one_hot(J,5).float()
    tau,tg,own=tasks.decode_targets(P,kn,torch.ones_like(kn),cp,M,inp,prm)
    s=tm[:,idx,idx].clamp(max=30); meet=tasks.advance_invader(inv,s,prm.speed); tg=torch.where((own==3)[...,None],meet,tg)
    # scouts patrol: a point that moves round a ring, one phase per agent index (hand rule)
    ph=2*np.pi*(torch.arange(N).float()/5+t/PER); rr=torch.where(torch.arange(N)%2==0,torch.tensor(R1),torch.tensor(R2))
    pat=torch.stack([rr*torch.cos(ph),rr*torch.sin(ph)],-1).unsqueeze(0).expand(B,N,2)
    if PER>0: tg=torch.where((own==4)[...,None],pat,tg)
    vel=T('vel'); vm=c[...,3:4]; des=(tg-inp['own']); dn=des.norm(dim=-1,keepdim=True); des=des/dn.clamp_min(1e-6)*torch.minimum(vm,dn/0.1)
    nv=.75*vel[...,None,:]+U.view(1,1,5,2)*(vm*.5)[...,None,:]; sp=nv.norm(dim=-1,keepdim=True); nv=nv*torch.clamp(vm[...,None,:]/sp.clamp_min(1e-9),max=1)
    act=(nv-des[...,None,:]).norm(dim=-1).argmin(-1).numpy()
    new=[]
    for b,e in enumerate(envs):
        o,r,_,info=e.step(act[b]); R[b]+=r; new.append(o)
        for q in info['events']:
            ev[q['event']]=ev.get(q['event'],0)+1
            if q['event']=='collect':
                lab=intent_labels(dict(o=o['o'],e=o['e'],alive=o['alive']),0.1)[q['agent_id']]; lab_n+=1; lab_ok+=int(lab in range(1,7) and (lab-1)%3==('red','green','blue').index(q['color']) if q.get('color') in('red','green','blue') else lab in range(1,7))
    obs=new
print('ARGS',ARGS,'scripted',SET,'first',NE,'reward %.1f (se %.1f)'%(R.mean(),R.std(ddof=1)/NE**.5),{k:round(v/NE,2) for k,v in ev.items()},'pick-ups whose slot the L_int label rule finds in that step: %d/%d'%(lab_ok,lab_n),'%.0fs'%(time.time()-t0))
if ARGS[3:]:
    for tag in ['+COPA_std','+v42A','+v4A_std','+AQMIX_memComm','+AQMIX_std']:
        o=[]
        for r in sorted(paths.find_run(tag).glob('*/seed*')):
            f=sorted(r.glob('evals/S5_best_*/episodes.csv'),key=lambda p:p.parent.name)[-1]
            rows={x['scenario_id']:float(x['M1_reward']) for x in csv.DictReader(open(f))}
            o.append(np.mean([rows[str(s['id'])] for s in scs]))
        print(tag,'same',NE,'scenarios: %.1f, per seed min %.1f max %.1f, seeds below script %d/%d'%(np.mean(o),min(o),max(o),sum(x<R.mean() for x in o),len(o)))
```

Output:

```
ARGS [400, 0.5, 1, 1] scripted S5 first 400 reward 102.6 (se 1.2) {'collect': 15.43, 'catch': 4.2, 'deliver': 14.15, 'breach': 1.8} pick-ups whose slot the L_int label rule finds in that step: 32/6172 47s
+COPA_std same 400 scenarios: 165.0, per seed min 135.9 max 186.6, seeds below script 0/12
+v42A same 400 scenarios: 144.4, per seed min 126.7 max 157.8, seeds below script 0/12
+v4A_std same 400 scenarios: 134.2, per seed min 112.0 max 151.5, seeds below script 0/12
+AQMIX_memComm same 400 scenarios: 125.2, per seed min 114.0 max 133.3, seeds below script 0/12
+AQMIX_std same 400 scenarios: 112.5, per seed min 97.1 max 141.7, seeds below script 2/12
```

### A6. Extra numbers (added by the checker; M1, M2, M6)

```python
import csv, numpy as np
from scipy import stats
from dycon import paths
from dycon.env.scenario import load_set
from dycon4.compare import seed_means
R=lambda t:np.array([v['reward'] for k,v in sorted(list(seed_means(t,'S5',include_excluded=True).values())[0].items())])
def E(t): return [list(csv.DictReader(open(sorted(r.glob('evals/S5_best_*/episodes.csv'),key=lambda p:p.parent.name)[-1]))) for r in sorted(paths.find_run(t).glob('*/seed*'))]
col=lambda q,k:np.nanmean([float(x[k] or 'nan') for x in q])
arms=['noCons','noMap','lmerge','K5','noGRU','noMapMem','noMem','noPred','flatCert','noCtxQ']+[a+b for a in('job','pred','int') for b in '023']
print('--- conflict rate, spread of jobs in the team, reward')
S={}
for t in ['tr_A_v42']+['tr_A_v42_'+a for a in arms]+['tr_A_v43','+v4A_std','+v4A_noCons']:
    e=E(t); S[t]=[np.mean([col(q,k) for q in e]) for k in ('M3_conflict_rate','D_role_spread')]+[R(t).mean()]; print('%-18s n %2d conflict %.3f spread %.3f reward %.1f'%(t,len(e),*S[t]))
x=np.array([v for t,v in S.items() if 'v4A' not in t]); print('%d runs, conflict against reward: r %+.2f'%(len(x),np.corrcoef(x[:,0],x[:,2])[0,1])); y=x[x[:,1]>.5]; print('%d runs with spread above 0.5: r %+.2f'%(len(y),np.corrcoef(y[:,0],y[:,2])[0,1]))
print('--- groups of seeds'); pool=np.concatenate([R('+v42A')]+[R('tr_A_v42_'+a) for a in arms]); f=stats.skewnorm.fit(pool)
print('one skewed normal: BIC %.1f'%(-2*stats.skewnorm.logpdf(pool,*f).sum()+3*np.log(len(pool))))
low=[(R('tr_A_v42_'+a)<140).sum() for a in arms]; print('19 arms, number of seeds below 140:',min(low),'to',max(low),'; correlation with the arm mean %.2f'%np.corrcoef(low,[R('tr_A_v42_'+a).mean() for a in arms])[0,1])
print('reference seeds',R('tr_A_v42').round(1))
c=np.array([[z[:3] for z in s['chars'][:5]] for s in load_set('S5')]).mean(); print('--- skill per pick-up against chance %.3f'%c)
for t in ['+v4A_noCons','+v4A_std','+v42A']:
    v=[]
    for q in E(t):
        g=lambda k:sum(float(z[k]) for z in q); v.append((g('M1_reward')-g('M2_delivered')-4*(g('M2_caught')-g('M2_breaches')))/(10*g('M2_collected')))
    print('%-12s %.3f p %.4f above chance in %d of 12'%(t,np.mean(v),stats.ttest_1samp(v,c).pvalue,sum(z>c for z in v)))
```

Output:

```
--- conflict rate, spread of jobs in the team, reward
tr_A_v42           n  6 conflict 0.262 spread 0.689 reward 150.7
tr_A_v42_noCons    n  6 conflict 0.478 spread 0.670 reward 152.6
tr_A_v42_noMap     n  6 conflict 0.039 spread 0.343 reward 138.1
tr_A_v42_lmerge    n  6 conflict 0.320 spread 0.773 reward 144.5
tr_A_v42_K5        n  6 conflict 0.198 spread 0.676 reward 150.4
tr_A_v42_noGRU     n  6 conflict 0.244 spread 0.700 reward 146.1
tr_A_v42_noMapMem  n  6 conflict 0.043 spread 0.365 reward 144.5
tr_A_v42_noMem     n  6 conflict 0.047 spread 0.406 reward 146.2
tr_A_v42_noPred    n  6 conflict 0.220 spread 0.645 reward 147.7
tr_A_v42_flatCert  n  6 conflict 0.341 spread 0.690 reward 148.2
tr_A_v42_noCtxQ    n  6 conflict 0.227 spread 0.642 reward 142.5
tr_A_v42_job0      n  6 conflict 0.134 spread 0.617 reward 141.1
tr_A_v42_job2      n  6 conflict 0.249 spread 0.675 reward 149.3
tr_A_v42_job3      n  6 conflict 0.247 spread 0.672 reward 148.3
tr_A_v42_pred0     n  6 conflict 0.160 spread 0.482 reward 145.5
tr_A_v42_pred2     n  6 conflict 0.240 spread 0.665 reward 145.6
tr_A_v42_pred3     n  6 conflict 0.236 spread 0.656 reward 140.9
tr_A_v42_int0      n  6 conflict 0.175 spread 0.592 reward 135.7
tr_A_v42_int2      n  6 conflict 0.253 spread 0.673 reward 148.6
tr_A_v42_int3      n  6 conflict 0.236 spread 0.634 reward 136.0
tr_A_v43           n  6 conflict 0.263 spread 0.698 reward 139.6
+v4A_std           n 12 conflict 0.119 spread 0.671 reward 134.1
+v4A_noCons        n 12 conflict 0.425 spread 0.628 reward 130.0
21 runs, conflict against reward: r +0.43
17 runs with spread above 0.5: r +0.49
--- groups of seeds
one skewed normal: BIC 957.1
19 arms, number of seeds below 140: 1 to 4 ; correlation with the arm mean -0.85
reference seeds [141.9 154.5 149.8 146.6 158.6 153.1]
--- skill per pick-up against chance 0.497
+v4A_noCons  0.525 p 0.0006 above chance in 12 of 12
+v4A_std     0.504 p 0.0003 above chance in 12 of 12
+v42A        0.497 p 0.2894 above chance in 2 of 12
```

---

## Compared with the review of 2026-12-23

The first review is `_review/2026-12-23_strictness-2-journal.md` (commit `ebde3ad`, eight major concerns). "Old M1" is its concern M1. The line numbers below are of the present report.

**Answered: none completely.** Three concerns are partly answered:
- *Old M3 (v4.2 never reads its own skills).* The report now states the fact, the cause and a table (Part 7.3.8, Report:4211-4246; open problem 30), and warns that every v4.2 arm has this defect (Report:3794). The missing part is the training with the skills as an input ("not trained", Report:4005). Report:827 still says "$c$ enters the plan only (scorer, keys, messages)" for v4.2 too. This is now M6.
- *Old M1 (the six reference seeds are high).* Part 6.15 now says "The reference seeds are favourable" and compares the first seven arms with the 12-seed mean (Report:3790-3792). Part 6.13 still ranks the loss-weight arms against the six seeds only and calls the intent loss "the lead to follow" (Report:3714). No arm got more seeds. This is now M2, which adds the two groups of seeds.
- *Old M5 (exact agreement is a design reason, but v4.2 conflicts more than v4; logs not used).* T6.15 now prints the job-conflict rate for ten arms, and open problem 29 is "partly answered" (Report:4004). The arms `noPred`, `flatCert` and `noCtxQ` are finished: −3.1, −2.6 and −8.2, none significant. So no single part explains the gain of v4.2. The sentence "max fusion gives exact agreement per agent" is still there (Report:1852), and Report:4092 still says "No arm has recorded these". The conflict data are now part of M1.

**Remaining:**
- *Old M2 (reason for pairing).* Report:3077 still says "Pairing removes the seed effect, which dominates". With 23 arms the median correlation is +0.02 (A1). Now M3.
- *Old M4 (consensus not supported; `noCons` read too strongly).* Report:3571 still says that the gain "does **not** come from exchanging claims", with a 6-seed mean against a 12-seed mean. The interval of `noCons` is unchanged, [−10.0, +13.8] (A1). Now M1.
- *Old M7 (memComm does not isolate the plan layer; no simple rule).* Report:317-319 is unchanged, and `piSelfRule` is still only a later option. This review adds a first scripted policy: 102.6, below every learned DyCon and memComm seed (A5). Now M5.
- *Old M8 (S5 steers the design).* No new test set exists. The rule for v4.4 used S5 again (`docs/DYCON44_PLAN.md`, D19). Now M4.
- *Old M6 ("v4.2 removes v4's bad runs" is not shown).* The sentence is still in the report (Report:2637). This review does not repeat it as a concern of its own. Its A1 gives the related count: 6 of 12 low seeds for v4 against 3 of 12 for v4.2, Fisher p 0.40.

**New:**
- M7, the labels of the intent loss. The strictness-3 review of 2026-12-23 found it first, and the report lists it as open problem 31. A4 confirms it: 13 of 1471 pick-ups are labelled.
- In M2, the description of the seeds as two groups (BIC 944.2 against 983.1).
- Among the minor concerns: m1 (the word "clean" for v4.3), m4 (training stops while the reward still rises) and m6 (the reading of the `vdn` arm). The old m1 (team sizes), m4 (no code version) and m7 (Part 5.6 only after removal) are still valid; they are now m2, m3 and m5.

**Recommendation: unchanged, major revision.** The new ablation chain removes some unknowns, but it uses the same six reference seeds, and the two largest repairs (own skills, correct intent labels) are not trained.

---

## Verification

The checker, who did not write this review, did this on 2026-12-27 at commit `0e9f661a`. The scripts A1 to A5 were run again. All outputs are the same, except the run time printed by A5. The cited report and code lines were opened. Script A6 was added for the corrections.

**Checked: 29 claims.** They are S1-S5, M1-M7, m1-m7, the numbers of the summary, the three reasons of the recommendation, and the six points on missing evidence. **Kept: 12** (m4 and missing-evidence point 4 only got an extra reference). **Corrected: 17.** **Dropped as a whole: 0**, but six statements inside claims were deleted. The numbering did not change.

**Corrected:**
- Reason 1 and M1: the conflict argument holds only in the v4.2 family. In v4 the arm with fewer conflicts has the higher mean reward; the review had this in its own output (A2) but did not say it. The other limits are added too.
- Reason 2 and M2: "six good seeds" is now "none below 140", because seed 1001 (141.9) lies between the groups. A comparison with one skewed distribution and the link between low seeds and arm means are added. "Two to four seeds per arm" is now "one to four".
- Reason 3 and M6: "ignore the skills" and "no better than chance" are wrong for v4. It is above chance on 12 of 12 seeds, but only by 0.007. The admission at Report:3794 and the report's warning about a small gain are added.
- S3: "any reasonable correction" is replaced by a calculated one. S4: the line numbers were wrong. S5: the report's caveat about the held map is added.
- M3: arms with a positive correlation are named, and the effect of the GPU is now "one possible reason".
- M4: the full quote of Report:662 is given, two admissions are added, and the date of the S5 result before the second six seeds is now proven.
- M5: the report does admit that the target decoding is missing in memComm. The share of the scripted policy is now a number.
- M7: the claim is limited to pick-ups, and the two admissions and the report's own Holm values are added.
- m3: `launch.json` does not exist in the two named runs. The search now covers all runs.
- m5: the removal does not make the p-values clearly smaller in Part 5.6 (S3: 0.057 after removal, 0.056 with all seeds). The fitting quotes are now Report:2433 and Report:1580-1581.
- m6: the source of the "credit assignment" reading is added (Report:4052), and the gap is 2.2 points, not 2.3.
- m7: see the deleted statements; Report:989 is added.

**Deleted statements:**
- M1: `noMap` as an example that agreement does not pay. Its low conflict rate comes with half the spread of jobs, so it does not show agreement.
- M5: "12 settings compared on Val, the best one then run on S5" and the note on a draft run. Only one setting is in the appendix, so this cannot be repeated.
- M5: "a better script could give more". There was no proof.
- m5: "the p-values too small". See above.
- m7: "`noMap` ... training now" (Report:1958). The same entry gives the final result, and the status note at Report:211-214 warns about such passages.
- m7: "has not been trained" at Report:4252. Two lines above, the report says "v4.3 is trained ... The text below was written before the training".

**Effect on the recommendation.** It stays at major revision. The corrections make M1, M5, M6 and M7 narrower, but all seven major concerns stand with a proof that reproduces.
