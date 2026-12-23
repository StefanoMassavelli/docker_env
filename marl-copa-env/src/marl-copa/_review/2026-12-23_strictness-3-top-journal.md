# Review of DyCon v4 and v4.2, strictness 3 of 3 (top-journal)

**Date:** 2026-12-23. **Commit reviewed:** `7c5bc9e3` (`git rev-parse --short HEAD`).

**Reviewed:** `docs/TECHNICAL_REPORT.md` ("the report") Parts 1-7, `docs/ABLATION_PLAN_LEARNING_LAYERS.md`, the READMEs of `dycon4/`,
`dycon42/` and `ablations/`, the code of `dycon4/`, `dycon42/` and the parts of `dycon/` and `copa/` they use, and the per-seed files of
the 24 runs listed in Script A. v4.3 and v4.4 are context only. I read no other review.

**Standard applied.** I asked what a top journal asks. Is the contribution new against known work? Does the evidence support the claimed
cause, and not only a higher score? Does the implementation do what the text says? Does the result hold outside one task? I repeated the
main statistics from the per-seed files and tested trained policies on the CPU. A weakness that the report already admits is marked as
admitted, and I then judge only what remains. Arms still in training are listed as missing evidence, not as faults.

**Terms.** S5 is the main test set (5 robots, 1000 episodes per seed). "memComm" is `+AQMIX_memComm`: A-QMIX with v4's memory, map and radio
but no plan. "noCons" is the arm without plan averaging (v4) or without claim exchange (v4.2). "Skill per pick-up" is the mean skill of the
robot for the colour it picks up; a pick-up pays 10 times this number. Scripts A, B and C are in the appendix, with their full output.
Paths are relative to `src/marl-copa/`.

---

## 2. Summary and recommendation

**Summary.** The work studies five robots that collect coloured resources and stop an invader, with a small view and a poor radio. In
DyCon v4 each robot keeps a rule-based map, averages a plan over five named jobs with its neighbours, and turns its job into a target
with a fixed rule. v4.2 replaces the averaged plan by claims (job, certainty) and keeps the most certain claim. On 12 seeds v4.2 scores
144.6, v4 134.1, memComm 125.3 and COPA, which has an all-seeing coach, 164.9. The ablations find no measurable reward effect of the
agreement step in either version. The report says this openly and points to the shared map.

**Recommendation: reject.** Three reasons decided it.
1. **The title idea does not survive its own training ablations** (M1), and v4.2 agrees less often than v4 although it was built to agree exactly (M3).
2. **v4.2 decides without a key allocation variable.** A robot's own colour skills are not an input to its own decision, and its colour choice is
   at chance level (M2). Its intent loss also uses labels that miss about 98 to 99 % of the pick-ups (M4).
3. **The remaining positive claim, "v4.2 beats v4", is suggestive, has no established cause** (M5, M6), and is shown on one task without a
   comparison to a standard allocation method (M9, M10).

The project is honest and well recorded. A rebuilt paper about *why* agreement does not pay could be worth publishing.

---

## 3. Strengths

**S1. The results can be reproduced from the files, and the report argues against its own idea.**
Proof: script A1 gives 144.6 against 134.1, +10.6, paired p = 0.023, Welch p = 0.054, the same as report line 2474. Report line 668: "The
consensus is not where the reward is."
Why it matters: a reader can check and correct the claims. Most of this review was possible only because of this.

**S2. The direction "v4.2 above v4" is stable.**
Proof: script A1. With all 12 seeds the paired p is 0.023 (S5), 0.023 (S4), 0.029 (S3), 0.021 (S5_inv2) and 0.020 (S5_inv3). When one seed is
left out, p stays between 0.017 and 0.050. The validation score agrees: +8.7, paired p = 0.041 (A6).
Why it matters: the effect is not made by one seed, by trimming, or by the test set. The five sets reuse the same checkpoints, so they
are not independent.

**S3. v4.2 clearly beats the baseline with the same radio and map. The report never gives this difference or a test for it.**
Proof: script A1: v4.2 − memComm = +19.3, 95 % CI [12.4, 26.3], paired p = 0.0001, sign-flip permutation p = 0.001. The
report ranks both runs in the same tables (lines 2474 and 2478), but no line puts the two together
(`grep -n "v4.2.*memComm\|memComm.*v4.2" docs/TECHNICAL_REPORT.md` prints nothing).
Why it matters: this is the strongest positive result for the whole v4.2 package. It does not say which part is responsible.

**S4. There is a direct test in favour of "the map matters more than the claims", and the authors have not run it.**
Proof: script A1: v4.2 noCons − v4.2 noMap = +14.5, CI [4.1, 25.0], paired p = 0.016, permutation p = 0.031, 6 seeds.
Why it matters: it compares the two channels directly and does not depend on the reference run questioned in M6. The report compares the two arms
only in words (line 3574: "noMap loses, noCons lost nothing"). It is a comparison I chose
after seeing the data, on 6 seeds, so it is a lead and not a proof.

**S5. Inputs are controlled and test episodes are stored.**
Proof: `dycon42/agent.py:183-185` raises "Non-local inputs passed to the DyCon v4.2 agent" for any global key. Report lines 1241-1244
describe the stored scenarios with SHA-256 hashes that every method plays.
Why it matters: the decentralised methods are not helped by a leak of the global state, and all methods face the same episodes.

---

## 4. Major concerns

**M1. The consensus, which is the idea in the name of the method, has no measurable effect on reward when it is
removed from training. The data already show that the ablation did change the agreement, but the report says this was never measured.**
Proof:
- Reward (A1): v4 − noCons = +4.1, CI [−6.7, 14.9], paired p = 0.42, 12 seeds. For v4.2, noCons is 1.9 *higher* (p = 0.698, report line 591).
- Agreement (A5). Column `M3_conflict_rate` of `episodes.csv` is the share of comparisons in which two neighbours hold a different job for the
  same robot (`dycon/metrics.py:5-7`, computed at `:78-98`). It is 0.119 for v4 against 0.425 for noCons, and 0.262 for v4.2 against 0.478 for its noCons (both paired
  p < 0.0001). With 5 rounds (`K5`), conflicts in the episodes without message delay fall from 0.128 to 0.009, and the reward in
  the same episodes is 148.4 against 148.6 (p = 0.97, Script D).
- The report says that no arm recorded such measures: line 3843-3844 "none of the agreement ablations has been measured for agreement-specific
  benefits such as fewer conflicting targets", line 3934 "are not recorded for the ablation arms", lines 4018-4019 "fewer
  conflicting targets, fewer job switches, a lower `cons_disagree`. No arm has recorded these". The first and the third are indeed not in the files. But the
  job conflicts (M3), the job switches (M4) and the disagreement (M5) are there for v4, its noCons and every v4.2 arm.

Already admitted: the missing reward effect (lines 668, 2943). The report also gives a small effect at test time: switching the averaging off in a trained v4
costs 2.54 points (p = 0.0026, line 657). What remains: the files hold stronger evidence than the report uses. Agreement
was changed by a large amount and no change of reward could be detected.
Why it matters: a paper named after consensus needs one setting in which consensus pays.
What would resolve it: report M3, M4 and M5 for every arm that has them. Then show a setting, planned in advance, where agreement changes the reward
(joins and leaves, several invaders, robots with different roles), or change the subject and title of the paper.

**M2. In v4.2 a robot's own skills do not enter its own decision, and both DyCon versions choose colours at chance level or within 0.01 of it. The report
explains the gap to COPA as missing information, but this information is the robot's own.**
Proof:
- Code. The encoder gets zeros in place of the characteristics c (`dycon42/agent.py:191`: `c if self.c_in_encoder else torch.zeros_like(c)`; the
  switch is false, `dycon4/config/defaults.yaml:5`). The own proposal reads `[e, h_prev, z_prev]` (line 217), the response reads e, h, job, target, context and
  held claim (lines 375-377), and the Q-head reads `[h, z, tau, ctx_a]` (line 325). None of them reads c. Only the prediction *about teammates* does
  (`pred_features`, lines 157-165), and it is trained towards a target from the same skill-blind Q-head (lines 327-334, 407-410). So a robot's skills can reach its own action only
  through what its teammates predict about it, in a later step.
- Behaviour (script B). I replaced each colour skill c by 1 − c in what the robots see. In v4.2 the greedy action of the same step stayed the same in 29000 of 29000
  agent-steps. Over whole episodes the reward moved a little, through the teammates' predictions (158.8 before, 160.6 after), and the skill per pick-up over 40 episodes was 0.511 before and 0.504 after. In v4 99.0 % of the actions stayed the same. In memComm
  only 63 to 66 % did, and it lost 31.0 and 25.1 points on two seeds.
- Results (A4). A random colour gives 0.4973 on S5 and the robot's own best colour gives 0.6985. v4.2 has 0.497 ± 0.001, v4 0.504 ± 0.005, all 13 v4.2 arms
  0.496 to 0.498. Stock A-QMIX has 0.563, memComm 0.590 and COPA 0.645. v4.2 − memComm = −0.093 (p < 0.0001).
- Text. Report line 824 lists for "v4, v4.2, v4.3" that keeping c out of the encoder "makes 'who should harvest which colour' a plan decision". Line
  4089: "the gap is an information gap, not a learning gap".

Already admitted: line 1198 says that v4 and v4.2 pick "at exactly that level" of chance. Line 824 says that the encoder choice is "Not ablated", line 1865 lists the
inputs of the own proposal, and line 4098 says that the skill analysis "has not been redone for v4 or v4.2 on 12 seeds". What remains: the report does not draw the
conclusion that v4.2's own decision has no access to the own skills, does not say that memComm reaches 0.59 with the same map and radio, and still explains the gap by information.
Why it matters: the report opens with colour choice as the first reason why this is an allocation problem (lines 258-261). The allocation layer
does not keep the skill use that the plain baselines learn. v4.2 wins by collecting more, not by better colour choice. For scale only: at memComm's skill level
v4.2's 22.1 pick-ups would pay about 20 points more (22.1 × 10 × 0.093), which is the size of its gap to COPA. In practice the pick-up count might fall.
What would resolve it: give c to the own proposal, the response and the Q-head (`c_in_encoder: true` is already a switch), retrain v4 and v4.2 on 12
seeds, and report skill per pick-up in every main table.

**M3. v4.2 is presented as giving exact agreement, but its robots disagree about twice as often as v4's.**
Proof: report lines 1849-1850: "max fusion gives exact agreement per agent within the hops covered, where averaging gives only approximate
agreement". Script A5: conflict rate 0.258 for v4.2 against 0.119 for v4 (12 seeds, p < 0.0001), and in episodes without delay 0.122 against 0.074. In the code
a learned response rewrites the own claim in the middle round (`dycon42/agent.py:283-297`), and equal scores are decided by the route of the message
(`dycon42/belief.py`: "ties go to the higher priority of the agent the candidate came through").
Already admitted: lines 1932-1933 say that nothing guarantees equal tables, and line 2626 says that agreement as a cause of the gain "is now in doubt". What remains: the size of the disagreement is not reported, and the "Why" of
the design still gives exact agreement as the reason. One caution: the two methods hold different plan objects, so I compare only the chosen
job per robot, which both have.
Why it matters: the stated reason for moving from v4 to v4.2 is contradicted by the project's own measurements.
What would resolve it: correct the claim and report the conflict rate by delay and by number of rounds.

**M4. The intent loss, one of v4.2's three auxiliary losses, uses labels that miss almost every pick-up.**
Proof:
- Code. The label is the map entry closer than `r_reach` = 0.1 to the robot (`dycon42/install.py:73`: `d.min(-1) < r_reach`). A free robot picks a resource up
  at distance ≤ 0.04 + 0.05 + 0.01 = 0.10 (`copa/environment/mpe84.py:315, 352`), and the resource moves elsewhere in the same step (`post_step`, lines
  265-284). So when the robot has "reached" the resource, the resource is no longer there.
- Measurement (script C, 40 episodes for each of 2 seeds). Of 968 and 934 pick-ups, 11 and 6 were labelled as "resource reached" (1.1 % and 0.6 %). Of the cases in
  which a free robot picks up a resource within the 12-step horizon, 1.7 % get a resource label and 94 % get none. Most resource labels fall on robots that
  *carry* something (183 of 203 and 225 of 240). For a carrying robot every harvest job points home
  (`dycon42/explicit.py`, `_entries`: "or home when carrying"), so no job can match such a label.
- Training logs: the loss still averages 7.5, 8.1 and 8.5 after 6.5 M steps (seeds 1001, 1009, 1023; column `int_loss` of `metrics.csv`). The
  value for a label that no job can match is −log(1e-6) = 13.8 (`dycon42/agent.py:424`).

My measurement uses greedy test episodes and not the training replay, but the geometry is the same in both.
Why it matters: report line 1919 says the loss scores "the entry actually reached 12 steps later". It does not do this for harvesting, which is
three quarters of the reward. The study of its weight (Part 6.13) therefore does not test the idea it names, and line 3696 still calls the intent
loss "the lead to follow".
Already admitted: no λ_int arm is significant after correction (lines 3692-3699 and 4432-4435, which also correct the older wording "significantly worse" in Appendix A), and `r_reach` was
never ablated (line 937). The label problem itself is not mentioned.
What would resolve it: take the label from the event log (which resource was picked up, delivery, catch), retrain, and draw no conclusion
about the idea behind λ_int until then.

**M5. "v4.2 beats v4" is weaker than it looks, and the pattern behind the explanation "remove v4's bad runs" is
what chance alone would produce.**
Proof:
- The two tests disagree: paired p = 0.023, Welch p = 0.054, Mann-Whitney is not significant either. The median difference is +5.2, half of the mean (A1). Neither batch of
  6 seeds is significant alone (p = 0.230 and 0.076).
- The paired test is justified by a shared seed effect. Report line 3059: "Pairing removes the seed effect, which dominates". Over all 36 pairs of the 9 runs with
  12 seeds, the mean correlation between runs is −0.09 (A2). A seed number is not a shared difficulty. For v4.2 and v4 r = 0.42, which is not significant with 12
  seeds (p = 0.18). A paired test stays valid without correlation, but the argument for preferring it over Welch is not supported.
- Line 2617: "The gain is concentrated where v4 trained badly." The correlation between the gain and v4's score is −0.75. Two *independent* runs with these
  spreads would give −0.82 (A2). So this pattern is what regression to the mean gives and is
  no evidence for a mechanism. Lines 2619 and 2942-2943 present it as the main effect.
- v4.2 is one of eight successors of v4 that were compared on S5 (v5 EB, v5 FL, v4.2 latent, v4.2, Mag1, Mag2, Mag3, Umbra1; report §5.9). A Bonferroni correction
  for eight gives 0.023 × 8 = 0.19.

Already admitted: the claim is marked "suggestive" (line 2927), the many tests have no correction (lines 2406-2408, 2962), and the seed assumption "is not checked" (line 2405;
also line 2965). What remains: it can be checked with the existing files, and they give no support for it. The "bad runs" explanation has no caveat.
Why it matters: this is the only positive claim that separates v4.2 from v4.
What would resolve it: 12 or more new seeds for both methods, one test named in advance, and no "bad seeds" explanation without a comparison to chance.

**M6. The v4.2 ablations use a high reference (six strong seeds), and one key conclusion breaks the report's own rule.**
Proof:
- All arms are compared with v4.2's first 6 seeds. These average 150.7. The next 6 seeds of the same method average 138.5 (Welch p = 0.034, A3). Twelve of the 13
  arms are below the reference, and the mean over all their seeds is 144.4, the same as v4.2's own 12-seed mean of 144.6.
- Against v4.2's 12 seeds the largest losses shrink: noMap −12.6 becomes −6.6 (p = 0.23), int0 −15.0 becomes −8.9 (p = 0.24), int3 −14.7 becomes −8.6 (p = 0.22), lmerge −6.2
  becomes −0.1. After a Holm correction for 13 arms, noMap has p = 0.85 (report lines 3883-3884).
- Report line 2591: "never a 6-seed mean against a 12-seed mean". Lines 3552-3554 do this: noCons is "18.6 points above v4's 12 seeds (Welch, p = 0.006)", "so v4.2's gain
  over v4 does **not** come from exchanging claims". On the same 6 seeds the difference is +9.4 with p = 0.12 (A1; Welch p = 0.136 is in the
  project's own `v42_noCons_compare_S5.txt`, line 28, but not in the report). Lines 3949-3950 repeat it.

My 12-seed comparison also mixes seed sets. It does not replace the matched test, but it shows how much depends on 6 seeds.
Already admitted: 6 seeds detect only 9 to 14 points (line 3843), noMap is "suggestive" and needs 12 seeds (line 3884), and v4.2's later seeds were weaker (lines 2640-2642).
What remains: the report does not carry this last fact over to the ablations, where a high reference moves *every* arm in the same direction.
Why it matters: "no weight beats 0.1" (line 3981) and the shared map as "the part that carries v4.2's gain" (lines 2636-2637) can both be helped by a high reference.
What would resolve it: run noMap, noCons, int0 and int3 on seeds 1013-1023, where the reference already exists, before any causal statement.

**M7. The report's main structural conclusion, that the explicit job layer is what matters, is stated much more strongly than the reward evidence allows.**
Proof: lines 3836-3837 call "v4's explicit job layer" the "one structural element that clearly matters beyond information", and row J1 (line 894) classes it as a REQUISITE,
which line 756 defines as something that "cannot be removed without breaking the method". But v5 FL, which has unnamed jobs and no hand-coded matching, scores 140.2, above v4's 134.1
(p = 0.33), and is not distinguishable from v4.2 (−4.5, p = 0.43). It beats memComm by 14.9 (Welch p = 0.008), while v4 beats memComm by 8.8 (p = 0.079) (A1). Lines 2912-2913 themselves say "v5
matches v4 without the task-specific job layer". The other evidence is weaker. The same-target measure is called "biased" in line 4073. v4.2 with latent jobs is 15.8 points below v4.2, but on
3 seeds (paired p = 0.15, Script D) and with another round schedule. The arms `noplanQ` and `auxQ` (section 6.4) show that the plan is needed as an input, not that its jobs must be named.
Already admitted: lines 3644-3646 say that "explicit jobs matter" rests on 3 seeds and "not on a p-value". What remains: the class REQUISITE, the word "clearly" and the design lesson
(lines 4210-4214) do not carry this caution.
Why it matters: this conclusion decides the direction of the project (lines 4212-4214: future work should remove learned parts around the job layer, "not replace it").
What would resolve it: state that explicit jobs are not shown to be needed for reward, or test v4.2 latent on 12 seeds with the same rounds as v4.2.

**M8. The best decentralised method in the 12-seed table at radius 0.1 L was set aside, and its runs were deleted.**
Proof: report line 2473 ranks Mag1 at 153.0 ± 11.6, above v4.2's 144.6, with +19.0 against v4 (p = 0.002). `archive/MOVES.tsv` lines 466-467 list `results_mag1/+mag1A` and
`results_mag1/tr_A_mag1` as `DELETED`. The report distrusts Mag1 because its two seed batches differ (lines 2954-2959). v4.2 and v4 also have batch gaps, in the other direction
(150.7 against 138.5, p = 0.034, and 143.2 against 124.9, p = 0.022; A3), and their 12-seed means are used.
Already admitted: the table keeps the Mag1 row, lines 2957-2958 and 4132-4137 discuss the batch gaps of all three methods and leave Mag1's unexplained, and lines 4243-4245 mention the
approved deletion. There is also a fair reason for the different treatment: Mag1 leads v4 by 2.1 points in the first batch and by 35.8 in the second (Script D), while v4.2 leads in both (+7.5 and
+13.6). The seed scores are kept in `archive/mag/data/mag1_12_compare_S5.txt`. What remains: without checkpoints and episode files nobody can now find the cause of the gap or repeat the test.
Why it matters: v4.2 is presented as the best developed decentralised version (line 2942). A higher score that was set aside for an unexplained gap, and then deleted, can look like
selection, even if none was intended.
What would resolve it: restore the checkpoints, or retrain Mag1 on 12 seeds from the code in the git history (commit `aa96121c`), and apply one batch rule to all methods.

**M9. The report does not place the method against known allocation work, and no standard allocation or communication method is compared.**
Proof: `grep -c -i "CBBA\|auction\|TarMAC\|Hungarian\|CommNet\|IC3Net" docs/TECHNICAL_REPORT.md` prints 0. The design note calls the fusion of v4.2's latent predecessor "a max-consensus" and a
"form of intention sharing (Kim, Park and Sung, ... ICLR 2021)" (`docs/DYCON42_FEASIBILITY.md:400-403`), but the report does not say this of v4.2. All learned baselines are A-QMIX variants or COPA. Relevant
work includes Choi, Brunet and How, "Consensus-Based Decentralized Auctions for Robust Task Allocation" (2009), Das et al., "TarMAC: Targeted Multi-Agent Communication" (2019), and Wang et al., "RODE:
Learning Roles to Decompose Multi-Agent Tasks" (2021).
Already admitted: `dycon4/README.md:74` says that naming kinds of work "keeps v4 away from task-instance allocation (CBBA-style lists of task #k)", and the design note of the abandoned
Umbra1 names auctions and CBBA (`docs/UMBRA_IMPLEMENTATION.md:328-329`) and planned greedy scripted policies, which "were never built" (line 361). So the authors know this work. What remains:
the report does not discuss it, and there is no comparison.
Why it matters: robots that exchange bids and keep the largest one per task are the core of consensus-based auctions. v4.2 keeps the most certain claim per robot, which is close. Without a comparison
the new part cannot be identified. The hand-coded map, job
mask and matching may also do much of the work.
What would resolve it: a related-work section, one auction or greedy-matching controller on the same map and radio with no learned plan, and one learned-communication baseline.

**M10. The evidence covers one task, and v4's advantage over the same-information baseline is absent on validation.**
Proof:
- Every result uses COPA's `mpe84` task. The sets with joining and leaving robots "have **not been evaluated** on any v4, v4.2 or baseline checkpoint" (line 2794).
- memComm and v4 noCons, the two runs that carry the causal argument, have no S3, S4, S5_inv2 or S5_inv3 evaluation: `ls results/2026-12-06_seeds12/data/+AQMIX_memComm/dycon/seed1001/evals
  ablations/v4/noCons_12seeds/data/+v4A_noCons/dycon/seed1001/evals` shows S5 only.
- On the validation set (3 to 5 robots, training skills) v4 is *below* memComm: 112.7 against 114.4, −1.7, p = 0.69 (A6). These are best-checkpoint scores on 200 episodes, so they
  are only indicative.
- At radius 0.2 L v4.2 and v4 are equal (+0.5, p = 0.853, line 2661).

Already admitted: the dynamic sets, open evaluation work on the other sets (line 4335) and the 0.2 L result. The validation comparison is not mentioned.
Why it matters: the benefit of the plan layer may be limited to one team size, one radius and unseen skills.
What would resolve it: evaluate memComm and noCons on all stored sets, run the dynamic sets, and add a second task.

---

## 5. Minor concerns

**m1. Tests after trimming are not valid at the stated level.**
Proof: removing the 2 of 12 seeds farthest from the median and then using Welch's test gives a false positive in 21.1 % of cases instead of 5 %, and 16.5 % for 1 of 6 (A7). `dycon4/README.md` ("What it
achieves") opens with the trimmed table; below it, line 50 gives all seeds and
says that v4's lead over noCons and A-QMIX with radio "is significant only with outliers removed". §5.6 shows only trimmed values. The rule is said to be "fixed before the 12-seed runs were
trained" (line 2412), but 5 of v4's 12 seeds had been evaluated on 2026-11-27 (`results/2026-12-04_seeds12/data/+v4A_std/dycon/seed1001/evals/S5_best_20261127-001125`, and the same stamp for 1003 to 1009), before the rule of 2026-12-02.
Why it matters: p = 0.022, 0.017 and 0.049 in these tables are too small. The report calls trimming a sensitivity check and
the all-seeds table the main result (lines 2414-2416), but it does not say that the trimmed p-values are biased.
What would resolve it: print no p-values for trimmed data, and use all seeds in §5.6 (S2 shows that this helps v4.2).

**m2. The "same information" baseline lacks one DyCon rule, and the comparison does not say so.**
Proof: line 317 says that v4 − `tr_AQ_comm` "measures what the plan layer adds beyond the information". The configurations also differ in the rule that steers an isolated robot home: `mode: rule` for v4 and v4.2,
`mode: 'off'` in `dycon4/config/aq_comm.yaml:32`. The project's own configuration says "comparisons must say so" (`dycon/config/dycon.yaml:267`). Lines 842 and 1491-1496 state the difference, but the sections that make the comparison (1.2, 1.5.1, 5.2 and 6.8) do not.
Why it matters: the rule acts in only 0.7 % of agent-steps (A5), so the effect is probably small, but nobody has measured it in training.
What would resolve it: one sentence in each comparison, and v4.2 without the rule.

**m3. The report gives the wrong training team size.**
Proof: line 2737 "The models are always **trained with 5-agent teams**" and line 2772 "none was trained with 3 or 4 agents". The saved configuration of v4 seed 1013 has `train_scenarios: start_n: 3, 4, 5`, and line 1251 of the
report says the same.
Why it matters: S3 and S4 are presented as generalisation to new team sizes. They are not.
What would resolve it: correct §5.6. Only the robots' skills and speeds are new there.

**m4. The described v4.2 message contains a field that is never sent.**
Proof: line 838 lists "+ $\pi^*_i$ (5) in the last round" and line 1935 counts "72 in the last round". The message is `dict(L=C, known=..., age=..., c=c, psi=psi, alive=...)` (`dycon42/agent.py:247`), and π* is computed only during training
(line 327: `if self.collect and torch.is_grad_enabled()`).
Why it matters: the method text and the communication cost do not match the code.
What would resolve it: correct both, and say that the prediction loss uses teammates' private values during training.

**m5. The arm that shows "the plan is needed as an input" changes several things at once.**
Proof: line 3220: `noplanQ` also puts c into the encoder, adds map tokens and switches the job loss off. `dycon4/agent_noplan.py` adds that received facts "reach the action one step later".
Already admitted: line 3264 calls the reading "an interpretation; no arm tests it directly".
Why it matters: line 3908 still marks the question as "answered (2026-12-12): seeing the targets". This is one of several possible readings.
What would resolve it: v4 with c and map tokens in the encoder and the plan kept.

**m6. The arm without map sharing also takes jobs away.**
Proof: a harvest or intercept job is allowed only if its target is in the robot's own map (`dycon4/tasks.py:218-222`). Without sharing, the spread of jobs in the team falls from 0.69 to 0.34 (A5, `D_role_spread`).
Why it matters: the loss may come from the hand-coded job mask and not from missing knowledge in the policy.
What would resolve it: an arm that shares the map for the mask only, or for the policy only.

**m7. S5 is both the development set and the test set at the level of methods.**
Proof: checkpoints are chosen on validation, which is correct. But methods are kept or stopped on S5: `scripts/chain_20261217.sh:5` "field corr >= 0.8 AND S5 >= 134.1", and `dycon42/paired.py:1-3` decides the name v4.2 on S5.
Why it matters: after many versions the best S5 score is optimistic. The validation result in S2 reduces this worry for v4.2.
What would resolve it: a new stored test set, used once, for the final methods.

---

## 6. Missing evidence

Still in training or planned, so not a fault: v4.3 (seeds 1001, 1003 and 1005 at the start of training in `ablations/v4.3/_reference/data/chain_v43.log`), v4.4, `noGRU`, `noMapMem`, `noMem`, `noPred`, `flatCert`, `noCtxQ`, `vdn`.

Missing, with no scheduled run, in order of importance. The report itself already lists items 4 (noMap), 5, 6 and 7 as open work:
1. v4 and v4.2 with the own skills as an input (M2).
2. v4.2 with a corrected intent label (M4).
3. An allocation baseline without learning on the same map and radio, and a learned-communication baseline (M9).
4. noMap and noCons on 12 seeds (M6).
5. noCons and noPred together. noCons alone keeps the learned predictions of the teammates, so teammate intentions have never been fully removed. The ablation plan names this arm only as a follow-up (`docs/ABLATION_PLAN_LEARNING_LAYERS.md:586`).
6. The dynamic team sets, and all sets for memComm and noCons (M10).
7. Radio stress and knock-out tests for v4.2. The report lists them as open (line 2843).
8. A second task or a clearly different team size.

## 7. Questions to the authors

1. Was it intended that v4.2's own proposal has no access to the robot's own skills, or was this lost when v4's scorer, which reads them, was replaced?
2. If `c_in_encoder` is switched on, does skill per pick-up rise to memComm's 0.59, and does the number of pick-ups stay at 22?
3. Did you check any `L_int` label against the event log? What share of the labels in the replay buffer can be matched by some job?
4. Why does the report say that agreement was not recorded, when `episodes.csv` has M3, M4 and M5 for v4, its noCons and every v4.2 arm?
5. In delay-free episodes `K5` reaches almost full agreement and gains nothing. In which setting do you expect agreement to pay, and will you fix that prediction before running it?
6. Why were the Mag1 checkpoints deleted before the batch gap was explained?
7. What is new in v4.2's claim fusion compared with consensus-based auctions?
8. If the shared map is the active part, is the contribution a hand-coded shared map, and how does it perform with a simple greedy controller?

---

## Appendix: scripts and outputs

Save a script as `/tmp/a.py` (or `b.py`, `c.py`) in the container and run it on the CPU:

```
docker exec copa_lab_rtx50 bash -c 'cd /root/marl-copa && PYTHONPATH=/root/marl-copa CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python3 -B /tmp/a.py'
```

Script B takes a run tag and a seed (`/tmp/b.py tr_A_v42 1009`), script C a seed (`/tmp/c.py 1009`).

### Script A: statistics

```python
# A: statistics from the per-seed files (CPU, about 1 minute)
import csv, itertools, json, numpy as np
from scipy import stats
from dycon import paths
from dycon4.compare import seed_means
def load(t):
    o = {}
    for f in sorted(paths.find_run(t).glob('*/seed*/evals/S5_best_*/episodes.csv'), key=lambda p: p.parent.name):
        o[int(f.parts[-4][4:])] = list(csv.DictReader(open(f)))
    return o
G = lambda rows, k: np.array([float(r[k]) if r[k] not in ('', 'None') else np.nan for r in rows])
ARMS = ['noCons','noMap','lmerge','K5'] + [a+b for a in ('job','pred','int') for b in '023']
T = ['+v42A','+v4A_std','+v4A_noCons','+AQMIX_memComm','+COPA_std','+v5A_fl','+AQMIX_std','+v4A_obs02','+v4B_std','tr_A_v42','tr_A_v42_obs02'] + ['tr_A_v42_'+a for a in ARMS]
D = {t: load(t) for t in T}
R = {t: {s: G(r,'M1_reward').mean() for s, r in d.items()} for t, d in D.items()}
def test(a, b, X=R, seeds=None, name=''):
    s = seeds or sorted(set(X[a]) & set(X[b])); x = np.array([X[a][i] for i in s]); y = np.array([X[b][i] for i in s]); d = x-y; n = len(d)
    ci = stats.t.interval(.95, n-1, d.mean(), d.std(ddof=1)/n**.5)
    sf = np.mean([abs((d*np.array(g)).mean()) >= abs(d.mean())-1e-12 for g in itertools.product((1,-1), repeat=n)])
    print('%s%s - %s: n=%d %+.3f median %+.3f CI [%.1f, %.1f] paired p=%.4f sign-flip p=%.4f Wilcoxon p=%.4f Welch p=%.4f r=%.2f' % (name, a, b, n, d.mean(), np.median(d), *ci,
          stats.ttest_rel(x,y).pvalue, sf, stats.wilcoxon(d).pvalue, stats.ttest_ind(x,y,equal_var=False).pvalue, np.corrcoef(x,y)[0,1]))
F = [1001,1003,1005,1007,1009,1011]; L = [1013,1015,1017,1019,1021,1023]
print('A1 headline'); test('+v42A','+v4A_std'); test('+v42A','+v4A_std',seeds=F); test('+v42A','+v4A_std',seeds=L)
test('+v42A','+AQMIX_memComm'); test('+v4A_std','+AQMIX_memComm'); test('+v4A_std','+v4A_noCons'); test('+v42A','+v5A_fl'); test('+v5A_fl','+AQMIX_memComm'); test('tr_A_v42_noCons','tr_A_v42_noMap'); test('tr_A_v42_noCons','+v4A_std')
loo = [stats.ttest_rel(*zip(*[(R['+v42A'][i],R['+v4A_std'][i]) for i in F+L if i != q])).pvalue for q in F+L]; print('leave-one-seed-out paired p: %.3f to %.3f' % (min(loo), max(loo)))
for z in ('S5','S4','S3','S5_inv2','S5_inv3'):
    x, y = [{s: v['reward'] for m in seed_means(t, z, include_excluded=True).values() for s, v in m.items()} for t in ('+v42A','+v4A_std')]
    k = sorted(set(x)&set(y)); print('  %s all %d seeds: %+.1f paired p=%.3f' % (z, len(k), np.mean([x[i]-y[i] for i in k]), stats.ttest_rel([x[i] for i in k],[y[i] for i in k]).pvalue))
print('A2 is a seed number a shared effect?')
c = [np.corrcoef([R[a][i] for i in F+L],[R[b][i] for i in F+L])[0,1] for a, b in itertools.combinations(T[:9],2)]
print('  9 runs with 12 seeds, %d pairs: mean r %.2f (min %.2f, max %.2f)' % (len(c), np.mean(c), min(c), max(c)))
x, y = [np.array([R[t][i] for i in F+L]) for t in ('+v42A','+v4A_std')]
print('  corr(v4.2 - v4, v4) = %.2f; value expected if v4.2 and v4 were independent: %.2f' % (np.corrcoef(x-y,y)[0,1], -y.std(ddof=1)/np.hypot(x.std(ddof=1),y.std(ddof=1))))
print('A3 the 6-seed reference of the v4.2 arms')
v = np.array([R['+v42A'][i] for i in F+L]); 
for t, u in (('v4.2',v),('v4',y)): print('  %s seeds 1001-1011 %.1f, seeds 1013-1023 %.1f, Welch p=%.3f, all 12 %.1f' % (t, u[:6].mean(), u[6:].mean(), stats.ttest_ind(u[:6],u[6:],equal_var=False).pvalue, u.mean()))
m = {a: np.array(list(R['tr_A_v42_'+a].values())) for a in ARMS}; print('  13 arms: %d below the 6-seed reference; mean of all their seeds %.1f' % (sum(q.mean() < v[:6].mean() for q in m.values()), np.concatenate(list(m.values())).mean()))
for a in ('noMap','int0','int3','lmerge'): print('  %s against the 12 v4.2 seeds: %+.1f Welch p=%.2f' % (a, m[a].mean()-v.mean(), stats.ttest_ind(m[a],v,equal_var=False).pvalue))
print('A4 mean skill per pick-up = (reward - deliveries - 4(caught - breaches)) / (10 pick-ups)')
sc = np.array([[q[:3] for q in s['chars'][:5]] for s in json.load(open('dycon/scenarios/S5.json'))]); print('  S5 robots: random colour %.4f, own best colour %.4f' % (sc.mean(), sc.max(-1).mean()))
K = {t: {s: (G(r,'M1_reward').sum()-G(r,'M2_delivered').sum()-4*(G(r,'M2_caught')-G(r,'M2_breaches')).sum())/10/G(r,'M2_collected').sum() for s, r in d.items()} for t, d in D.items()}
for t in T[:7]+['tr_A_v42_noCons']: print('  %-17s %.3f +- %.3f, pick-ups %.1f' % (t, np.mean(list(K[t].values())), np.std(list(K[t].values()),ddof=1), np.mean([G(r,'M2_collected').mean() for r in D[t].values()])))
q = [np.mean(list(K['tr_A_v42_'+a].values())) for a in ARMS]; print('  the 13 v4.2 arms: %.3f to %.3f' % (min(q), max(q))); test('+v42A','+AQMIX_memComm',K,name='  skill: ')
print('A5 agreement columns of episodes.csv (M3 conflict rate, M5 disagreement)')
M = {k: {t: {s: np.nanmean(G(r,k)) for s, r in D[t].items()} for t in ('+v42A','+v4A_std','+v4A_noCons','tr_A_v42','tr_A_v42_noCons','tr_A_v42_K5','tr_A_v42_noMap')} for k in ('M3_conflict_rate','M5_disagreement','D_role_spread','D_rally_frac')}
for t in M['M5_disagreement']:
    d0 = np.mean([np.nanmean(G(r,'M3_conflict_rate')[G(r,'delay')==0]) for r in D[t].values()])
    print('  %-17s M3 %.3f (delay-0 episodes %.3f)  M5 %.3f  job spread %.2f  steered home %.4f  reward %.1f' % (t, *[np.mean(list(M['M3_conflict_rate'][t].values())), d0], *[np.mean(list(M[k][t].values())) for k in ('M5_disagreement','D_role_spread','D_rally_frac')], np.mean(list(R[t].values()))))
for a, b in (('+v42A','+v4A_std'),('+v4A_std','+v4A_noCons'),('tr_A_v42','tr_A_v42_noCons')): test(a, b, M['M3_conflict_rate'], name='  M3: ')
print('A6 best Val score (val35, 200 episodes)')
V = {t: {int(f.parent.name[4:]): json.load(open(f))['score'] for f in paths.find_run(t).glob('*/seed*/best_val.json')} for t in ('+v42A','+v4A_std','+AQMIX_memComm','+v4A_noCons')}
test('+v42A','+v4A_std',V); test('+v4A_std','+AQMIX_memComm',V); print('  means', {t: round(np.mean(list(z.values())),1) for t, z in V.items()})
print('A7 type I error of "remove the k seeds farthest from the median, then Welch at 0.05" (normal data, no true difference, 20000 draws)')
g = np.random.default_rng(1); cut = lambda x, k: np.delete(x, np.argsort(-np.abs(x-np.median(x)))[:k])
for n, k in ((12,2),(6,1)): print('  n=%d k=%d: %.3f' % (n, k, np.mean([stats.ttest_ind(cut(g.normal(size=n),k),cut(g.normal(size=n),k),equal_var=False).pvalue < .05 for _ in range(20000)])))
```

Output:

```
A1 headline
+v42A - +v4A_std: n=12 +10.573 median +5.248 CI [1.7, 19.4] paired p=0.0234 sign-flip p=0.0229 Wilcoxon p=0.0342 Welch p=0.0536 r=0.42
+v42A - +v4A_std: n=6 +7.508 median +2.484 CI [-6.6, 21.6] paired p=0.2296 sign-flip p=0.2812 Wilcoxon p=0.4375 Welch p=0.1619 r=-0.31
+v42A - +v4A_std: n=6 +13.639 median +9.559 CI [-2.1, 29.3] paired p=0.0758 sign-flip p=0.0938 Wilcoxon p=0.0938 Welch p=0.0697 r=0.17
+v42A - +AQMIX_memComm: n=12 +19.332 median +16.722 CI [12.4, 26.3] paired p=0.0001 sign-flip p=0.0010 Wilcoxon p=0.0010 Welch p=0.0000 r=0.20
+v4A_std - +AQMIX_memComm: n=12 +8.759 median +12.550 CI [-1.1, 18.6] paired p=0.0767 sign-flip p=0.0801 Wilcoxon p=0.1099 Welch p=0.0785 r=0.09
+v4A_std - +v4A_noCons: n=12 +4.079 median +3.723 CI [-6.7, 14.9] paired p=0.4243 sign-flip p=0.4185 Wilcoxon p=0.4238 Welch p=0.4531 r=0.16
+v42A - +v5A_fl: n=12 +4.474 median +2.561 CI [-7.4, 16.4] paired p=0.4255 sign-flip p=0.4341 Wilcoxon p=0.5186 Welch p=0.4118 r=-0.03
+v5A_fl - +AQMIX_memComm: n=12 +14.858 median +14.586 CI [3.0, 26.7] paired p=0.0188 sign-flip p=0.0225 Wilcoxon p=0.0269 Welch p=0.0079 r=-0.33
tr_A_v42_noCons - tr_A_v42_noMap: n=6 +14.547 median +11.727 CI [4.1, 25.0] paired p=0.0159 sign-flip p=0.0312 Wilcoxon p=0.0312 Welch p=0.0319 r=0.52
tr_A_v42_noCons - +v4A_std: n=6 +9.411 median +11.405 CI [-3.5, 22.3] paired p=0.1197 sign-flip p=0.1562 Wilcoxon p=0.2188 Welch p=0.1362 r=0.25
leave-one-seed-out paired p: 0.017 to 0.050
  S5 all 12 seeds: +10.6 paired p=0.023
  S4 all 12 seeds: +9.6 paired p=0.023
  S3 all 12 seeds: +7.6 paired p=0.029
  S5_inv2 all 12 seeds: +12.0 paired p=0.021
  S5_inv3 all 12 seeds: +12.4 paired p=0.020
A2 is a seed number a shared effect?
  9 runs with 12 seeds, 36 pairs: mean r -0.09 (min -0.66, max 0.42)
  corr(v4.2 - v4, v4) = -0.75; value expected if v4.2 and v4 were independent: -0.82
A3 the 6-seed reference of the v4.2 arms
  v4.2 seeds 1001-1011 150.7, seeds 1013-1023 138.5, Welch p=0.034, all 12 144.6
  v4 seeds 1001-1011 143.2, seeds 1013-1023 124.9, Welch p=0.022, all 12 134.1
  13 arms: 12 below the 6-seed reference; mean of all their seeds 144.4
  noMap against the 12 v4.2 seeds: -6.6 Welch p=0.23
  int0 against the 12 v4.2 seeds: -8.9 Welch p=0.24
  int3 against the 12 v4.2 seeds: -8.6 Welch p=0.22
  lmerge against the 12 v4.2 seeds: -0.1 Welch p=0.97
A4 mean skill per pick-up = (reward - deliveries - 4(caught - breaches)) / (10 pick-ups)
  S5 robots: random colour 0.4973, own best colour 0.6985
  +v42A             0.497 +- 0.001, pick-ups 22.1
  +v4A_std          0.504 +- 0.005, pick-ups 20.5
  +v4A_noCons       0.525 +- 0.020, pick-ups 19.6
  +AQMIX_memComm    0.590 +- 0.017, pick-ups 17.0
  +COPA_std         0.645 +- 0.023, pick-ups 19.9
  +v5A_fl           0.496 +- 0.001, pick-ups 21.4
  +AQMIX_std        0.563 +- 0.028, pick-ups 16.0
  tr_A_v42_noCons   0.498 +- 0.001, pick-ups 23.0
  the 13 v4.2 arms: 0.496 to 0.498
  skill: +v42A - +AQMIX_memComm: n=12 -0.093 median -0.088 CI [-0.1, -0.1] paired p=0.0000 sign-flip p=0.0005 Wilcoxon p=0.0005 Welch p=0.0000 r=-0.41
A5 agreement columns of episodes.csv (M3 conflict rate, M5 disagreement)
  +v42A             M3 0.258 (delay-0 episodes 0.122)  M5 0.080  job spread 0.68  steered home 0.0065  reward 144.6
  +v4A_std          M3 0.119 (delay-0 episodes 0.074)  M5 0.024  job spread 0.67  steered home 0.0071  reward 134.1
  +v4A_noCons       M3 0.425 (delay-0 episodes 0.408)  M5 0.077  job spread 0.63  steered home 0.0078  reward 130.0
  tr_A_v42          M3 0.262 (delay-0 episodes 0.128)  M5 0.081  job spread 0.69  steered home 0.0065  reward 150.7
  tr_A_v42_noCons   M3 0.478 (delay-0 episodes 0.476)  M5 0.132  job spread 0.67  steered home 0.0071  reward 152.6
  tr_A_v42_K5       M3 0.198 (delay-0 episodes 0.009)  M5 0.063  job spread 0.68  steered home 0.0063  reward 150.4
  tr_A_v42_noMap    M3 0.039 (delay-0 episodes 0.009)  M5 0.022  job spread 0.34  steered home 0.0096  reward 138.1
  M3: +v42A - +v4A_std: n=12 +0.139 median +0.136 CI [0.1, 0.1] paired p=0.0000 sign-flip p=0.0005 Wilcoxon p=0.0005 Welch p=0.0000 r=0.64
  M3: +v4A_std - +v4A_noCons: n=12 -0.306 median -0.310 CI [-0.3, -0.3] paired p=0.0000 sign-flip p=0.0005 Wilcoxon p=0.0005 Welch p=0.0000 r=-0.03
  M3: tr_A_v42 - tr_A_v42_noCons: n=6 -0.215 median -0.228 CI [-0.2, -0.2] paired p=0.0000 sign-flip p=0.0312 Wilcoxon p=0.0312 Welch p=0.0000 r=-0.24
A6 best Val score (val35, 200 episodes)
+v42A - +v4A_std: n=12 +8.706 median +2.655 CI [0.4, 17.0] paired p=0.0413 sign-flip p=0.0459 Wilcoxon p=0.0923 Welch p=0.0742 r=0.36
+v4A_std - +AQMIX_memComm: n=12 -1.703 median +1.695 CI [-11.0, 7.6] paired p=0.6942 sign-flip p=0.6787 Wilcoxon p=0.9097 Welch p=0.6928 r=0.01
  means {'+v42A': 121.4, '+v4A_std': 112.7, '+AQMIX_memComm': 114.4, '+v4A_noCons': 110.8}
A7 type I error of "remove the k seeds farthest from the median, then Welch at 0.05" (normal data, no true difference, 20000 draws)
  n=12 k=2: 0.211
  n=6 k=1: 0.165
```

### Script B: are the own skills used?

```python
# B: python3 -B b.py TAG SEED  -> does the policy use its own colour skills? (c -> 1 - c in what the agents see; the reward keeps the true c)
import sys, numpy as np, torch
from dycon42.install import install; install()
from dycon import paths; paths.setup()
from dycon.config import load_run_config
from dycon.env.scenario import load_set
from dycon.env.vec_env import VecEnv
from dycon.evaluate import evaluate_scenarios
from dycon.methods import build, dims_from_obs
if __name__ == '__main__':
    torch.set_num_threads(2); ck = paths.find_run(sys.argv[1])/'dycon'/('seed'+sys.argv[2])/'best_val'
    cfg = load_run_config(ck/'effective_config.yaml'); cfg.device = 'cpu'; venv = VecEnv(cfg, 4, 1)
    m = build(cfg, dims_from_obs(venv.reset(), cfg), train=False); m.load_for_eval(ck); pol = m.policy; act = pol.act; n = [0, 0]
    def flip(o):
        o = dict(o); c = np.array(o['c'], copy=True); al = np.asarray(o['alive'])[..., None] > 0
        c[..., :3] = np.where(al, 1-c[..., :3], c[..., :3]); o['c'] = c; return o
    def probe(o, e, T):                       # same state, true and flipped skills: same greedy action?
        keep = pol.state, pol.hist, pol.counter.silent.copy(), pol.counter.prev_alive.copy()
        a2 = act(flip(o), e, T)[0]; pol.state, pol.hist, pol.counter.silent, pol.counter.prev_alive = keep
        a1, r = act(o, e, T); al = np.asarray(o['alive']) > 0; n[0] += int((a1 == a2)[al].sum()); n[1] += int(al.sum()); return a1, r
    for name, f in (('true skills', probe), ('flipped skills', lambda o, e, T: act(flip(o), e, T))):
        pol.act = f; torch.manual_seed(0); np.random.seed(0); R = evaluate_scenarios(m, venv, load_set('S5')[:40], cfg)
        s = lambda k: sum(x[k] for x in R)
        print('%s seed %s, %s: reward %.1f, skill per pick-up %.3f' % (sys.argv[1], sys.argv[2], name, s('M1_reward')/40, (s('M1_reward')-s('M2_delivered')-4*(s('M2_caught')-s('M2_breaches')))/10/s('M2_collected')))
    print('  same greedy action with flipped skills: %d of %d agent-steps (%.1f %%)' % (n[0], n[1], 100*n[0]/n[1])); venv.close()
```

Output:

```
tr_A_v42 seed 1009, true skills: reward 158.8, skill per pick-up 0.511
tr_A_v42 seed 1009, flipped skills: reward 160.6, skill per pick-up 0.504
  same greedy action with flipped skills: 29000 of 29000 agent-steps (100.0 %)
tr_A_v42_noCons seed 1005, true skills: reward 166.1, skill per pick-up 0.515
tr_A_v42_noCons seed 1005, flipped skills: reward 165.6, skill per pick-up 0.518
  same greedy action with flipped skills: 29000 of 29000 agent-steps (100.0 %)
+v4A_std seed 1005, true skills: reward 150.5, skill per pick-up 0.502
+v4A_std seed 1005, flipped skills: reward 155.1, skill per pick-up 0.513
  same greedy action with flipped skills: 28720 of 29000 agent-steps (99.0 %)
+AQMIX_memComm seed 1005, true skills: reward 137.0, skill per pick-up 0.593
+AQMIX_memComm seed 1005, flipped skills: reward 106.0, skill per pick-up 0.427
  same greedy action with flipped skills: 18342 of 29000 agent-steps (63.2 %)
+AQMIX_memComm seed 1007, true skills: reward 125.5, skill per pick-up 0.574
+AQMIX_memComm seed 1007, flipped skills: reward 100.4, skill per pick-up 0.422
  same greedy action with flipped skills: 19081 of 29000 agent-steps (65.8 %)
```

### Script C: intent labels

```python
# C: python3 -B c.py SEED  -> what does v4.2's intent label (dycon42.install.intent_labels) mark as "reached"?
import sys, numpy as np, torch
from dycon42.install import install, intent_labels; install()
from dycon import paths; paths.setup()
from dycon.config import load_run_config
from dycon.env.scenario import load_set
from dycon.env.vec_env import VecEnv
from dycon.methods import build, dims_from_obs
if __name__ == '__main__':
    torch.set_num_threads(2); ck = paths.find_run('tr_A_v42')/'dycon'/('seed'+sys.argv[1])/'best_val'
    cfg = load_run_config(ck/'effective_config.yaml'); cfg.device = 'cpu'; B = 8; venv = VecEnv(cfg, B, 1); torch.manual_seed(0)
    m = build(cfg, dims_from_obs(venv.reset(), cfg), train=False); m.load_for_eval(ck); S = load_set('S5')[:40]; n = np.zeros(9, int)
    for s in range(0, 40, B):
        o = venv.reset(S[s:s+B]); m.policy.reset(o); H, Y, A = [], [], []
        for t in range(145):
            H.append(np.asarray(o['hold']).copy()); A.append(np.asarray(o['alive']) > 0)
            Y.append(np.stack([intent_labels({k: np.asarray(o[k][b]) for k in ('o','e','alive')}, float(cfg.v42.r_reach)) for b in range(B)]))
            o = venv.step(m.policy.act(o, 0.0, cfg.consensus.T_r_end)[0])[0]
        H, Y, A = map(np.stack, (H, Y, A)); res = (Y >= 1) & (Y <= 6); up = A[1:] & (H[:-1] == 0) & (H[1:] > 0)
        got = np.stack([A[t] & (H[t] == 0) & (H[t+1:t+13] > 0).any(0) for t in range(132)])
        n += [A.sum(), (A & (Y >= 0)).sum(), (A & res & (H == 0)).sum(), (A & res & (H > 0)).sum(), up.sum(), (up & res[1:]).sum(), got.sum(), (got & res[12:144]).sum(), (got & (Y[12:144] < 0)).sum()]
    print('seed %s: agent-steps %d, with any label %d (%.1f %%); resource labels: %d on free agents, %d on carrying agents' % (sys.argv[1], n[0], n[1], 100*n[1]/n[0], n[2], n[3]))
    print('  pick-ups %d, labelled "resource reached" at the step of the pick-up: %d (%.1f %%)' % (n[4], n[5], 100*n[5]/n[4]))
    print('  free agents that pick up a resource within the 12-step horizon %d: label = a resource %d (%.1f %%), no label %d (%.1f %%)' % (n[6], n[7], 100*n[7]/n[6], n[8], 100*n[8]/n[6])); venv.close()
```

Output:

```
seed 1009: agent-steps 29000, with any label 1047 (3.6 %); resource labels: 20 on free agents, 183 on carrying agents
  pick-ups 968, labelled "resource reached" at the step of the pick-up: 11 (1.1 %)
  free agents that pick up a resource within the 12-step horizon 9963: label = a resource 168 (1.7 %), no label 9427 (94.6 %)
seed 1003: agent-steps 29000, with any label 1170 (4.0 %); resource labels: 15 on free agents, 225 on carrying agents
  pick-ups 934, labelled "resource reached" at the step of the pick-up: 6 (0.6 %)
  free agents that pick up a resource within the 12-step horizon 9617: label = a resource 167 (1.7 %), no label 9055 (94.2 %)
```

### Script D: small checks added during verification

Append these lines to Script A.

```python
print('D')
z = lambda t: {s: G(r,'M1_reward')[G(r,'delay')==0].mean() for s, r in D[t].items()}
Z = {t: z(t) for t in ('tr_A_v42','tr_A_v42_K5')}; print('  delay-0 reward', {t: round(np.mean(list(q.values())),1) for t, q in Z.items()}); test('tr_A_v42_K5','tr_A_v42',Z)
lat = {1001:136.6, 1003:141.1, 1005:121.0}   # archive/v5/data/v42_latent_compare_S5.txt
R['latent'] = lat; test('latent','+v42A')
mag = [136.0,163.1,136.0,156.9,143.1,137.1,158.8,163.8,165.2,162.2,156.8,157.7]   # archive/mag/data/mag1_12_compare_S5.txt, all 12 seeds
q = np.array(mag)-np.array([R['+v4A_std'][i] for i in F+L]); print('  Mag1 - v4: first 6 seeds %+.1f, last 6 seeds %+.1f' % (q[:6].mean(), q[6:].mean()))
print('  Mann-Whitney v4.2 against v4: p=%.3f' % stats.mannwhitneyu([R['+v42A'][i] for i in F+L],[R['+v4A_std'][i] for i in F+L]).pvalue)
```

Output:

```
D
  delay-0 reward {'tr_A_v42': 148.6, 'tr_A_v42_K5': 148.4}
tr_A_v42_K5 - tr_A_v42: n=6 -0.169 median -0.153 CI [-10.8, 10.4] paired p=0.9689 sign-flip p=0.9375 Wilcoxon p=1.0000 Welch p=0.9667 r=-0.09
latent - +v42A: n=3 -15.822 median -13.352 CI [-45.6, 13.9] paired p=0.1495 sign-flip p=0.2500 Wilcoxon p=0.2500 Welch p=0.1048 r=0.06
  Mag1 - v4: first 6 seeds +2.1, last 6 seeds +35.8
  Mann-Whitney v4.2 against v4: p=0.089
```

### Other commands

- `int_loss` (M4): `awk -F, '$2=="int_loss" && $1>6500000 {a+=$3; n++} END {print a/n}' results/2026-12-16_v42-seeds12/data/+v42A/dycon/seed1009/metrics.csv` prints 8.061 (seed 1001: 7.492, seed 1023: 8.515).
- r = 0.42, p = 0.18 for v4.2 against v4 (M5): `scipy.stats.pearsonr` on the two lists of 12 seed means. Mann-Whitney on the same lists: p = 0.089.

---

## Verification

A separate checker (an automated agent that did not write the review) went through every claim on 2026-12-23. It ran Scripts A, B (all five policies) and C (both seeds) again on the CPU, read every
cited line, and repeated the other commands. All printed numbers came out the same.

**Count.** 38 claims were checked: 5 strengths, 10 major concerns, 7 minor concerns, the summary paragraph, 3 reasons for the recommendation, 9 entries on missing evidence, and
3 statements outside these lists (the scope line in the header, the note about HEAD, the note on Appendix A in M4). 18 stayed as they were, apart from small wording changes in m2, m6 and
reason 3. 18 were corrected and 2 were dropped.

**Corrected.**
- Header: "40 runs" became the 24 runs that Script A reads.
- Reasons 1 and 2: limited to training ablations; "the main allocation variable" became "a key allocation variable"; "about 99 %" became "98 to 99 %".
- S3: the report does list both runs in the same tables; only the difference and a test are missing.
- S4: the report compares the two arms in words.
- M1: the small test-time effect of averaging (−2.54, p = 0.0026) was left out and is now named. The `K5` reward is now taken from the same delay-free episodes as its conflict rate. M3 does not
  exist for every arm (it is empty for `K0` and memComm and partly empty for `c4`), and M3 is not the "target conflict" that the report calls unrecorded.
- M2: the skill test compares actions within one step. Over whole episodes the skills have a small effect through the teammates' predictions. The admissions in lines 824, 1865 and 4098 were added.
- M3: the admission in line 2626 was added.
- M4: the report's own correction of the λ_int results (Part 6.13 and line 4432) was missing.
- M5: a quotation was not the report's wording. The admission that the many tests are not corrected (lines 2406-2408, 2962) was added. "The check fails" became "gives no support".
- M6: two quotations were not in the report and were replaced by real ones. The admission that v4.2's later seeds were weaker (lines 2640-2642) was added.
- M7: "not supported by reward" said too much. The evidence from v4.2 latent, `noplanQ` and `auxQ` was missing, and so was the caution in lines 3644-3646.
- M8: the report does discuss the batch gaps of v4 and v4.2, and Mag1's lead over v4 exists in one batch only, unlike v4.2's. The seed scores are still on disk.
- M9: the project's side documents do name CBBA and auctions; the report does not.
- M10: the open evaluation work in line 4335 was added to the admissions.
- m1: the README also gives the all-seeds result, and the report calls the all-seeds table the main one.
- m5: the report's own caution (line 3264) was added.
- Missing evidence: several items were called "not scheduled" although the report lists them as open work.

**Dropped.**
- The sentence that the new commits "only recorded files that were already in the working tree": it cannot be repeated by a reader.
- The statement in M4 that Appendix A "still reads" λ_int as a sweet spot near 0.1: Appendix A is a frozen log, and the report corrects that table in the note at line 4432.

**Effect on the recommendation.** It stays "reject". The corrections make M7 and M8 weaker, but they did not decide the recommendation. The points that did (M1 to M6, M9, M10) hold with the
narrower wording above.
