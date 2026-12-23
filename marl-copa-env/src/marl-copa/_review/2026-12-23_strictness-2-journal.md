# Review of DyCon v4 and v4.2, strictness 2 of 3 (journal)

- **Date:** 2026-12-23
- **Git commit reviewed:** `ebde3ad` (branch `results-v4`, with the uncommitted files of the working tree)
- **What was reviewed:** `docs/TECHNICAL_REPORT.md` Parts 1-7 (Appendix A only as background), `docs/ABLATION_PLAN_LEARNING_LAYERS.md`,
  the READMEs of `dycon4/`, `dycon42/` and `ablations/`, the code of both packages, and the per-seed and per-episode result files.
  I did not consult the other reviews. v4.3 and v4.4 are context only.
- **Standard applied:** a good specialised journal. The main claims must rest on correct statistics over seeds, on fair baselines, and on
  ablations that change one cause. The text must describe what the code does. A negative result is acceptable if it is stated as one.
  I do not ask for state-of-the-art numbers. A weakness that the report already admits counts only for what remains after the admission.

**How to read the proofs.** `TR` means `docs/TECHNICAL_REPORT.md`; all paths are relative to `src/marl-copa/`. Tags [A] to [L] point to the
output in the annex at the end, which also which also holds the scripts and the command. "Seed mean" is the mean S5 reward of one training run over 1000 test
episodes. S5 is the main test set (5 agents, unseen skills).

---

## 1. Summary and recommendation

**Summary.** A team of robots collects coloured resources and stops an invader, with a small view and a bad radio. DyCon v4 gives each
robot a map, five named jobs and a plan. The robots average their plans over three radio rounds, and a fixed rule turns the plan into one
target per robot. v4.2 replaces the averaged plan with a table of claims ("robot j does job a, with certainty p"), merged by maximum
certainty. It adds predictions of the teammates' jobs and gives the value network a summary of the teammates' claims. On 12 seeds the
authors report 144.6 for v4.2, 134.1 for v4, 125.3 for A-QMIX with memory, map and radio, 113.0 for A-QMIX, and 164.9 for COPA, whose
coach sees everything. Training without the consensus costs v4 4.1 points on 12 seeds (not significant) and v4.2 nothing measurable on six seeds.

**Recommendation: major revision.** Three reasons decided it:
1. All fourteen v4.2 ablation arms are compared with six reference seeds that score 12 points above the next six. Against the twelve seeds that
   already existed, the losses of the arms shrink by about 6 points and two readings change (M1).
2. The v4.2 agent never reads its own skills. It picks colours no better than chance. The report states the
   second fact but not the first, and one of its tables says the opposite (M3).
3. The method is presented as learned consensus, but the reward evidence does not support the consensus. The project's own logs also contradict
   one of the two design reasons given for v4.2, and the report does not use these logs (M4, M5).

The headline numbers reproduce (S1) and the report states its negative results openly (S3). Most points need new analysis or a few more seeds, not a new method.

---

## 2. Strengths

**S1. The headline numbers can be reproduced exactly from the stored files.** I recomputed the 12-seed means and tests from the per-seed files,
and they match the report.
- Proof: [A] gives v4 134.1 ± 14.7, v4.2 144.6 ± 10.2, COPA 164.9 ± 14.6 and v4.2 − v4 = +10.6, paired p = 0.023, Welch p = 0.054. TR:2474 reports
  "**144.6 ± 10.2** … +10.6 (0.054); **paired p = 0.023**".
- Why it matters: a reader can check the headline claims.

**S2. v4.2 clearly beats a learned baseline that has memory, the shared map and the radio.** The gain is +19.3 points with a tight interval. I found
no place in Parts 1-7 where this comparison is tested. It is the strongest result for v4.2 and should be reported.
- Proof: [A] "v42 - memComm: n=12 diff +19.3 CI95 [12.4, 26.3] paired p=7.7e-05, Welch p=2.6e-05". Search:
  `grep -n "v4\.2.*memComm\|memComm.*v4\.2" docs/TECHNICAL_REPORT.md` returns nothing.
- Why it matters: this p-value survives a Bonferroni correction for the report's 41 comparisons (41 × 7.7e-05 = 0.003). M7 explains what the comparison does not isolate.

**S3. The report states its negative results openly.** It says that the consensus is not shown to help, and it calls its own favourable trimmed
result an artefact.
- Proof: TR:235 "**The agreement itself is worth little in reward.**"; TR:2930, claim 9 (training v4 with consensus beats training it
  without): "**not established**". The trimmed result: TR:2576-2580 "The trimmed result is an artefact of the outlier rule: it removed v4's
  **two worst** seeds".
- Why it matters: the authors do not hide the main weakness, so the revision can build on the text.

**S4. In v4 the consensus does what it is built to do: it makes the robots' plans agree.** The conflict rate is the share of cases where two connected
robots hold different jobs for the same robot. It is 0.119 in v4 and 0.425 in the arm trained without averaging and without the agreement loss.
- Proof: [G] "M3_conflict_rate: v4 0.119, v4noCons 0.425; n=12 … paired p=2.1e-11". Definition: `dycon/metrics.py:5-7`, "the share whose argmax
  role differs". The arm removes both parts: `dycon4/config/v4_eps0.yaml`, "no averaging of the plan copies (eps = 0) and no training
  pressure to agree (L_acc off)".
- Why it matters: the mechanism works, so the missing reward gain is an informative negative result, not a broken implementation. The report does
  not use this evidence (M5).

**S5. The information limits and the test episodes are controlled in code.** The agent refuses any input that is not local, and every method plays the
same stored test episodes.
- Proof: `dycon42/agent.py:183-185` "raise ValueError('Non-local inputs passed to the DyCon v4.2 agent: …". `sha256sum dycon/scenarios/S5.json`
  gives `689c8622…48a5`, equal to `dycon/scenarios/MANIFEST.json:53`. The ordered list of episodes in `episodes.csv` is the same for v4, v4.2,
  A-QMIX, `memComm` and COPA on all twelve seeds ([L]).
- Why it matters: differences between methods cannot come from global information in the DyCon agent or from different test episodes.

---

## 3. Major concerns

**M1. The v4.2 ablations use a high reference, and the size of several effects depends on it.** Every arm is compared with the first six v4.2 seeds
(mean 150.7). The next six seeds average 138.5. The 13 arms at the standard radius average 144.4, which is the 12-seed mean of v4.2 itself
(144.6).
- Proof: TR:3047 "`tr_A_v42` | 1001-1011 (6) | 150.7 ± 6.0 | every v4.2 arm (paired)". [B] "first six seeds 150.7, last six 138.5, Welch p=0.034" and
  "mean of the 13 arms 144.4; v42 on 12 seeds 144.6". Against all twelve seeds, [B] gives:

  | Arm | vs six seeds (paired p) | vs twelve seeds (Welch p) |
  |---|---|---|
  | `noMap` (no map sharing) | −12.6 (0.077) | −6.6 (0.234) |
  | `lmerge` (learned map merge) | −6.2 (0.139) | −0.1 (0.969) |
  | `int0` (intent loss off) | −15.0 (0.034) | −8.9 (0.243) |
  | `int3` (intent loss 0.3) | −14.7 (0.048) | −8.6 (0.218) |
  | `noCons` (no claim exchange) | +1.9 (0.698) | +8.0 (0.136) |
  | `obs02` (radius 0.2 L) | +5.0 (0.153) | +11.1 (0.004) |

  The same seed numbers do not make the six-seed comparison fairer, because the seed number has no measurable effect across these runs: [C] "seed
  F=0.95 p=0.46". The arms as a group do not differ either: "arm F=1.55 p=0.12".
- What the report admits: the later v4.2 seeds were weaker (TR:2640); `noMap` is "Suggestive, not established" (TR:242); after a Holm correction no
  loss-weight arm is significantly worse (TR:3693-3695); the intent loss "needs more seeds before it counts as a result" (TR:3698). It warns about luck
  for the 3-seed v4 subset (TR:3052) and asks for a check "batch by batch" of 12-seed runs (TR:4134-4136). It does not say that the v4.2 reference
  itself is high. The 12-seed file is dated 2026-12-16 15:43 and the first arm after it (`noCons`) started on 2026-12-17 10:30, so the better
  reference was available.
- Why it matters: against twelve seeds the losses of `noMap`, `int0` and `int3` shrink from 13-15 points to 7-9 and are no longer near p = 0.05. The
  radius effect, reported as "only +5.0 (not significant)" (TR:3599), becomes +11.1 with p = 0.004. The six-seed numbers are the basis of "The shared map looks like
  what carries v4.2's information" (TR:240) and "The intent loss is the lead to follow" (TR:3696), so they steer the next experiments. The chain now
  running also tests its arms against `tr_A_v42` "on the same seeds" (`scripts/chain_ablations_20261217.sh:11`).
- What would resolve it: report every arm against the twelve seeds next to the six-seed test, starting with the existing files. Add seeds
  1013-1023 to `noCons`, `noMap` and `int0`. Test all 13 arms together before testing single arms.

**M2. The statistical argument for pairing is wrong, and the headline test for v4.2 against v4 is weaker than p = 0.023 suggests.** The report says that
pairing removes a dominant seed effect. The data show no such effect.
- Proof: TR:3059 "Pairing removes the seed effect, which dominates". [C] "mean correlation between runs over seeds -0.02". In [A] the correlations between
  12-seed runs go from −0.48 to +0.42. What dominates is run-to-run noise, not a shared effect of the seed number.
  (The sentence is right for knockouts, where one trained network is tested twice. It is wrong for runs trained separately.) For the headline itself, Welch gives
  p = 0.054; the first six seeds gave p = 0.230 (TR:2583). The next six were trained after that: seed 1011 was evaluated on S5 on
  2026-12-15 at 10:18, and seed 1013 started on 2026-12-16 at 00:30 ([K]).
- What the report admits: the pairing assumption is "not checked" (TR:2405), both tests are printed, there is no correction for about 41 comparisons
  (TR:2407), and the verdict is "suggestive" (TR:2927). I agree with that verdict. What remains is the wrong justification, a primary test that changes
  between tables (Welch for v4, paired for v4.2), and no statement that the second six seeds were
  added after the first result (TR:2596-2597 says only that they "were trained later").
- Why it matters: a paired test on unrelated runs is still valid, but with six seeds it has 5 degrees of freedom instead of about 10, so it loses
  power and gains nothing. The interval [1.7, 19.4] in [A] also allows a gain too small to matter.
- What would resolve it: choose one primary test and one primary comparison, and state them before the next runs. Give confidence intervals in the
  main tables. Say that the 12-seed test is a second look at the data. Correct TR:3059.

**M3. The v4.2 agent never reads its own skills or speed, and it chooses colours no better than chance.** The report motivates the job layer with the
skill of each robot, but in v4.2 no module that decides the robot's own job or action has the skill vector as an input.
- Proof (code): `dycon42/agent.py:191` encodes the view with `torch.zeros_like(c)` because `c_in_encoder: false` (line 431 of the `effective_config.yaml` of
  `+v42A` seed 1001). The own proposal is `self.pi_self(torch.cat([e, h_prev, z_prev], -1))` (`:217`), the response reads `e, h_prev`, the job, the
  target, the context and the held claim (`:375-377`), and the Q-head is `self.q_head(torch.cat([h, z, tau, ctx_a], -1))` (`:325`). The skill vector `c`
  enters the acting path only through the prediction of *other* robots (`:164`). So a teammate's claim can carry a weak trace of a robot's skill. Speed can also be guessed from the
  robot's own velocity, which it observes.
- Proof (test): I loaded the trained seed-1009 checkpoints on the CPU and redrew all skill vectors on fixed observations (script 2 in the annex). Without
  radio links: "v4.2 … max|dQ|=0.000000, jobs changed 0 of 260"; v4 changed 17 of 260. With all links up, v4.2 changed 2 of 260 and v4 changed 52.
- Proof (behaviour): [F] the mean skill per pick-up is 0.497 ± 0.001 for v4.2 and 0.504 ± 0.005 for v4. Chance is 0.5. A-QMIX without any communication
  reaches 0.563 and A-QMIX with map and radio 0.590 (p = 6e-10 against v4.2).
- What the report admits: TR:1197-1198 says that v4 and v4.2 pick "at exactly that level" of chance, and TR:2566 says that "A decentralised team
  picks what is near". TR:4098 lists the skill per pick-up on 12 seeds as open work. The report never says that the v4.2 robot does not read its own skill. A
  reader can only infer it from the formulas (TR:1865). TR:824 says the opposite: for v4, v4.2 and v4.3, "$c$ enters the plan only (scorer, keys,
  messages)", which makes "who should harvest which colour" a plan decision. That is not true for v4.2, which never calls the v4 scorer
  (TR:1904-1905). TR:2565 still quotes 0.554 for "DyCon"; that is an older version on 3 seeds.
- Why it matters: pick-ups are "three quarters or more" of the reward (TR:1195), and colour by skill is the first of three stated reasons why this is an
  allocation problem (TR:257-261).
  v4.2 gains by collecting more, not by choosing better colours (TR:1198-1199). The gap to COPA is called "an information gap" (TR:4089), but part of it may come from
  this design choice: the robot has its own skills and does not use them. For v4 the case is different: its scorer reads the skill, yet
  the result is still at chance, which also needs an explanation.
- What would resolve it: state the fact in Parts 1, 4.5 and 5. Train one arm with the own skill vector as an input to $\pi_{self}$, $\Delta_{self}$ and the
  Q-head (or `c_in_encoder: true`, which TR:824 lists as not ablated). Report the skill per pick-up in the main table.

**M4. The reward evidence does not support consensus as the contribution, and the null result for v4.2 is read too strongly.** The report admits the first
half. It then goes too far and rules the claim exchange out as the source of the gain.
- Proof: [A] "v4 - v4noCons: n=12 diff +4.08 CI95 [-6.74, 14.9]" and [E] "noCons - v42: n=6 diff +1.9 CI95 [-9.99, 13.8]". The second interval
  includes a loss of 10 points, which is the whole gain of v4.2. TR:3552-3553 says that noCons "is 18.6 points above v4's 12 seeds (Welch, p = 0.006 …),
  so v4.2's gain over v4 does **not** come from exchanging claims", and TR:3913 says "ruled out as the main source". This compares a six-seed mean with a
  twelve-seed mean, which TR:2591 forbids: "never a 6-seed mean against a 12-seed mean". On the same six seeds the gap is +9.4, p = 0.12 ([E]).
- The power statement is easy to misread. TR:3556-3557 says that a six-seed arm "detects only losses above about 12 points at this sd". This is the
  smallest significant difference (TR:3068-3069), not the loss that is found reliably. At that size the chance of detection is only 54 %; 80 % power
  needs 16.2 points ([E], sd 11.3). The 17-point figure used elsewhere (TR:2948-2949) is at 80 % power, so the two statements use different standards.
- What the report admits: noCons keeps the predictions of the teammates (TR:3554, and again in TR 7.3.1), "NOT_WORSE" is not "equal" and a loss of up to about 10
  points "could easily go unseen" (TR:3070-3072), and the consensus is not established (TR:2930). What remains is that the text still draws the
  firm conclusion that these cautions forbid.
- Why it matters: the name and the design of the method are about agreement. A reader needs to know if agreement is useless here or only unmeasured.
- What would resolve it: present the work as "named jobs, a shared map and a decoded target", with consensus as a tested component that shows no
  measurable reward gain in this setting. Or give positive evidence where agreement should matter (robots joining or leaving, several invaders, a worse
  radio). Replace "does not come from" by an equivalence test with a margin fixed in advance, on 12 seeds.

**M5. One of the two design reasons for v4.2 does not hold in its own logs, and the report does not use these logs.** Part 4.5 says that maximum fusion
gives exact agreement where averaging gives only approximate agreement. In the evaluations, v4.2's tables conflict twice as often as v4's plans.
- Proof: TR:1849-1850 "max fusion gives exact agreement per agent within the hops covered, where averaging gives only approximate agreement". [G]
  "M3_conflict_rate: v42 0.258, v4 0.119; n=12 diff +0.139 … paired p=5.5e-13", higher on every one of the 12 seeds. TR:1932-1933 also contradicts the first
  sentence: "nothing guarantees that two neighbours end a step with the same table".
- Proof (missing use): TR:4018-4019 lists "fewer conflicting targets, fewer job switches, a lower `cons_disagree`" and says "No arm has recorded these". For job
  switches this is wrong, and the conflict rate between jobs is also available: the columns `M3_conflict_rate` and `M4_switch_rate` are filled in the
  `episodes.csv` of all 14 finished v4.2 arms. For example, noCons switches jobs less than v4.2 (0.251
  against 0.286, p = 0.017, [G]). Conflicts between *targets* and `cons_disagree` are indeed not recorded for the arms (TR:3934).
- In fairness: the claim exchange does lower v4.2's conflict rate, from 0.478 in noCons to 0.262 ([G]). It only does not reach v4's level.
- What the report admits: TR:2625-2629 says that why v4.2 might be better "is not settled" and that the agreement reason "is now in doubt", because
  noCons loses nothing. It does not mention the measured conflicts.
- Limit of my proof: the measure compares the job each robot holds for a third robot or for itself. It does not say whether the conflict costs reward.
  The table entries of v4.2 are discrete, so I use only this rate and not the divergence measure M5, whose scale differs between the two methods.
- Why it matters: v4.2 differs from v4 in the fusion, the predictions, the learned response, the context in the Q-head, two new losses (`L_pred`, `L_int`),
  three removed ones (`L_acc`, `L_MI`, `L_coh`), and no TD gradient into the plan (TR:1911, TR:1921-1925). The finished arms
  change only the claim exchange, the map sharing or merge rule, the number of rounds, the radius and the loss weights. None removes the predictions, the learned response or the context in the
  Q-head, so the source of the +10.6 is unknown. The report calls this open (TR 7.3.1), but Part 4.5 still offers exact agreement as a reason.
- What would resolve it: report conflict rate and switch rate for every arm that records them (no training needed). Remove or correct the sentence at TR:1849. Attribute
  the gain only after `noCtxQ`, `noPred`, `flatCert` and an arm without $\Delta_{self}$.

**M6. "v4.2 removes v4's bad runs" is not shown; the pattern is mostly what chance produces.** The report sees large gains where v4 scored low. That happens
for any two methods with noisy seeds, because the v4 score is part of the difference.
- Proof: TR:2617-2619 "**The gain is concentrated where v4 trained badly.** … v4.2's main effect is to **remove v4's bad runs**"; repeated at TR:660,
  TR:2942-2943 and TR:3944-3945. [D] the correlation between the gain and the v4 score is −0.75. When the v4.2 seeds are shuffled at random, so that no pairing is left, it is −0.82
  on average. Sorting by v4.2's own scores reverses the picture: the gain is 12.9 on v4.2's best six seeds and 8.3 on its worst six.
- In fairness: a smaller spread of v4.2 is possible. [D] gives Levene p = 0.038 but Pitman-Morgan p = 0.22 (the test for paired data), so it is not settled.
- Why it matters: this is the report's main interpretation of its main result, and it points the reader to a mechanism (reliability) that the data
  do not show.
- What would resolve it: remove the claim, or test it on new seeds with a measure of spread chosen in advance.

**M7. The baselines do not isolate the "plan layer", and there is no simple rule-based baseline.** The report says that A-QMIX with memory, map and radio
(`memComm`) has "the same information as DyCon v4" (TR:1693) and reads the difference as the plan layer (TR:2574). The two differ in more than the plan.
- Proof: the baseline puts the robot's own skills in its own token (`dycon4/aqmix_comm.py:139`, `torch.cat([obs['o'] * a1, c, a_oh], -1)`), while v4 and v4.2
  zero them in the encoder (`dycon4/agent.py:112`, `dycon42/agent.py:191`). DyCon also has a hand-written job mask and decoding rule (TR:1811-1813, guard ring TR:345), a job loss, and
  a rule that sends isolated robots home, which the radio baselines switch off (TR:1491-1496). The last one is small: it acts in 0.7 % of robot-steps
  ([G], `D_rally_frac`). The v4 result against this baseline is also not significant: +8.8, CI [−1.1, 18.6], p = 0.079 ([A]).
- Proof (missing baseline): TR:378 argues that a hand-written rule needs too much task knowledge, but the mask, the matching and the ring are already such
  knowledge. The arm that would test it, `piSelfRule` ("nearest available resource, else intercept / scout"), is only a later option
  (`docs/ABLATION_PLAN_LEARNING_LAYERS.md:590`).
- What the report admits: TR:1693-1694 says that the plan, the consensus and the target decoding are all missing in `memComm`, and TR:1496 says
  that the radio baselines refuse the isolation rule. It does not mention the skill input. TR:2572 calls v4 against `memComm` "borderline", and TR:2570-2571 says that the A-QMIX comparison covers the whole package.
- Why it matters: since v4.2 picks colours at chance (M3), a rule such as "go to the nearest known resource, let the closest robot intercept" on the same
  map could come close. Without it, the value of *learning* the plan is unknown. S2 may then be a gain of the hand-written decoder.
- What would resolve it: add the rule-based policy on the same shared map (evaluation only), and `memComm` with the decoded target of a fixed rule as an
  extra input. Describe `memComm` as "similar information", and list the differences.

**M8. The test set S5 also steers the design.** The report says that "Test sets never choose a checkpoint"
(TR:1543). That is true, but S5 results choose methods,
default settings and stopping decisions, and the final claims are then made on S5.
- Proof: `dycon42/paired.py:1-3` defines the rule for adopting the name v4.2: a per-seed comparison with v4, which was made on
  S5 (first line of `ablations/v4.2/_reference/data/v42_vs_v4_paired.txt`). The nine loss-weight arms are ranked on S5
  (TR:3673-3687). The homogeneity gate that stopped an earlier version (v4.2 latent, TR:1972) used "the first 10 S5 scenarios" (`dycon42/homogeneity.py:3`).
  Mag3 was stopped by a bar on its S5 reward, among others (TR:4203). The command
  `find ablations archive results -path '*evals/S5_best_*' -name eval.json | sed -E 's#/[^/]+/seed[0-9]+/evals.*##' | sort -u | wc -l` gives 74 run folders
  evaluated on S5 (copies included).
- Why it matters: after many choices on one set, the best version looks better there than it is. S3, S4 and the sets with several invaders do not solve
  this, because they use the same checkpoints (TR:2769 says so) and, for several invaders, the same scenarios (TR:1271-1272).
- What would resolve it: generate a new, untouched test set, freeze v4, v4.2 and the baselines, and evaluate each once. This needs no training. For the
  next version, use a validation set with five robots and unseen skills for all design choices.

---

## 4. Minor concerns

**m1. The generalisation section describes the training teams wrongly.** It says twice that the models were trained only with five robots.
- Proof: TR:2737 "The models are always **trained with 5-agent teams**" and TR:2772 "none was trained with 3 or 4 agents". The configuration says
  `n_t_train: [3, 5]`, "n drawn from 3..5" (`dycon/config/dycon.yaml:33`), and TR:1251 agrees with the configuration.
- Why it matters: S3 and S4 test unseen skills, but not unseen team sizes. The section claims a kind of generalisation that was not tested.
- What would resolve it: correct both sentences. For unseen sizes, evaluate six robots.

**m2. The summary grades the evidence that "the plan matters as an input" too high.** It comes from two arms that change several things.
- Proof: `dycon4/config/v4_noplanq.yaml:5-7` changes the Q-head and GRU inputs, adds map tokens to the encoder, sets `c_in_encoder: true` and turns the job
  loss off. TR:3822 grades the evidence "strong (p = 0.021, 0.001)", with the six-seed reference. Against all twelve v4 seeds `noplanQ` is −19.4 with
  p = 0.083 and `auxQ` −16.6 with p = 0.003 ([H]). `auxQ` holds up; `noplanQ` alone does not.
- What the report admits: TR:3220-3221 lists these changes, and TR:3238-3240 gives both twelve-seed numbers. The summary table does not carry them over.
- Why it matters: this is the main positive finding on the plan in Part 6.
- What would resolve it: grade by the test against twelve seeds, which TR:3046 names the "main Welch test" for six-seed arms. Add an arm that only removes the target from the Q-head.

**m3. `noMap` does not only remove information; it also changes which jobs exist.**
- Proof: a harvest job is allowed only if "a present resource of colour t is in i's map" (`dycon4/tasks.py:221`). With `noMap` the spread of jobs over the
  team halves: "D_role_spread: noMap 0.343, v42 0.689 … p=7.5e-06" ([G]). TR:3525 describes the arm as "map merge off" with
  "messages, ψ and the claim exchange unchanged", and does not mention the job mask.
- Why it matters: a loss can come from missing information or from harvest jobs that are no longer allowed.
- What would resolve it: report the job spread for this arm, and add a variant that keeps the job mask of the merged map.

**m4. Runs do not record the code version.**
- Proof: `run_meta.json` of `+v4A_std` seed 1001, `+v42A` seed 1001 and `noMap` seed 1001 has only times, host, pid and status. The `launch.json` of
  `noMap` adds only the command and the job states. The first v4 seeds
  were trained on 2026-11-26 and the later ones on 2026-12-04, and the later `effective_config.yaml` has keys that the first one lacks
  (`diff` of seeds 1001 and 1013 shows `gru_reset_every`, `baseline`, `aq_map` and others).
- Why it matters: the five v4 seeds of the first batch average 142.5 and the seven of the second batch 128.0 (p = 0.08, [J]). The authors say "same code" (TR:5474), but a reader cannot check it.
- What would resolve it: store the commit hash and a list of changed files with each run, and retrain two early v4 seeds with the present code.

**m5. COPA is called the upper bound, but A-QMIX arms with a full view reach the same level or more, and COPA was not given the same memory.**
- Proof: TR:325 "it is the **upper bound**, not a competitor". TR:2499 lists A-QMIX with full view, memory and map at 177.8 ± 7.3 (4 seeds, one
  collapsed seed removed), above COPA's 162.7 (TR:2501). A-QMIX with full view, memory, map and radio has 166.5 ± 15.3 on 5
  seeds, none removed (TR:2500). COPA "keeps the A-QMIX one-step-memory quirk" (TR:1731-1732).
- Why it matters: the distance to the possible optimum may be understated, and COPA's score mixes full information with a weak memory.
- What would resolve it: call COPA a "centralised reference". If possible, train COPA with a carried memory state.

**m6. Settings are said to be identical for every method, but COPA uses a different batch size.**
- Proof: TR:950 "batch 256 … identical for every method so that only the method differs". TR:1729 "batch 512 windows"; `dycon/config/dycon.yaml:341`,
  `copa_batch_adjustment: true`, applied at `dycon/learner.py:207-209`.
- Why it matters: the statement is false, and the effect of the larger batch on COPA's score is not known.
- What would resolve it: correct TR:950, and state the tuning effort spent on each method.

**m7. Part 5.6 shows only trimmed results, and one status entry is out of date.**
- Proof: TR:2415 names all seeds "the main result", but the table of Part 5.6 uses only ten of twelve seeds (TR:2738-2739, stated openly). With all
  seeds, v4.2 − v4 is +7.6 on S3 (Welch p = 0.056, paired p = 0.029), +9.6 on S4 (0.044, 0.023), and +12.0 and +12.4 with two and three invaders
  (0.042, 0.021 and 0.038, 0.020) ([I]). The reading at TR:2766-2768 does not change under Welch's test. TR:3723 says that the
  generalisation sets of v4.2 are "not started", but Part 5.6 gives results for four of them.
- Why it matters: the reader must join several places to learn the current state.
- What would resolve it: put the all-seeds table first in Part 5.6, and update TR:3723.

---

## 5. Missing evidence

Not counted as faults:
- **Still training or queued:** v4.3 has three seeds in training, at 1.5 % of the arm's steps at line 201 of
  `ablations/v4.3/_reference/data/chain_v43.log` (the file still grows). v4.4 (two arms), `noGRU`, `noMapMem`, `noMem`, `noPred`, `flatCert`, `noCtxQ` and `vdn` have no result.
  `noPred` and `noCtxQ` are the two that matter most for M4 and M5.
- **Never evaluated for v4.2:** loss of messages, knockouts at test time and mode B (TR:3721-3722).

Needed for the claims:
- Teams that change during an episode. These sets exist, but no current model was evaluated on them (TR:1599; listed as open at TR:3932), although a changing team is the case where
  agreement should help most.
- Seeds 1013-1023 for the ablation arms that carry a conclusion (M1).
- An arm in which the robot reads its own skills (M3).
- A rule-based policy on the shared map (M7).
- An untouched test set (M8).

---

## 6. Questions to the authors

1. The second six v4.2 seeds started after the first six were evaluated ([K]). Did the six-seed result (+7.5, p = 0.230) cause the extension?
2. Was it intended that the v4.2 robot does not read its own skills and speed? If yes, how should it choose a colour?
3. v4's scorer does read the skill. Why is its skill per pick-up still 0.504?
4. Why were the 2026-12-17 arms compared with six seeds, when the twelve-seed run was finished the day before?
5. v4.2's tables conflict more often than v4's plans. Do you see this as a cost, or as robots changing jobs faster?
6. Which result would make you conclude that the consensus should be removed from the method?

---

## Annex: scripts and outputs

The scripts read files only and use the CPU. Save them as `/tmp/s1.py` to `/tmp/s4.py` inside the container and run:

```
docker exec copa_lab_rtx50 bash -c 'cd /root/marl-copa && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/root/marl-copa nice -n 10 python3 -B /tmp/SCRIPT.py'
```

### Script 1: statistics

```python
import csv, glob, json
import numpy as np
from scipy import stats
from scipy.optimize import brentq
P = dict(v4='results/2026-12-04_seeds12/data/+v4A_std', v42='results/2026-12-16_v42-seeds12/data/+v42A',
         copa='results/2026-12-06_seeds12/data/+COPA_std', aq='results/2026-12-06_seeds12/data/+AQMIX_std',
         memComm='results/2026-12-06_seeds12/data/+AQMIX_memComm', v4noCons='ablations/v4/noCons_12seeds/data/+v4A_noCons',
         noplanQ='ablations/v4/noplanQ/data/tr_A_v4_noplanQ', auxQ='ablations/v4/auxQ/data/tr_A_v4_auxQ')
ARMS = 'noCons noMap K5 lmerge job0 job2 job3 pred0 pred2 pred3 int0 int2 int3'.split()
P.update({a: 'ablations/v4.2/%s/data/tr_A_v42_%s' % (a, a) for a in ARMS + ['obs02']})
def ev(k, s='S5'):
    fs = sorted(glob.glob('%s/*/seed*/evals/%s_best_2*/eval.json' % (P[k], s)))
    return {int(json.load(open(f))['seed']): f for f in fs}
def met(k, m='reward', s='S5'): return {q: json.load(open(f))['metrics'][m]['mean'] for q, f in ev(k, s).items()}
def col(k, c):
    return {q: np.nanmean([float(r[c]) for r in csv.DictReader(open(f.replace('eval.json', 'episodes.csv'))) if r[c]]) for q, f in ev(k).items()}
def pair(A, B):
    q = sorted(set(A) & set(B)); x, y = np.array([A[s] for s in q]), np.array([B[s] for s in q]); d = x - y
    h = stats.t.ppf(.975, len(q) - 1) * d.std(ddof=1) / len(q) ** .5
    return 'n=%d diff %+.3g CI95 [%.3g, %.3g] paired p=%.2g' % (len(q), d.mean(), d.mean() - h, d.mean() + h, stats.ttest_rel(x, y).pvalue)
W = lambda A, B: stats.ttest_ind(list(A.values()), list(B.values()), equal_var=False).pvalue
R = {k: met(k) for k in P}; ar = lambda k: np.array([R[k][s] for s in sorted(R[k])])
print('[A] headline, S5, all seeds')
for k in P:
    if len(R[k]) == 12: print('   %-9s %.1f +/- %.1f' % (k, ar(k).mean(), ar(k).std(ddof=1)))
for a, b in [('v42', 'v4'), ('v4', 'memComm'), ('v42', 'memComm'), ('v4', 'aq'), ('copa', 'v42'), ('v4', 'v4noCons')]:
    print('   %s - %s: %s, Welch p=%.2g, r=%.2f' % (a, b, pair(R[a], R[b]), W(R[a], R[b]), np.corrcoef(ar(a), ar(b))[0, 1]))
for s in ('S3', 'S4', 'S5_inv2', 'S5_inv3'): print('   v42 - v4 on %s: %s' % (s, pair(met('v42', s=s), met('v4', s=s))))
v = ar('v42'); u = ar('v4')
print('[B] v42 first six seeds %.1f, last six %.1f, Welch p=%.3f' % (v[:6].mean(), v[6:].mean(), stats.ttest_ind(v[:6], v[6:], equal_var=False).pvalue))
print('   v4 first six seeds %.1f, last six %.1f' % (u[:6].mean(), u[6:].mean()))
M = np.array([ar(a) for a in ARMS]); print('   mean of the 13 arms %.1f; v42 on 12 seeds %.1f' % (M.mean(), v.mean()))
for a in ARMS + ['obs02']: print('   %-7s vs v42 six seeds %+.1f (paired p=%.3f) | vs v42 twelve seeds %+.1f (Welch p=%.3f)' % (
    a, ar(a).mean() - v[:6].mean(), stats.ttest_rel(ar(a), v[:6]).pvalue, ar(a).mean() - v.mean(), W(R[a], R['v42'])))
X = np.vstack([M, v[:6]]); a, b = X.shape; g = X.mean(); sa = b * ((X.mean(1) - g) ** 2).sum(); sb = a * ((X.mean(0) - g) ** 2).sum()
e = (((X - g) ** 2).sum() - sa - sb) / ((a - 1) * (b - 1)); fa, fb = sa / (a - 1) / e, sb / (b - 1) / e
print('[C] two-way ANOVA, 14 runs x 6 seeds: seed F=%.2f p=%.2f; arm F=%.2f p=%.2f; mean correlation between runs over seeds %.2f' % (
    fb, stats.f.sf(fb, b - 1, (a - 1) * (b - 1)), fa, stats.f.sf(fa, a - 1, (a - 1) * (b - 1)), np.corrcoef(X)[np.triu_indices(a, 1)].mean()))
d = v - u; rng = np.random.default_rng(0); pm = [np.corrcoef(p - u, u)[0, 1] for p in (rng.permutation(v) for _ in range(20000))]
print('[D] corr(v42-v4, v4) = %.2f; mean when the v42 seeds are shuffled %.2f' % (np.corrcoef(d, u)[0, 1], np.mean(pm)))
print('   mean gain on v4 worst six %.1f, best six %.1f; on v42 worst six %.1f, best six %.1f' % (
    d[np.argsort(u)[:6]].mean(), d[np.argsort(u)[6:]].mean(), d[np.argsort(v)[:6]].mean(), d[np.argsort(v)[6:]].mean()))
print('   equal spread? Pitman-Morgan p=%.2f, Levene p=%.3f' % (stats.pearsonr(d, u + v)[1], stats.levene(v, u).pvalue))
def pw(x, sd, n=6): t = stats.t.ppf(.975, n - 1); nc = x / sd * n ** .5; return stats.nct.sf(t, n - 1, nc) + stats.nct.cdf(-t, n - 1, nc)
for sd in (8.7, 11.3, 13.4): cr = stats.t.ppf(.975, 5) * sd / 6 ** .5; print('[E] n=6 sd %.1f: critical difference %.1f (power %.2f); 80%% power needs %.1f' % (sd, cr, pw(cr, sd), brentq(lambda x: pw(x, sd) - .8, 1, 60)))
print('   noCons - v42:', pair(R['noCons'], R['v42'])); print('   noCons - v4 same six seeds:', pair(R['noCons'], R['v4']))
print('[F] implied skill per pick-up = (reward - deliveries - 4(caught - breaches)) / (10 collected)')
G = {}
for k in ('copa', 'memComm', 'aq', 'v4', 'v42'):
    m = {c: met(k, c) for c in ('reward', 'deliveries', 'defenses_succeeded', 'defenses_failed', 'resources_collected')}
    G[k] = {s: (m['reward'][s] - m['deliveries'][s] - 4 * (m['defenses_succeeded'][s] - m['defenses_failed'][s])) / (10 * m['resources_collected'][s]) for s in m['reward']}
    print('   %-8s %.3f +/- %.3f' % (k, np.mean(list(G[k].values())), np.std(list(G[k].values()), ddof=1)))
print('   v42 vs aq Welch p=%.1g; v42 vs memComm p=%.1g' % (W(G['v42'], G['aq']), W(G['v42'], G['memComm'])))
print('[G] agreement columns of episodes.csv')
for a, b, c in [('v4', 'v4noCons', 'M3_conflict_rate'), ('v42', 'v4', 'M3_conflict_rate'), ('noCons', 'v42', 'M3_conflict_rate'), ('noCons', 'v42', 'M4_switch_rate'), ('noMap', 'v42', 'D_role_spread')]:
    A, B = col(a, c), col(b, c); q = sorted(set(A) & set(B)); print('   %s: %s %.3f, %s %.3f; %s' % (c, a, np.mean([A[s] for s in q]), b, np.mean([B[s] for s in q]), pair(A, B)), '; first is higher on %d of %d' % (sum(A[s] > B[s] for s in q), len(q)))
for k in ('v4', 'v42', 'memComm'): print('   D_rally_frac %s %.4f' % (k, np.mean(list(col(k, 'D_rally_frac').values()))))
for k in ('noplanQ', 'auxQ'):
    print('[H] %s: vs v4 same six seeds %s; vs v4 twelve seeds %+.1f, Welch p=%.3f' % (k, pair(R[k], R['v4']), ar(k).mean() - u.mean(), W(R[k], R['v4'])))
```

Output:

```
[A] headline, S5, all seeds
   v4        134.1 +/- 14.7
   v42       144.6 +/- 10.2
   copa      164.9 +/- 14.6
   aq        113.0 +/- 13.0
   memComm   125.3 +/- 6.7
   v4noCons  130.0 +/- 11.2
   v42 - v4: n=12 diff +10.6 CI95 [1.72, 19.4] paired p=0.023, Welch p=0.054, r=0.42
   v4 - memComm: n=12 diff +8.76 CI95 [-1.11, 18.6] paired p=0.077, Welch p=0.079, r=0.09
   v42 - memComm: n=12 diff +19.3 CI95 [12.4, 26.3] paired p=7.7e-05, Welch p=2.6e-05, r=0.20
   v4 - aq: n=12 diff +21.1 CI95 [7.09, 35.1] paired p=0.0069, Welch p=0.0012, r=-0.27
   copa - v42: n=12 diff +20.3 CI95 [6.64, 33.9] paired p=0.0074, Welch p=0.00085, r=-0.48
   v4 - v4noCons: n=12 diff +4.08 CI95 [-6.74, 14.9] paired p=0.42, Welch p=0.45, r=0.16
   v42 - v4 on S3: n=12 diff +7.56 CI95 [0.952, 14.2] paired p=0.029
   v42 - v4 on S4: n=12 diff +9.62 CI95 [1.62, 17.6] paired p=0.023
   v42 - v4 on S5_inv2: n=12 diff +12 CI95 [2.18, 21.9] paired p=0.021
   v42 - v4 on S5_inv3: n=12 diff +12.4 CI95 [2.42, 22.5] paired p=0.02
[B] v42 first six seeds 150.7, last six 138.5, Welch p=0.034
   v4 first six seeds 143.2, last six 124.9
   mean of the 13 arms 144.4; v42 on 12 seeds 144.6
   noCons  vs v42 six seeds +1.9 (paired p=0.698) | vs v42 twelve seeds +8.0 (Welch p=0.136)
   noMap   vs v42 six seeds -12.6 (paired p=0.077) | vs v42 twelve seeds -6.6 (Welch p=0.234)
   K5      vs v42 six seeds -0.3 (paired p=0.949) | vs v42 twelve seeds +5.8 (Welch p=0.209)
   lmerge  vs v42 six seeds -6.2 (paired p=0.139) | vs v42 twelve seeds -0.1 (Welch p=0.969)
   job0    vs v42 six seeds -9.7 (paired p=0.144) | vs v42 twelve seeds -3.6 (Welch p=0.602)
   job2    vs v42 six seeds -1.4 (paired p=0.747) | vs v42 twelve seeds +4.7 (Welch p=0.361)
   job3    vs v42 six seeds -2.4 (paired p=0.723) | vs v42 twelve seeds +3.7 (Welch p=0.547)
   pred0   vs v42 six seeds -5.2 (paired p=0.267) | vs v42 twelve seeds +0.9 (Welch p=0.849)
   pred2   vs v42 six seeds -5.1 (paired p=0.467) | vs v42 twelve seeds +1.0 (Welch p=0.879)
   pred3   vs v42 six seeds -9.9 (paired p=0.151) | vs v42 twelve seeds -3.8 (Welch p=0.494)
   int0    vs v42 six seeds -15.0 (paired p=0.034) | vs v42 twelve seeds -8.9 (Welch p=0.243)
   int2    vs v42 six seeds -2.2 (paired p=0.696) | vs v42 twelve seeds +3.9 (Welch p=0.485)
   int3    vs v42 six seeds -14.7 (paired p=0.048) | vs v42 twelve seeds -8.6 (Welch p=0.218)
   obs02   vs v42 six seeds +5.0 (paired p=0.153) | vs v42 twelve seeds +11.1 (Welch p=0.004)
[C] two-way ANOVA, 14 runs x 6 seeds: seed F=0.95 p=0.46; arm F=1.55 p=0.12; mean correlation between runs over seeds -0.02
[D] corr(v42-v4, v4) = -0.75; mean when the v42 seeds are shuffled -0.82
   mean gain on v4 worst six 19.4, best six 1.8; on v42 worst six 8.3, best six 12.9
   equal spread? Pitman-Morgan p=0.22, Levene p=0.038
[E] n=6 sd 8.7: critical difference 9.1 (power 0.54); 80% power needs 12.5
[E] n=6 sd 11.3: critical difference 11.9 (power 0.54); 80% power needs 16.2
[E] n=6 sd 13.4: critical difference 14.1 (power 0.54); 80% power needs 19.2
   noCons - v42: n=6 diff +1.9 CI95 [-9.99, 13.8] paired p=0.7
   noCons - v4 same six seeds: n=6 diff +9.41 CI95 [-3.49, 22.3] paired p=0.12
[F] implied skill per pick-up = (reward - deliveries - 4(caught - breaches)) / (10 collected)
   copa     0.645 +/- 0.023
   memComm  0.590 +/- 0.017
   aq       0.563 +/- 0.028
   v4       0.504 +/- 0.005
   v42      0.497 +/- 0.001
   v42 vs aq Welch p=4e-06; v42 vs memComm p=6e-10
[G] agreement columns of episodes.csv
   M3_conflict_rate: v4 0.119, v4noCons 0.425; n=12 diff -0.306 CI95 [-0.331, -0.281] paired p=2.1e-11 ; first is higher on 0 of 12
   M3_conflict_rate: v42 0.258, v4 0.119; n=12 diff +0.139 CI95 [0.131, 0.147] paired p=5.5e-13 ; first is higher on 12 of 12
   M3_conflict_rate: noCons 0.478, v42 0.262; n=6 diff +0.215 CI95 [0.181, 0.249] paired p=1.6e-05 ; first is higher on 6 of 6
   M4_switch_rate: noCons 0.251, v42 0.286; n=6 diff -0.0345 CI95 [-0.0598, -0.00915] paired p=0.017 ; first is higher on 0 of 6
   D_role_spread: noMap 0.343, v42 0.689; n=6 diff -0.346 CI95 [-0.393, -0.299] paired p=7.5e-06 ; first is higher on 0 of 6
   D_rally_frac v4 0.0071
   D_rally_frac v42 0.0065
   D_rally_frac memComm 0.0000
[H] noplanQ: vs v4 same six seeds n=6 diff -28.6 CI95 [-58.2, 1.06] paired p=0.056; vs v4 twelve seeds -19.4, Welch p=0.083
[H] auxQ: vs v4 same six seeds n=6 diff -25.8 CI95 [-34.8, -16.8] paired p=0.00072; vs v4 twelve seeds -16.6, Welch p=0.003
```

### Script 2: does the agent react to its own skills? (M3)

```python
import sys, torch
torch.manual_seed(0)
from dycon42.install import install; install()
from dycon42.tests.common import DIMS, env_obs, linked
from dycon.config import load
import dycon42.explicit as X, dycon4.agent as V4
import numpy as np
def test(name, make, cfgp, ck, links):
    cfg=load(cfgp,dict(device='cpu')); ag=make(cfg); sd=torch.load(ck,map_location='cpu'); sd=sd.get('agent',sd) if isinstance(sd,dict) else sd
    print(name,'load',ag.load_state_dict(sd)); ag.eval()
    dq=dj=n=0; mx=0.
    with torch.no_grad():
        for rep in range(4):
            obs=env_obs(cfg,steps=5+7*rep,B=16); obs=dict(obs); al=obs['alive']
            if links: obs=linked(obs)
            else: obs['links']=torch.zeros_like(obs['links'])
            out=[]
            for c in (torch.rand_like(obs['c'])*.8+.1, torch.rand_like(obs['c'])*.8+.1):
                o=dict(obs,c=c*al.unsqueeze(-1)); st=ag.init_state(al); h=[]
                for _ in range(4):
                    q,st,m,aux=ag.forward_step(o,st,h,.3); h=(h+[m])[-2:]
                out.append((q,aux['job']))
            a=al>0; mx=max(mx,float((out[0][0]-out[1][0]).abs()[a].max())); dj+=int((out[0][1]!=out[1][1])[a].sum()); n+=int(a.sum())
    print('%s links=%s: max|dQ|=%.6f, jobs changed %d of %d when every skill/speed vector c is redrawn'%(name,links,mx,dj,n))
R='results/2026-12-16_v42-seeds12/data/+v42A/dycon/seed1009/best_val/agent.th'; R4='results/2026-12-04_seeds12/data/+v4A_std/dycon/seed1009/best_val/agent.th'
for l in (False,True):
    test('v4.2',lambda c:X.V42Agent(c,DIMS),'dycon42/config/v42.yaml',R,l)
    test('v4  ',lambda c:V4.V4Agent(c,DIMS),'dycon4/config/v4.yaml',R4,l)
```

Output (the four lines "load <All keys matched successfully>" are left out):

```
v4.2 links=False: max|dQ|=0.000000, jobs changed 0 of 260 when every skill/speed vector c is redrawn
v4   links=False: max|dQ|=4.634745, jobs changed 17 of 260 when every skill/speed vector c is redrawn
v4.2 links=True: max|dQ|=0.718338, jobs changed 2 of 260 when every skill/speed vector c is redrawn
v4   links=True: max|dQ|=5.119575, jobs changed 52 of 260 when every skill/speed vector c is redrawn
```

### Script 3: extra numbers (added by the checker)

```python
# Run in the same folder as script 1 (saved as /tmp/s1.py); uses its functions.
import csv, glob, hashlib, json
exec(open('/tmp/s1.py').read().split("print('[A]")[0])
for s in ('S3', 'S4', 'S5_inv2', 'S5_inv3'): A, B = met('v42', s=s), met('v4', s=s); print('[I] v42 - v4 on %s, 12 seeds: %s, Welch p=%.3f' % (s, pair(A, B), W(A, B)))
u = R['v4']; e, l = [u[s] for s in u if s < 1011], [u[s] for s in u if s >= 1011]
print('[J] v4 seeds 1001-1009 %.1f (n=%d), 1011-1023 %.1f (n=%d), Welch p=%.2f' % (np.mean(e), len(e), np.mean(l), len(l), stats.ttest_ind(e, l, equal_var=False).pvalue))
J = lambda k, s: json.load(open('%s/dycon/seed%d/run_meta.json' % (P[k], s)))['start_local'][:16]
print('   v4 training starts: seed 1009 %s, seed 1011 %s, seed 1013 %s' % (J('v4', 1009), J('v4', 1011), J('v4', 1013)))
print('[K] v42: S5 evaluation of seed 1011 %s, training start of seed 1013 %s' % (json.load(open(ev('v42')[1011]))['evaluated_local'][:16], J('v42', 1013)))
h = {k: {hashlib.md5(repr([(r['scenario_id'], r['start_n']) for r in csv.DictReader(open(f.replace('eval.json', 'episodes.csv')))]).encode()).hexdigest()[:8] for f in ev(k).values()} for k in ('v4', 'v42', 'aq', 'memComm', 'copa')}
print('[L] hash of the S5 episode list, 12 seeds per method:', h)
```

Output:

```
[I] v42 - v4 on S3, 12 seeds: n=12 diff +7.56 CI95 [0.952, 14.2] paired p=0.029, Welch p=0.056
[I] v42 - v4 on S4, 12 seeds: n=12 diff +9.62 CI95 [1.62, 17.6] paired p=0.023, Welch p=0.044
[I] v42 - v4 on S5_inv2, 12 seeds: n=12 diff +12 CI95 [2.18, 21.9] paired p=0.021, Welch p=0.042
[I] v42 - v4 on S5_inv3, 12 seeds: n=12 diff +12.4 CI95 [2.42, 22.5] paired p=0.02, Welch p=0.038
[J] v4 seeds 1001-1009 142.5 (n=5), 1011-1023 128.0 (n=7), Welch p=0.08
   v4 training starts: seed 1009 2026-11-26T18:27, seed 1011 2026-12-04T10:07, seed 1013 2026-12-04T10:07
[K] v42: S5 evaluation of seed 1011 2026-12-15T10:18, training start of seed 1013 2026-12-16T00:30
[L] hash of the S5 episode list, 12 seeds per method: {'v4': {'c4a7beb8'}, 'v42': {'c4a7beb8'}, 'aq': {'c4a7beb8'}, 'memComm': {'c4a7beb8'}, 'copa': {'c4a7beb8'}}
```

### Script 4: replay check of the conflict rate (added by the checker)

```python
import sys, numpy as np, torch
from pathlib import Path
from dycon42.install import install; install()
from dycon import paths; paths.setup()
from dycon.config import load_run_config
from dycon.env.dynamic_env import DynamicResourceEnv
from dycon.env.scenario import load_set
from dycon.env.vec_env import stack
from dycon.methods import build, dims_from_obs
from dycon.rollout import DyConPolicy
torch.set_num_threads(2)
for name, d in [('v42','results/2026-12-16_v42-seeds12/data/+v42A/dycon/seed%d'),('v4','results/2026-12-04_seeds12/data/+v4A_std/dycon/seed%d')]:
  for seed in (1001, 1009):
    ck=Path(d%seed)/'best_val'; cfg=load_run_config(ck/'effective_config.yaml'); cfg.device='cpu'
    env=DynamicResourceEnv(cfg); me=build(cfg,dims_from_obs(stack([env.reset()]),cfg),train=False); me.load_for_eval(ck)
    n=c=ne=ce=0; by=dict(own=[0,0],third=[0,0]); dl={0:[0,0],1:[0,0],2:[0,0]}
    with torch.no_grad():
      for sc in load_set('S5')[:20]:
        o1=env.reset(sc); pol=DyConPolicy(me.agent,cfg.obs.mode,torch.device('cpu'),cfg); obs=stack([o1]); pol.reset(obs)
        for _ in range(cfg.env.max_steps):
            a,rec=pol.act(obs,0.0,cfg.consensus.T_r_end)
            P=np.asarray(rec['aux']['P'][0]); k=np.asarray(rec['aux']['known'][0]); G=np.asarray(o1['G'])
            v=(G[:,:,None]*k[:,None,:]*k[None,:,:])>0; arg=P.argmax(-1); has=P.sum(-1)>0
            cf=(arg[:,None,:]!=arg[None,:,:])&v; full=v&has[:,None,:]&has[None,:,:]
            n+=v.sum(); c+=cf.sum(); ne+=full.sum(); ce+=(cf&full).sum()
            D=int(np.asarray(obs['delay']).reshape(-1)[0]); dl[D][0]+=(cf&full).sum(); dl[D][1]+=full.sum()
            o1,_,_,_=env.step(a[0]); obs=stack([o1])
    print(name,seed,'M3 all rows %.3f (n=%d); rows where both hold a claim %.3f (share %.3f); by delay %s'%(c/n,n,ce/ne,ne/n,{q:round(x/max(y,1),3) for q,(x,y) in dl.items()}),flush=True)
```

Output:

```
v42 1001 M3 all rows 0.214 (n=208160); rows where both hold a claim 0.214 (share 1.000); by delay {0: 0.135, 1: 0.314, 2: 0.386}
v42 1009 M3 all rows 0.205 (n=217908); rows where both hold a claim 0.205 (share 1.000); by delay {0: 0.137, 1: 0.273, 2: 0.358}
v4 1001 M3 all rows 0.106 (n=235690); rows where both hold a claim 0.106 (share 1.000); by delay {0: 0.071, 1: 0.082, 2: 0.184}
v4 1009 M3 all rows 0.107 (n=226998); rows where both hold a claim 0.107 (share 1.000); by delay {0: 0.081, 1: 0.121, 2: 0.163}
```

---

## Verification

The checker, who did not write the review, did this on 2026-12-23, at commit `7c5bc9e3`. That commit contains the edits that were uncommitted when the review was
written, so the line numbers are the same. Scripts 1 and 2 were run again: every output line in the annex was reproduced exactly. All cited report
and code lines were opened. Script 3 was added for the numbers that the corrections need.

**Checked: 31 claims.** They are S1-S5, M1-M8, m1-m7, the numbers of the summary, the three reasons of the recommendation, and the seven points on missing
evidence. **Kept without a change: 6** (m1 and five of the points on missing evidence). **Corrected: 25.** **Dropped as a whole: 0**, but five statements inside claims were deleted.

**Corrected:**
- Summary numbers: the v4.2 result without consensus is now marked as a six-seed result.
- Reason 1: "lucky" is replaced by the measured gap, and "the readings change" by the two readings that do change.
- Reason 2: the report does say that colours are picked at chance. What it does not say is that the v4.2 robot never reads its own skill.
- Reason 3 and M5: exact agreement is one of two *design* reasons, not "the reason for the gain". The report itself says that this reason "is now in doubt"
  (TR:2625-2629). The fact that the exchange does lower the conflict rate is added. "Every DyCon arm" is now "all 14 finished v4.2 arms", because the v4 arm
  `K0` has no conflict values and `c4` has them for only a third of the episodes.
- S1: "every main claim" is now "the headline claims". S2: the correction for multiple tests is now calculated. S3: the proof for the "artefact" sentence is added.
- S4: the comparison arm also has no agreement loss, so the lower conflict rate is not due to averaging alone.
- S5: the old proof did not show that every method plays the same episodes. A direct check is added ([L]).
- M1: the report's own cautions were missing (Holm correction, "Suggestive, not established", "needs more seeds"). They are added.
- M2: the dates now prove that seeds 1013-1023 came after the first result.
- M3: TR:2566 and TR:4098 are added as admissions; "three quarters" is now "three quarters or more"; the skill is one of three stated reasons, not *the* reason.
- M4: the 12-point limit is defined in the report as the smallest significant difference, so it is "easy to misread", not "too optimistic".
- M6: "wrong mechanism" is now "a mechanism that the data do not show"; wrong line numbers are fixed.
- M7: the report does say that the target decoding is missing in `memComm`, and that the isolation rule is off there. Only the skill input is not mentioned.
- M8: line proofs are added for the checkpoint rule, the gate and the S5 stopping bar.
- m2: the report lists the changes and gives the twelve-seed numbers. Only the grade in the summary table remains as a concern. The line for "main test" was wrong.
- m3: the sentence on TR:3525 now quotes the text; "left with only the scout job" was not shown.
- m4: seed 1011 belongs to the second batch, so the averages are now 142.5 (5 seeds) and 128.0 (7 seeds).
- m5: the arm above COPA depends on one removed seed. An arm without removed seeds is added.
- m6 and m7: see the deleted statements. The training progress of v4.3 now points to a fixed log line, and the dynamic team sets are marked as admitted (TR:3932).

**Deleted statements:**
- S5: "the most common hidden error in this field". There was no proof.
- M5: "the report says that these logs do not exist". The report says this only for target conflicts, job switches and `cons_disagree`. It is wrong only for job switches.
- m6: "the difference favours COPA". No run with another batch size exists to show it.
- m7: "S3 is not the exception". This was true only because the review changed from Welch's test to the paired test; with Welch's test S3 stays at p = 0.056.
- m7: the outdated status of `noMap` at TR:1955. The same paragraph gives the final result (TR:1959-1960), and the preface warns about it (TR:209-212).

**Extra check of the main new measurement in M5.** Empty table rows could look like conflicts. Script 4 replays 20 S5 episodes with seeds 1001 and 1009 on the CPU.
Every compared row held a claim, and v4.2 again conflicted about twice as often as v4 (0.214 and 0.205 against 0.106 and 0.107).

**Effect on the recommendation.** It stays at major revision. M3 is new and fully confirmed, M1 and M4 still affect the main readings, and M7 and M8 are open.
