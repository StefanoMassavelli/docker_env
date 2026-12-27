# Review of DyCon v4 and v4.2, strictness 3 of 3 (top-journal)

**Date:** 2026-12-27. **Git commit reviewed:** `0e9f661a` (`git rev-parse --short HEAD`), branch `results-v4`.

**What was reviewed.** `docs/TECHNICAL_REPORT.md` (Part 1, Parts 2.12, 3.6 and 3.14, Parts 4.1 to 4.5 and 4.10, Parts 5 to 7; Appendix A
only through text search), `docs/ABLATION_PLAN_LEARNING_LAYERS.md` (sections 1 to 3), `dycon4/README.md` and `dycon42/README.md` (in part),
the code of `dycon4/` and `dycon42/` that decides, trains and fuses, `dycon4/aqmix_comm.py`, `copa/environment/mpe84.py`, and the raw S5 results
(`eval.json`, `episodes.csv`) of `results/` and `ablations/`. v4.3 and v4.4 are used only as evidence. I did not open any other file in
`_review/`. The report itself quotes two findings of the reviews of 2026-12-23 (open problems 30 and 31). I met them there and I checked both again myself.

**Standard applied.** I asked what a top journal asks. Is the contribution new against known work on decentralised task allocation,
learned communication and consensus? Do the data support the claimed cause, or does something simpler explain them? Was anything chosen
after the test results were seen? Does the code do what the text says? Do the results hold beyond one task? A weakness that the report
already admits is credited, and I judge only what remains. All statistics were recomputed from the per-seed files.

**How to repeat the proofs.** "Script X" means a script in the appendix of this file, saved in `/tmp/rev3/` inside the container and run with
`docker exec copa_lab_rtx50 bash -c 'cd /tmp/rev3 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python3 -W ignore -B X.py'`.
"Report:N" means line N of `docs/TECHNICAL_REPORT.md`. Unless stated, numbers are S5 rewards with all seeds kept.

---

## 1. Summary and recommendation

**Summary.** Teams of 3 to 5 simulated robots collect coloured resources and stop an invader. Each robot sees 0.65 m and talks over a lossy,
delayed radio. In DyCon v4 every robot keeps a map, shares it, and averages a learned plan over five named jobs with its neighbours. A
hand-written rule turns the plan into one target, which the Q-network reads. DyCon v4.2 replaces averaging by claim tables that are fused by a
maximum. On 12 seeds v4 scores 134.1, v4.2 scores 144.6, A-QMIX with the same map and radio 125.3, and the centralised COPA 164.9. Many ablations
remove one part at a time. The authors conclude that information and explicit targets matter, and that agreement adds no measurable reward.

**Recommendation: reject.** Three reasons decided it.
1. **The title idea does not survive.** The consensus changes the agreement between robots strongly and does not measurably change the reward (M1). v4.2, built to
   agree better than v4, agrees less (M2).
2. **The method does not solve the allocation problem it states.** Both versions choose colours at, or within 0.007 of, the chance level of skill, below plain A-QMIX (M3).
3. **What remains is not established or not explained.** The gain of v4.2 over v4 was found in an adaptive search on the test set and has no independent confirmation (M4). The gain
   of v4.2 over the baseline with the same map and radio is real, but its cause is not isolated and a hand-written rule is the simplest candidate (M7). Novelty is not argued at all (M8).

The honesty of the report is far above the usual level. As a negative result about consensus, a rewritten paper could be valuable.

---

## 2. Strengths

**S1. v4.2 clearly beats A-QMIX with the same map and radio.** This is the strongest positive result, and the table of established claims (Report:2938-2955) does not list it.
- Proof: Script A prints `v42-memComm n=12 d=19.33 med=16.72 sd=11.0 paired p=0.000 perm=0.001 wilc=0.001 welch=0.000 MW=0.000 ... LOO p 0.000-0.000 d 17.6..21.3`.
  Script C gives 144.6 against 125.3, paired p = 0.0001.
- Why it matters: the result holds for every test I tried and for every seed left out. The complete v4.2 package has real value on this task.

**S2. The published numbers reproduce from the raw files.**
- Proof: Script A gives v4 134.07 ± 14.66, v4.2 144.64 ± 10.16, COPA 164.89 ± 14.65, A-QMIX + map + radio 125.31 ± 6.65. Report:2489-2498 (table of Part 5.2)
  prints 134.1 ± 14.7, 144.6 ± 10.2, 164.9 ± 14.6 and 125.3 ± 6.7. All 23 paired p-values of the v4.2, v4.3 and v4.4 arms that I recomputed agree with Parts 6.10, 6.13 and 6.15.
- Why it matters: the disagreements in this review are about interpretation and design, not about arithmetic.

**S3. The report states most negative results openly.**
- Proof: Report:237 "**The agreement itself is worth little in reward.**"; Report:3790 "**The reference seeds are favourable.**"; the claim table (Report:2938-2955) marks
  the training effect of consensus "**not established**" and the claim exchange "**not supported**".
- Why it matters: a reader can find the main weakness without a reviewer.

**S4. The checkpoint protocol is clean and the main comparison has 12 seeds.**
- Proof: Report:1546 "**Test sets never choose a checkpoint**"; `dycon/config/dycon.yaml:210` "val_set: val35 # checkpoint selection (never reporting)". Script A loads 12 seeds of 1000 episodes for
  each main method.
- Why it matters: checkpoint choice cannot inflate the S5 numbers. (The choice between methods can, see M4.)

**S5. v4 depends less on its radio than the communicating baseline.** The report shows the drops without a test; the test supports them.
- Proof: `ablations/A-QMIX/_tables/data/fair_robustness_S5.txt`, column K0: v4 −3.2, −8.8, −3.4, −7.2, −8.2; `tr_AQ_comm` −10.5, −15.4, −21.6, −16.3, −31.0.
  Script F: `K0 drop v4 -6.2 vs AQ_comm -19.0 Welch p=0.018`.
- Why it matters: graceful loss of communication is useful in practice. It has 5 seeds, v4 only, and the report correctly says that it is not separated from the map.

---

## 3. Major concerns

**M1. Training with consensus changes the agreement strongly and has no measurable effect on the reward.** Removing it makes neighbours disagree 1.8 times (v4.2) to 3.6 times (v4) as often, and the
reward does not measurably change. This says more than "too few seeds to see an effect": the intermediate variable moved a lot and the outcome did not follow. It is not a proof of zero: the interval for v4 alone reaches +14.9.
- Proof (agreement): `M3_conflict_rate` is the share of comparisons in which two neighbours hold different jobs for the same robot. Script C prints
  `v4 noCons vs v4 (12): 0.425 vs 0.119 ... Welch p=3e-13` and `v4.2 noCons vs v4.2 (6): 0.478 vs 0.262 ... Welch p=1.1e-05`.
- Proof (reward): Script F prints `v4 (12) consensus - noCons +4.1 CI [-6.7, 14.9]`, `v4.2 (6) consensus - noCons -1.9 CI [-13.8, 10.0]`, and
  `inverse-variance pooled +0.9, normal 95% CI [-5.7, 7.5]`.
- Proof (a natural experiment): the fixed rule of v4.3 gives almost perfect agreement without message delay and much less with delay
  (Script B: conflict 0.006 at delay 0, 0.390 and 0.387 at delays 1 and 2; v4.2 on the same seeds has 0.128, 0.301 and 0.355). So v4.3 agrees more than v4.2 only at delay 0. If agreement paid, v4.3 would do
  best against v4.2 there. Script C prints the gap v4.3 − v4.2 by delay as `[-11.8 -10.  -11.6]`. On all 6 seeds the delay-0 gap is worse than the mean gap at delays 1 and 2, by 1.0 point on average.
- What the report admits: the missing training effect (Report:237), and that agreement was never tested with joins and leaves, several invaders or a worse radio (Report:4089-4090). It also gives a small effect at test time: switching the averaging
  off in a trained v4 costs 2.54 points (p = 0.0026, Report:659), and it says itself that this is no evidence that training with consensus is better (Report:2857-2858). What remains: Table T6.15 shows the conflict rate of the ten chain arms, but the report never gives it for `noCons`, the
  arm that answers the question. Report:4091-4092 says "No arm has recorded these" of three measures, one of them job switches, but `M4_switch_rate` and the job conflicts are in the `episodes.csv` files (Script B reads both; Report:4004 says so for the conflicts).
  Only the conflicts between targets are not recorded.
- Why it matters: the name of both methods and much of their machinery are about agreement.
- What would resolve it: a setting in which agreement must pay (contested single-robot tasks, several invaders, joins and leaves) with a consensus ablation there, 12 seeds or more. Otherwise, drop
  consensus from the title and present the negative result.

**M2. One of the two stated reasons for v4.2 is contradicted by its own data: v4.2 agrees less than v4.**
- Proof: Report:1852-1853 "max fusion gives exact agreement per agent within the hops covered, where averaging gives only approximate agreement". Script C prints
  `v4.2 vs v4 (12): 0.258 vs 0.119 diff +0.139 ratio 2.2 Welch p=2.8e-16 ranges [0.209,0.274] [0.093,0.132]`: no seed overlaps. Delay does not explain all of it:
  `delay 0: v4.2 vs v4: 0.122 vs 0.074 Welch p=1.8e-09`.
- What the report admits: the last sentences of Part 4.5 "Consensus" say that nothing guarantees equal tables. T6.15 lists 0.262 and 0.127, and Report:2643-2644 says that agreement as a reason for the gain "is now in doubt". That doubt rests only on the reward of `noCons`. What remains: the report never says that the new rule more than doubled the disagreement, and the "Why" sentence stands uncorrected.
  v4.2 robots also share a target more often than v4 robots (0.32 against 0.18, Part 5.8).
- Why it matters: v4.2 scores higher while it coordinates less by both measures. "Better consensus" is therefore not a supported explanation of its gain.
- What would resolve it: correct Part 4.5, report agreement for every version, and give a mechanism for the gain that is consistent with less coordination.

**M3. Neither version matches robots to the colours they are good at.** The paper motivates allocation with heterogeneous skills, and a pick-up pays 10 times the skill. v4.2 performs exactly at chance. v4 is 0.007 above chance and
below plain A-QMIX, which has no plan and no radio.
- Proof (behaviour, 12 seeds): skill per pick-up from Scripts B and F: COPA 0.645, A-QMIX + map + radio 0.590, A-QMIX 0.563, **v4 0.504, v4.2 0.497**. The mean skill in S5 is 0.497 (chance) and the
  mean best skill 0.698. `v42 AQ skill 0.497 vs 0.563 Welch p=4.1e-06`; `v4 AQ skill 0.504 vs 0.563 Welch p=1.1e-05`. v4's consensus even lowers it: `v4 noCons4 skill 0.504 vs 0.525 Welch p=4.7e-03`.
- Proof (code, input): `dycon42/agent.py:191` "self.encode(enc_in, c if self.c_in_encoder else torch.zeros_like(c), a_oh)" with `c_in_encoder: false`; `:217` "self.pi_self(torch.cat([e, h_prev, z_prev], -1))"; `:325` "self.q_head(torch.cat([h, z, tau, ctx_a], -1))".
  The robot's own skills `c` are in none of them.
- Proof (code, training target): the job loss cannot teach skill in v4.2. Its target `pi_star` is a softmax of `self.q_head(xin)` with `xin` = memory, job, target features, context (`dycon42/agent.py:327-334`), again without `c`.
  The teammate predictor does receive `c_j`, but it is trained towards the same skill-blind target (`:407-410`). In v4 the critic that defines the job target reads only `[h; z; tau_t]` (`dycon4/agent.py:218-236`), so skill can enter only through the plan vector `z`.
- What the report admits: a large part. Report:1200-1202 says that v4 and v4.2 pick at the level of a random colour. Open problem 30 and Part 7.3.8 name the cause for v4.2 to v4.4, on 6 seeds. Report:3794-3795 says that every arm was trained with this defect. What remains: the table of 7.3.8 shows 0.503 for v4, but the problem is stated only for v4.2 to v4.4;
  the report says that the Q-head does not read the skills, but not that this also makes the training target of the jobs and of the teammate predictor blind to skill; Report:4162 still calls the difference to COPA "an information gap, not a learning gap", although a robot's own skill is information it has; and no fix is trained or scheduled.
  The report expects that "The gain from a fix may therefore be small" (Report:4241), because better colours went together with fewer pick-ups in other runs. That is a fair caution, but the possible size is not small. With v4.2's own 22.1 pick-ups, reaching the baseline's 0.590 would be worth `+20.6` reward (Script F, an upper estimate that assumes the same number of pick-ups). The whole gap to COPA is 20.3.
- Why it matters: "who does what" is decided without knowing who is good at what. Every v4.2 ablation is conditional on this defect: the claim exchange has little chance to show its value for matching skills if the jobs are trained towards a target that ignores skill.
- What would resolve it: skills as an input of the proposal, the response and the critic; v4 and v4.2 retrained with 12 seeds; `noCons`, `noMap` and `noPred` repeated on the corrected method.

**M4. "v4.2 beats v4" was found in an adaptive search on the test set, and no independent test confirms it.**
- Proof (stopping): the first 6 seeds gave no significant result and 6 more were then added. Script E: `first 6 seeds 7.5 paired p 0.23`, `added 6 seeds 13.6 paired p 0.076`, `all 12 10.6 paired p 0.023`. The start times in
  `run_meta.json` show two launches: seeds 1001 to 1011 on 2026-12-14 and 15, seeds 1013 to 1023 on 2026-12-16. If the extension depended on the first look, a p-value of 0.023 no longer means an error rate of 0.023.
- Proof (test choice): on the same data Welch gives 0.054 and Mann-Whitney 0.089, and the median gain is +5.25, half of the mean (Script A).
- Proof (search): seven other successor designs were compared with v4 on S5 (Report:2919-2925). Bonferroni over eight gives 8 × 0.023 = 0.18. In total 83 run tags have an S5 evaluation (Script E; this includes baselines, older versions and tags that repeat seeds), and S5 is also the decision set: `dycon42/paired.py`
  writes "DECISION WORSE / NOT_WORSE" from S5 rewards.
- Proof (no confirmation): the only other setting with both methods, radius 0.2 L, shows +0.5, p = 0.853 (Report:2946). The other four test sets use the same checkpoints (Report:2787-2788), so they are not new evidence.
- In fairness: both batches of 6 seeds point the same way, and the paired p stays between 0.017 and 0.050 when any one seed is left out (Script A).
- What the report admits: it calls the result "suggestive", gives the p = 0.230 of the first 6 seeds, warns about multiple tests and says that the gain is gone at 0.2 L. What remains: the interim look and the use of S5 for design decisions are not named as threats. Report:4427-4428 even plans the same kind of extension for other arms ("gets 6 more seeds"). Report:1546 ("Test sets never choose a checkpoint") is true, but the test set does choose the method.
- Why it matters: this is the only positive claim that separates v4.2 from v4.
- What would resolve it: freeze both methods, generate a new test set, train new seeds whose number is fixed in advance, and run one test.

**M5. The v4.2 ablations use a favourable reference and a pairing for which the data show no support.** The average changed v4.2 scores the same as v4.2 on 12 seeds.
- Proof (reference): the 6 reference seeds average 150.7, the 6 later seeds of the same method 138.5. Script C: `pooled 20 arms (no v4.4/vdn): 20 arms mean 144.6 n=120 vs +v42A 12 seeds 144.6`. Apart from v4.4 and `vdn`, changing a part costs on average nothing against this larger sample of v4.2.
- Proof (pairing): Report:3077 says "Pairing removes the seed effect, which dominates". Script C: `23 arms: mean r 0.07 median 0.02; negative in 11; mean sd(paired)/sd(unpaired) 0.96`. On average, the same seed number does not have the same luck in two arms. The paired test removes almost no variance and only loses degrees of freedom.
- Proof (consequence): against the 12 seeds `noMap` is −6.6 (Welch p = 0.23), `int0` −8.9 (0.24), `int3` −8.6 (0.22) and v4.3 −5.0 (0.42) (Script G). Within the 6 seeds, `noMap` ranges from p = 0.021 to 0.181 when one seed is left out (Script A). After Holm over all 23 arms only v4.4 and
  `vdn` remain (Script C).
- What the report admits: the favourable seeds, for the ablation chain, with a comparison against the 12-seed mean (Report:3790-3791); that the pairing assumption is not verified (Report:2982-2983); that "not significant" does not mean "no effect" (Report:3789); and that `noMap` needs 12 seeds (Report:3950-3951).
  What remains: the check of the pairing is easy and gives no support; the comparison against 12 seeds was not made for `noMap`, `int0` and `int3`, the arms with the largest losses after v4.4 and `vdn`; and the shared map "remains the leading candidate" (Report:3954) from the 6-seed comparison.
- Why it matters: apart from the mixer and the joint change made by v4.4, no conclusion about which part of v4.2 matters is supported, in either direction. The map-sharing explanation is an unconfirmed lead.
- What would resolve it: a 12-seed reference for every arm, Welch or permutation tests as the main test, 12 or more seeds for `noMap` and `noCons`, and an equivalence test with a margin fixed in advance.

**M6. The intent loss of v4.2 is trained on almost no labels. The report now admits the missed pick-ups, but its text and its conclusions have not followed.**
- Proof (code): a taken resource moves in the same environment step (`copa/environment/mpe84.py:270-284`), and `intent_labels` measures the distance to the positions after that step (`dycon42/install.py:66-74`).
- Proof (measured): Script L replays trained v4.2 policies (3 seeds, 8 S5 episodes each, CPU). These are greedy test episodes, not training data. `label at any step >=12: {'none': 0.957, 'home': 0.027, 'resource': 0.007, 'invader': 0.009} n 15960`. At the step of a pick-up the label is "none" in 534 of 543 cases and a resource in 9.
- What the report admits: open problem 31 (Report:4006) says that the labels miss 98 to 99 % of the pick-ups and that the λ_int arms "do not test what they were meant to test". What remains: 96 % of all robot-steps have no label at all, so the loss acts on about 4 % of them, mostly at home. Part 4.5 still says that the loss "grounds the claim in what the agent then does" (Report:1922-1923), and Part 6.13 still calls it "the lead to follow" (Report:3714).
- Why it matters: weights 0 and 0.3 both "cost" about 15 points for a term that carries almost no signal. One plausible reading is seed noise of that size, which would be a warning for every other 6-seed difference in Part 6.
- What would resolve it: record the entity that was touched (`agent.at` exists in the environment), retrain, and carry the warning of problem 31 into Parts 4.5 and 6.13.

**M7. The cause of the gain over the baselines is not isolated, and the simplest explanation is not tested.** DyCon gives the Q-network a concrete target made by a hand-written rule: greedy matching to resources, a guard ring, and the invader's position one step ahead. No baseline has this target.
- Proof (no sign that messages or claims are the cause): v4 trained with no messages at all is not measurably below the baseline that has the full radio: `K0-memComm n=5 133.0 vs 123.8 +9.2 ... Welch p=0.2075`. v4.2 without claim exchange is far above it: `noCons-memComm n=6 152.6 vs 124.0 +28.6 paired p=0.0028` (Script C).
- Proof (the target is the better candidate): taking the plan and target away from v4's Q-network costs 28.6 points on the same 6 seeds (Part 6.4, `noplanQ`; that arm also turns the job loss off and gives the encoder the skills). The rule is in `dycon4/tasks.py:275-357`, function `decode_targets`.
- Proof (the information is not the same): Report:317 says that `tr_AQ_comm` has "**the same information as DyCon v4**". It also feeds the robot's own skills to its encoder (`dycon4/aqmix_comm.py:139` "torch.cat([obs['o'] * a1, c, a_oh], -1)"), which v4 sets to zero. So v4 − baseline mixes the plan layer with a different input.
- Missing controls: a scripted policy that follows the decoded target; A-QMIX + map + radio + the target of the nearest known resource; v4.2 without exchange **and** without prediction (Report:3780-3781 says that both together are not tested, and Report:4477 lists the arm as a later one).
- What the report admits: that the decoded target carries the value of the plan and that it comes from hand-coded matching (Report:557-558, 3903-3905), and that the cause of v4.2's gain over v4 is open (Part 7.3.1). What remains: it never compares with the rule alone.
- Why it matters: if a fixed heuristic plus a navigator explains the gain, the learned plan and the consensus are not a contribution.
- What would resolve it: the three controls above. The first needs no training.

**M8. Novelty is not argued, and the comparison set is one family.**
- Proof (no literature): `grep -nE 'et al|arXiv|ICLR|ICML|NeurIPS' docs/TECHNICAL_REPORT.md` returns one line, 2168, and that is the string "target all". The report cites no prior work in this form and has no related-work section.
- Proof (known mechanism): the project itself calls the fusion of v4.2's first version, with latent jobs, "a max-consensus (each agent's job is set by the most certain claim in reach)" (`docs/DYCON42_FEASIBILITY.md:402-403`). Report:1974 says that this version used "The same consensus". Max-consensus on bids is the core of Choi, Brunet and How, "Consensus-Based Decentralized
  Auctions for Robust Task Allocation" (IEEE Transactions on Robotics, 2009). The project knows this work (`docs/UMBRA_IMPLEMENTATION.md:329`, `dycon4/README.md:74`), but the report does not mention it. The design document places that first version next to one paper on intention sharing and one on recursive reasoning (`docs/DYCON42_FEASIBILITY.md:400-402`); the report does not carry this over.
- Proof (baselines): the table of Part 5.2 holds only COPA, A-QMIX variants and the project's own versions. There is no auction or matching method, no learned-communication method (for example TarMAC, Das et al., 2019) and no policy-gradient method.
- Why it matters: a journal cannot judge a contribution that is not placed against its nearest neighbours. Averaging, max-consensus and auxiliary value distillation are each known; the paper must say what the combination adds.
- What would resolve it: a related-work section, a decentralised auction baseline on the same maps and radio, and at least one learned-communication baseline.

**M9. The evidence covers one task and the training team sizes, and differences in radio quality within the test set do not measurably change DyCon's reward.**
- Proof (team size): Report:2755 says "The models are always **trained with 5-agent teams**" and Report:2790 "none was trained with 3 or 4 agents". Both are false. `dycon/config/dycon.yaml:33` "n_t_train: [3, 5]"; the effective configuration of all 60 main runs has `[3, 5]` (Script E);
  Report:1254 says $n \sim U\{3,4,5\}$, and Report:280-281 says the same. S3 and S4 are therefore training team sizes, not generalisation to team size. No larger team was tested.
- Proof (radio): S5 episodes differ in delay and loss. Script C compares each method's reward by radio quality, minus A-QMIX (which has no radio) on the same episodes: `v4 reward(delay0)-reward(delay2) net +0.03 (p=0.97); loss<0.1 minus loss>0.2 -0.75 (p=0.25)`;
  `v42 ... -1.42 (p=0.11); ... -0.83 (p=0.19)`. Within this range a better radio does not measurably help DyCon. Only the A-QMIX + map + radio baseline shows a small delay effect (+1.93, p = 0.03).
- What the report admits: harder radio tests on a trained v4 cost little (−2.7 at 90 % loss, −6.2 with no messages, Report:2846-2848); dynamic teams were never evaluated (problem 27); v4.2 has no mode-B, robustness or larger-radius runs apart from 0.2 L; at 0.2 L its advantage is gone. What remains: the wrong team-size claim, and the motivation of Part 1.1, which lists the bad radio as one of three things that make the task hard.
- Why it matters: the report says that agreement was built for "joins and leaves, several invaders, a worse radio" (Report:4089). For joins and leaves there is no evaluation at all, and for a worse radio there are only tests of an already trained v4.
- What would resolve it: correct Part 5.6; evaluate the existing D3to5, D5to3 and Dvar sets, which need no training; test teams above 5, a second task, and radio settings that hurt the reward.

---

## 4. Minor concerns

**m1. The verdict "solid" for the oracle rests on one excluded seed.**
- Proof: Report:2953 gives `tr_AQF_mem` 177.8 against v4 142.5, "+35.3, Welch p = 0.001 (4 v 5)", "**solid for the gap**". Script G with all 5 seeds: `mean 148.2 vs v4 142.5 diff +5.6 Welch p=0.86`; seed 1003 scored 29.6. The exclusion was a decision made after the result
  (`dycon4/config/excluded_seeds.yaml`: "user decision, 2026-11-30"), before the general rule existed.
- Why it matters: the report discloses the exclusion and says that these numbers are bounds and not head-to-head results (Report:2987-2989), but the verdict stays "solid for the gap", and "Full observation with memory is the ceiling" is used to argue that information, not agreement, sets the limit. A collapse in 1 of 5 seeds is part of a method's performance.
- What would resolve it: print both numbers in the claim table and change the verdict, or add seeds.

**m2. "v4 beats communication alone on the same seeds" (Report:476) is a stronger heading than the data allow.** The text under the heading gives the 12-seed result itself (+8.8, p = 0.079).
- Proof: Script A, 12 shared seeds: `v4-memComm n=12 d=8.76 ... paired p=0.077 perm=0.080 wilc=0.110 welch=0.079 MW=0.175`. The report's own claim table says "borderline".
- Why it matters: the bold heading is what a reader keeps, and it rests on the first 5 or 6 seeds, which were v4's good ones (143.2 against 134.1 on all 12).
- What would resolve it: use the 12-seed result in the heading.

**m3. The training budget may be binding, and not equally for all methods.**
- Proof: Script C: the best checkpoint lies in the last 0.5 M of 7.5 M steps in 12 of 12 v4.2 seeds, 11 of 12 v4 seeds, 9 of 12 for A-QMIX + map + radio, 8 of 12 for COPA and 5 of 12 for A-QMIX.
- Why it matters: differences may partly be differences in learning speed. The report lists this for v4.2 only (open problem 14).
- What would resolve it: learning curves with confidence bands for all methods, and one longer run set for the main four.

**m4. The report contradicts itself because old status text is kept.**
- Proof: Report:4087 "No fixed agreement has ever been trained" against Report:3786 (v4.3 trained). Report:1958 "**training now**" for `noMap`, with the finished result a few lines later. Report:4252 v4.3 "has not been trained", under a note that it is trained.
- Why it matters: a reader cannot tell the present claim from an old one, and M1, M6 and M9 each contain a sentence that survived its own refutation.
- What would resolve it: keep history in Appendix A only and state each fact once.

---

## 5. Missing evidence

The report itself lists items 1, 4, 5 (for `noMap`) and 7 (except the larger teams) as open.

1. A consensus ablation in a setting where agreement should matter: several invaders, joins and leaves, contested tasks.
2. A scripted policy on the decoded targets, and a decentralised auction baseline (M7, M8).
3. v4 and v4.2 with the robot's own skills as an input of its decision and of its job target (M3).
4. v4.2 with neither claim exchange nor teammate prediction, and v4.2 with no messages at all (K = 0).
5. 12 seeds for `noCons` and `noMap` of v4.2 against the 12-seed reference.
6. A test set that no design decision has used.
7. Dynamic teams, more than 5 robots, mode B and radio-loss tests for v4.2.
8. A measured mechanism for v4.2's higher number of pick-ups (22.1 against 20.5 for v4, Script B) with less agreement and more shared targets.

## 6. Questions to the authors

1. Disagreement rises from 0.119 to 0.425 in v4 and from 0.262 to 0.478 in v4.2 when consensus is removed, and the reward does not move. What is consensus for in this task?
2. Why does max fusion with three rounds leave more than twice the disagreement of averaging, and still 1.6 times without delay? Is the middle-round response the cause?
3. v4's scorer receives the skills. Why does v4 still collect at almost the chance level of skill, and why does its consensus lower the skill per pick-up?
4. Was the extension of v4.2 from 6 to 12 seeds planned before the 6-seed result was known? Where is this written?
5. What reward does a robot get that simply walks to the target of `decode_targets` with a fixed job rule?
6. What does v4.2 contribute beyond a consensus-based auction whose bids are learned?
7. Which result would make you drop consensus from the name of the method?

---

## Appendix: scripts used

All scripts only read files. Save each one in `/tmp/rev3/` in the container under the name given. `st.py` holds the paths and the loader.

**Loader** (`st.py`)

```python
import json,glob,numpy as np,os,re
from scipy import stats
R='/root/marl-copa/'
P={'v4':'results/2026-12-04_seeds12/data/+v4A_std/dycon','v42':'results/2026-12-16_v42-seeds12/data/+v42A/dycon','COPA':'results/2026-12-06_seeds12/data/+COPA_std/copa',
'memComm':'results/2026-12-06_seeds12/data/+AQMIX_memComm/dycon','AQ':'results/2026-12-06_seeds12/data/+AQMIX_std/aqmix','noCons4':'ablations/v4/noCons_12seeds/data/+v4A_noCons/dycon','v4_02':'results/2026-12-06_seeds12/data/+v4A_obs02/dycon','v42ref':'ablations/v4.2/_reference/data/tr_A_v42/dycon'}
for a in 'flatCert int0 int2 int3 job0 job2 job3 K5 lmerge noCons noCtxQ noGRU noMap noMapMem noMem noPred obs02 pred0 pred2 pred3 vdn'.split(): P[a]=f'ablations/v4.2/{a}/data/tr_A_v42_{a}/dycon'
P['v43']='ablations/v4.3/_reference/data/tr_A_v43/dycon'
for a in ('rule','learned'):P['v44_'+a]=f'ablations/v4.4/{a}/data/tr_A_v44_{a}/dycon'
def load(n,s='S5',full=False):
    d={}
    for f in sorted(glob.glob(R+P[n]+f'/seed*/evals/{s}_best_*/eval.json')):
        j=json.load(open(f))
        if j['episodes']<1000: continue
        d[j['seed']]=j if full else j['metrics']['reward']['mean']
    return d
```

**Script A** (`a.py`)

```python
from st import *
D={n:load(n) for n in P}
for n in D: x=np.array([D[n][s] for s in sorted(D[n])]); print(n,len(x),round(x.mean(),2),round(x.std(ddof=1),2),'med',round(np.median(x),1),{s:round(D[n][s],1) for s in sorted(D[n])})
print('--- main pairs')
def cmpr(a,b):
    A,B=D[a],D[b]; c=sorted(set(A)&set(B)); x=np.array([A[s] for s in c]);y=np.array([B[s] for s in c]);d=x-y
    xa=np.array(list(A.values()));ya=np.array(list(B.values()))
    w=stats.ttest_ind(xa,ya,equal_var=False).pvalue; mw=stats.mannwhitneyu(xa,ya).pvalue
    n=len(d); import itertools
    if n<=12:
        S=np.array(list(itertools.product([1,-1],repeat=n))); perm=np.mean(np.abs((S*d).mean(1))>=abs(d.mean())-1e-9)
    loo=[stats.ttest_rel(np.delete(x,i),np.delete(y,i)).pvalue for i in range(n)]
    lod=[np.delete(d,i).mean() for i in range(n)]
    print(f'{a}-{b} n={n} d={d.mean():.2f} med={np.median(d):.2f} sd={d.std(ddof=1):.1f} paired p={stats.ttest_rel(x,y).pvalue:.3f} perm={perm:.3f} wilc={stats.wilcoxon(d).pvalue:.3f} welch={w:.3f} MW={mw:.3f} corr={np.corrcoef(x,y)[0,1]:.2f} LOO p {min(loo):.3f}-{max(loo):.3f} d {min(lod):.1f}..{max(lod):.1f}')
for a,b in [('v42','v4'),('v4','memComm'),('v42','memComm'),('v4','noCons4'),('noCons4','memComm'),('v42','COPA'),('v4','AQ')]: cmpr(a,b)
print('--- arms vs v42ref')
for a in 'noCons K5 lmerge noMap flatCert noPred noMem noGRU noMapMem noCtxQ v43 v44_rule v44_learned vdn job0 job2 job3 pred0 pred2 pred3 int0 int2 int3'.split(): cmpr(a,'v42ref')
```

**Script B** (`b.py`)

```python
from st import *
import csv
P.update({'noplanQ':'ablations/v4/noplanQ/data/tr_A_v4_noplanQ/dycon','auxQ':'ablations/v4/auxQ/data/tr_A_v4_auxQ/dycon','K0':'ablations/v4/K0/data/tr_A_v4_K0/dycon'})
C=['M1_reward','M2_delivered','M2_caught','M2_breaches','M2_collected','M3_conflict_rate','M4_switch_rate','M7_bytes_per_step','delay','p_loss','seed']
def ep(n):
    o={}
    for f in sorted(glob.glob(R+P[n]+'/seed*/evals/S5_best_*/episodes.csv')):
        r=list(csv.DictReader(open(f)))
        if len(r)<1000: continue
        d={c:np.array([float(x[c]) if x[c] not in('','nan') else np.nan for x in r]) for c in C}
        o[int(d['seed'][0])]=d
    return o
if __name__=='__main__':
  print('name n | skill/pick pickups caught breach | conflict all d0 d1 d2 | rew d0 d1 d2 | corr(rew,ploss) bytes switch')
  for n in ['COPA','v4','noCons4','K0','v42','v42ref','noCons','noMap','noPred','flatCert','K5','noCtxQ','v43','v44_rule','v44_learned','vdn','memComm','AQ','noplanQ','auxQ','int0','job0','pred0']:
    rows=[]
    for s,d in ep(n).items():
        sk=(d['M1_reward'].sum()-d['M2_delivered'].sum()-4*(d['M2_caught'].sum()-d['M2_breaches'].sum()))/(10*d['M2_collected'].sum())
        m=[d['delay']==k for k in (0,1,2)]
        rows.append([sk,d['M2_collected'].mean(),d['M2_caught'].mean(),d['M2_breaches'].mean(),np.nanmean(d['M3_conflict_rate']),*[np.nanmean(d['M3_conflict_rate'][k]) for k in m],*[d['M1_reward'][k].mean() for k in m],np.corrcoef(d['M1_reward'],d['p_loss'])[0,1],np.nanmean(d['M7_bytes_per_step']),np.nanmean(d['M4_switch_rate'])])
    a=np.array(rows); m=np.nanmean(a,0); print(f'{n:12s}{len(rows):3d} | '+' '.join(f'{v:.3f}' for v in m), '| sd skill %.3f sd conflict %.3f'%(np.nanstd(a[:,0],ddof=1),np.nanstd(a[:,4],ddof=1)))
```

**Script C** (`c.py`)

```python
from b import *
import glob,json
W=lambda x,y:stats.ttest_ind(x,y,equal_var=False).pvalue
E={n:ep(n) for n in ('v4','noCons4','v42','v42ref','noCons','v43','AQ','memComm','COPA')}
def cf(n,k=None): return np.array([np.nanmean(d['M3_conflict_rate'] if k is None else d['M3_conflict_rate'][d['delay']==k]) for s,d in sorted(E[n].items())])
print('1 conflict rate')
for a,b,l in (('noCons4','v4','v4 noCons vs v4 (12)'),('noCons','v42ref','v4.2 noCons vs v4.2 (6)'),('v42','v4','v4.2 vs v4 (12)')):
    x,y=cf(a),cf(b); print('%s: %.3f vs %.3f diff %+.3f ratio %.1f Welch p=%.1e ranges [%.3f,%.3f] [%.3f,%.3f]'%(l,x.mean(),y.mean(),x.mean()-y.mean(),x.mean()/y.mean(),W(x,y),x.min(),x.max(),y.min(),y.max()))
for k in (0,1,2):
    x,y=cf('v42',k),cf('v4',k); print('  delay %d: v4.2 vs v4: %.3f vs %.3f Welch p=%.1e'%(k,x.mean(),y.mean(),W(x,y)))
print('2 v4.3 - v4.2 reward by delay')
g=np.array([[E['v43'][s]['M1_reward'][E['v43'][s]['delay']==k].mean()-E['v42ref'][s]['M1_reward'][E['v42ref'][s]['delay']==k].mean() for k in (0,1,2)] for s in sorted(E['v43'])]); print(g.mean(0).round(1)); print(g.round(1))
print('  (gap at delay 0) - (mean gap at delays 1, 2) per seed',(g[:,0]-g[:,1:].mean(1)).round(1),'mean %.1f'%(g[:,0]-g[:,1:].mean(1)).mean(),'paired p=%.2f'%stats.ttest_1samp(g[:,0]-g[:,1:].mean(1),0).pvalue)
print('3 all arms against the 6-seed reference')
arms=[k for k in P if k in 'flatCert int0 int2 int3 job0 job2 job3 K5 lmerge noCons noCtxQ noGRU noMap noMapMem noMem noPred pred0 pred2 pred3 vdn v43 v44_rule v44_learned'.split()]
L={n:load(n) for n in arms+['v42ref','v42','K0','memComm','v4','AQ']}
for lab,z in (('20 arms (no v4.4/vdn)',[a for a in arms if a not in('vdn','v44_rule','v44_learned')]),('19 arms (also no v4.3)',[a for a in arms if a not in('vdn','v43','v44_rule','v44_learned')])):
    q=np.concatenate([list(L[a].values()) for a in z]); f=np.array(list(L['v42'].values())); print('pooled %s: %d arms mean %.1f n=%d vs +v42A 12 seeds %.1f Welch p=%.2f'%(lab,len(z),q.mean(),len(q),f.mean(),W(q,f)))
f=[L['v42'][s] for s in sorted(L['v42'])]; print('reference seeds %.1f, later seeds %.1f'%(np.mean(f[:6]),np.mean(f[6:])))
R_=[];S_=[];pp={}
for a in arms:
    c=sorted(set(L[a])&set(L['v42ref'])); x=np.array([L[a][s] for s in c]); y=np.array([L['v42ref'][s] for s in c])
    R_.append(np.corrcoef(x,y)[0,1]); S_.append((x-y).std(ddof=1)/np.sqrt(x.var(ddof=1)+y.var(ddof=1))); pp[a]=stats.ttest_rel(x,y).pvalue
print('%d arms: mean r %.2f median %.2f; negative in %d; mean sd(paired)/sd(unpaired) %.2f'%(len(arms),np.mean(R_),np.median(R_),sum(np.array(R_)<0),np.mean(S_)))
o=sorted(pp,key=pp.get); h=0
for i,a in enumerate(o):
    h=max(h,min(1,(len(o)-i)*pp[a]))
    if i<6: print('  Holm',a,'p=%.4f holm=%.4f'%(pp[a],h))
print('4 baselines')
for a,b in (('K0','memComm'),('noCons','memComm'),('v42','memComm')):
    c=sorted(set(L[a])&set(L[b])); x=np.array([L[a][s] for s in c]); y=np.array([L[b][s] for s in c]); print('%s-%s n=%d %.1f vs %.1f %+.1f paired p=%.4f Welch p=%.4f; against all 12 seeds: %+.1f Welch p=%.4f'%(a,b,len(c),x.mean(),y.mean(),(x-y).mean(),stats.ttest_rel(x,y).pvalue,W(x,y),x.mean()-np.mean(list(L[b].values())),W(x,list(L[b].values()))))
print('5 radio, net of A-QMIX on the same seed and episodes')
for n in ('v4','v42','memComm','COPA','v42ref','v43'):
    u=[];v=[]
    for s in sorted(set(E[n])&set(E['AQ'])):
        d,q=E[n][s],E['AQ'][s]; z=d['M1_reward']-q['M1_reward']; u.append(z[d['delay']==0].mean()-z[d['delay']==2].mean()); v.append(z[d['p_loss']<.1].mean()-z[d['p_loss']>.2].mean())
    print('%s reward(delay0)-reward(delay2) net %+.2f (p=%.2f); loss<0.1 minus loss>0.2 %+.2f (p=%.2f)'%(n,np.mean(u),stats.ttest_1samp(u,0).pvalue,np.mean(v),stats.ttest_1samp(v,0).pvalue))
d=E['v4'][1001]; print('delay',np.unique(d['delay'],return_counts=True),'p_loss %.2f..%.2f'%(d['p_loss'].min(),d['p_loss'].max()))
print('6 step of the best checkpoint')
for n in ('v42','v4','memComm','COPA','AQ'):
    t=[json.load(open(f)) for f in sorted(glob.glob(R+P[n]+'/seed*/best_val.json'))]; k=[z.get('step',z.get('env_step',z.get('t'))) for z in t]; print(n,len(k),'last 0.5M of 7.5M:',sum(q>=7.0e6 for q in k),'>7.0M:',sum(q>7.0e6 for q in k),sorted(k))
```

**Script E** (`e.py`)

```python
from st import *
import re,os
a,b=load('v42'),load('v4'); s=sorted(a); d=np.array([a[k]-b[k] for k in s])
for lab,x in (('first 6 seeds',d[:6]),('added 6 seeds',d[6:]),('all 12',d)): print(lab,round(x.mean(),1),'paired p',round(stats.ttest_1samp(x,0).pvalue,3))
x=np.array([a[k] for k in s[6:]]);y=np.array([b[k] for k in s[6:]]); print('added 6 Welch p',round(stats.ttest_ind(x,y,equal_var=False).pvalue,3))
# S5 use count
runs=set();n=0;t=0
for f in glob.glob(R+'**/evals/S5_best_*/eval.json',recursive=True):
    m=re.search(r'data/([^/]+)/(?:dycon|copa|aqmix|aqmix_full)/seed(\d+)',f)
    if m: runs.add(m.group(1)); n+=1
print('distinct run tags evaluated on S5:',len(runs),' evaluations:',n); print(sorted(runs))
# trained on 3-5
import yaml,collections
c=collections.Counter()
for n_ in ('v4','v42','COPA','memComm','AQ'):
    for f in glob.glob(R+P[n_]+'/seed*/effective_config.yaml'):
        q=yaml.safe_load(open(f)); c[(n_,str(q['env'].get('n_t_train',q.get('n_t_train'))))]+=1
print(c)
# power of the 12-seed claims
import itertools
v=[0.023]; 
# K0 knockouts
```

**Script F** (`f.py`)

```python
from b import *
a,b=load('noCons4'),load('v4'); d1=np.array([b[s]-a[s] for s in sorted(a)])
a,b=load('noCons'),load('v42ref'); d2=np.array([b[s]-a[s] for s in sorted(a)])
for l,d in (('v4 (12)',d1),('v4.2 (6)',d2)):
    se=d.std(ddof=1)/len(d)**.5; q=stats.t.ppf(.975,len(d)-1); print(l,'consensus - noCons %+.1f CI [%.1f, %.1f]'%(d.mean(),d.mean()-q*se,d.mean()+q*se))
w=[len(d)/d.var(ddof=1) for d in (d1,d2)]; m=(w[0]*d1.mean()+w[1]*d2.mean())/sum(w); s=sum(w)**-.5; print('inverse-variance pooled %+.1f, normal 95%% CI [%.1f, %.1f]'%(m,m-1.96*s,m+1.96*s))
full=load('v42'); x=np.array(list(load('noCons').values())); y=np.array(list(full.values())); print('v4.2 noCons(6) vs +v42A(12) %+.1f Welch p=%.2f'%(x.mean()-y.mean(),stats.ttest_ind(x,y,equal_var=False).pvalue))
def sk(n): return {s:(d['M1_reward'].sum()-d['M2_delivered'].sum()-4*(d['M2_caught'].sum()-d['M2_breaches'].sum()))/(10*d['M2_collected'].sum()) for s,d in ep(n).items()}
K={n:sk(n) for n in ('v4','noCons4','v42','memComm','COPA','AQ')}
for p,q in (('v42','AQ'),('v4','AQ'),('v4','noCons4'),('memComm','AQ')):
    u,v=[np.array([K[z][s] for s in sorted(K[z])]) for z in (p,q)]; print(p,q,'skill %.3f vs %.3f Welch p=%.1e'%(u.mean(),v.mean(),stats.ttest_ind(u,v,equal_var=False).pvalue))
S5=json.load(open(R+'dycon/scenarios/S5.json')); sc=S5 if isinstance(S5,list) else S5.get('scenarios',S5)
print('scenario keys',list(sc[0])[:14])
key=[k for k in sc[0] if k.startswith('char') or k=='c'][0]; C=np.array([np.array(z[key])[:5,:3] for z in sc]); print('mean skill %.3f, mean best skill %.3f'%(C.mean(),C.max(-1).mean()))
pk=np.mean([d['M2_collected'].mean() for d in ep('v42').values()])
for n in ('memComm','COPA'): print('v4.2 pick-ups %.1f x 10 x (%s skill - own) = %+.1f reward'%(pk,n,pk*10*(np.mean(list(K[n].values()))-np.mean(list(K['v42'].values())))))
u=np.array([-3.2,-8.8,-3.4,-7.2,-8.2]);v=np.array([-10.5,-15.4,-21.6,-16.3,-31.0]); print('K0 drop v4 %.1f vs AQ_comm %.1f Welch p=%.3f; normal scores without radio: v4 %.1f, AQ_comm %.1f'%(u.mean(),v.mean(),stats.ttest_ind(u,v,equal_var=False).pvalue,142.5+u.mean(),123.8+v.mean()))
```

**Script G** (`g.py`)

```python
from st import *
P['AQF_mem']='ablations/A-QMIX/AQF_mem/data/tr_AQF_mem/dycon'; P['v4_5']='ablations/v4/_reference/data/tr_A_v4/dycon'
y=np.array(list(load('v42').values()))
for a in ('noMap','int0','int3','lmerge','v43','noCtxQ','vdn'):
    x=np.array(list(load(a).values())); print(f'{a} vs +v42A (12): {x.mean()-y.mean():+.1f} Welch p={stats.ttest_ind(x,y,equal_var=False).pvalue:.3f}')
m=load('AQF_mem'); q=load('v4_5'); x=np.array(list(m.values())); v=np.array(list(q.values()))
print('AQF_mem all seeds',{k:round(z,1) for k,z in m.items()},'mean %.1f vs v4 %.1f diff %+.1f Welch p=%.2f'%(x.mean(),v.mean(),x.mean()-v.mean(),stats.ttest_ind(x,v,equal_var=False).pvalue))
```

**Script L** (`lab.py`)

```python
import sys, collections
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,'/root/marl-copa')
from dycon42.install import install, intent_labels; install()
from dycon import paths; paths.setup()
from dycon.config import load_run_config
from dycon.env.dynamic_env import DynamicResourceEnv
from dycon.env.scenario import load_set
from dycon.env.vec_env import stack
from dycon.methods import build, dims_from_obs
from dycon.rollout import DyConPolicy
from dycon.strategy import isolated_rng
from dycon4 import tasks
torch.manual_seed(0); np.random.seed(0)
allc=collections.Counter(); ev=collections.Counter()
name=lambda l:'none' if l<0 else 'home' if l==0 else 'invader' if l==7 else 'resource'
for seed in (1001,1005,1009):
    ck=paths.find_run('tr_A_v42')/'dycon'/('seed%d'%seed)/'best_val'
    cfg=load_run_config(ck/'effective_config.yaml'); cfg.device='cpu'
    me=build(cfg,dims_from_obs(stack([DynamicResourceEnv(cfg).reset()]),cfg),train=False); me.load_for_eval(ck)
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:8]:
            env=DynamicResourceEnv(cfg); obs=env.reset(sc)
            pol=DyConPolicy(me.agent,cfg.obs.mode,torch.device('cpu'),cfg); pol.reset(stack([obs])); ph=None
            for t in range(cfg.env.max_steps):
                a,rec=pol.act(stack([obs]),0.0,cfg.consensus.T_r_end); obs,_,_,_=env.step(a[0])
                inp=tasks.local_inputs({k:torch.as_tensor(np.asarray(v)).float().unsqueeze(0) for k,v in stack([obs]).items() if k in('o','e','m')} if False else {k:torch.as_tensor(np.asarray(v)).float() for k,v in stack([obs]).items() if np.asarray(v).dtype!=object},'A',torch.as_tensor(stack([obs])['alive']).float())
                h=inp['hold'][0].argmax(-1).numpy(); lab=intent_labels(obs,float(cfg.v42.r_reach))
                al=np.asarray(obs['alive'])>0
                if t>=12: allc.update(name(l) for l in lab[al])
                if ph is not None:
                    for i in np.where(al)[0]:
                        if ph[i]==0 and h[i]>0: ev['pickup:'+name(lab[i])]+=1
                        if ph[i]>0 and h[i]==0: ev['delivery:'+name(lab[i])]+=1
                ph=h
tot=sum(allc.values()); print('label at any step >=12:',{k:round(v/tot,3) for k,v in allc.items()},'n',tot)
print('label at the step of the event:',dict(ev))
```

**Script D** (`d.py`, added by the checker for the comparison below)

```python
from st import *
L=lambda n:load(n)
a,b=load('v42'),load('v4'); s=sorted(a); x=np.array([a[k] for k in s]); y=np.array([b[k] for k in s])
print('corr(v4.2-v4, v4) %.2f; expected if independent %.2f'%(np.corrcoef(x-y,y)[0,1],-y.std(ddof=1)/np.hypot(x.std(ddof=1),y.std(ddof=1))))
V={n:{int(f.split('/seed')[-1][:4]):json.load(open(f))['score'] for f in glob.glob(R+P[n]+'/seed*/best_val.json')} for n in ('v42','v4','memComm')}
for p,q in (('v42','v4'),('v4','memComm')):
    u=np.array([V[p][k] for k in s]); w=np.array([V[q][k] for k in s]); print('Val',p,'-',q,'%.1f vs %.1f %+.1f paired p=%.3f'%(u.mean(),w.mean(),(u-w).mean(),stats.ttest_rel(u,w).pvalue))
n,m=load('noCons'),load('noMap'); k=sorted(n); u=np.array([n[i] for i in k]); w=np.array([m[i] for i in k]); print('noCons-noMap %+.1f paired p=%.3f'%((u-w).mean(),stats.ttest_rel(u,w).pvalue))
w=np.array([b[i] for i in k]); print('noCons - v4 same 6 seeds %+.1f paired p=%.2f'%((u-w).mean(),stats.ttest_rel(u,w).pvalue))
```

---

## Compared with the review of 2026-12-23

Written by the checker. "Old" means `_review/2026-12-23_strictness-3-top-journal.md`; numbers without "old" are those of this review. The numbers were computed again on 2026-12-27.

**The recommendation did not change: reject, then and now.** The report is now more open about two defects (skills, intent labels) and about the favourable reference seeds. It repaired none of them, and the finished ablation chain gave no evidence for the consensus.

**Answered.** No major concern of 2026-12-23 is fully resolved. Three are now largely admitted in the report, which is progress, but no new training or correction followed:
- **Old M2 (own skills do not reach the own decision).** Now open problem 30, Part 7.3.8 and a limit of the ablation chain (Report:4005, 4211-4246, 3794-3795). The fix is "proposed, not scheduled" (Report:4244). What remains is M3.
- **Old M4 (intent labels miss the pick-ups).** Now open problem 31 (Report:4006). Report:1923 and Report:3714 still draw the old conclusions. What remains is M6.
- **Old M6 (favourable reference seeds).** Now a stated limit of the chain, with a comparison against the 12-seed mean (Report:3790-3791). This comparison is missing for `noMap`, `int0` and `int3`. The report still sets 6 seeds of `noCons` against 12 seeds of v4 (Report:3570 and 4022, "+18.6"), against its own rule (Report:2609-2610); on the same 6 seeds the difference is +9.4, p = 0.12 (Script D). What remains is M5.

**Partly answered.**
- **Old M1 (consensus has no measurable training effect; agreement was measured but not used).** The conflict rate is now in Table T6.15 for the ten chain arms and problem 29 is "partly answered" (Report:4004). `noCons` is missing there, and the reward effect is unchanged: +4.1, interval [−6.7, 14.9] for v4 (Script F). New evidence: v4.3 reaches almost full agreement without delay (conflict 0.006) and does not gain on v4.2 there (Script C). What remains is M1.
- **Old M3 (v4.2 agrees less than v4).** The values 0.262 and 0.127 are now in T6.15. The sentence on "exact agreement" is still in Report:1852-1853. What remains is M2.

**Remaining without a visible change.**
- **Old M5 (v4.2 against v4 is only suggestive).** The numbers are the same: paired p = 0.023, Welch p = 0.054 (Script A). The statement that the gain comes from avoiding v4's bad seeds is still in Report:2635, 2961 and 4018. The correlation behind it (−0.75) is what two independent runs would give (−0.82, Script D). This review does not repeat that point, but it still holds. The rest is in M4 and M5.
- **Old M7 (the explicit job layer is called essential).** Report:897 still has the class REQUISITE and Report:3903 still says "clearly matters". Not repeated here as a concern of its own.
- **Old M8 (the runs of Mag1, the best method in that table after COPA at 0.1 L, were deleted).** `archive/MOVES.tsv:466-467` still lists them as DELETED. Not repeated here.
- **Old M9 (no related work, no standard allocation method).** The search of M8 for references still finds none. What remains is M8.
- **Old M10 (one task, missing test sets).** There is still no evaluation on the sets with joining and leaving robots, and A-QMIX + map + radio and v4 `noCons` still have S5 only (`ls <run>/dycon/seed*/evals`). On the validation set v4 is still not above A-QMIX + map + radio (112.7 against 114.4, p = 0.694, Script D). What remains is M9. The wrong sentence on team size (old m3) is also still there (Report:2755, 2790).

**New in this review.**
- The interim look after 6 seeds, and S5 as the set on which methods are chosen, are now a major concern (M4). The second half was old m7.
- The missing controls for the hand-written target rule are now a major concern of their own (M7). Old M9 and old question 8 only touched this.
- Differences in radio quality inside S5 do not measurably change DyCon's reward (M9, Script C).
- The job target that trains v4.2's claims is itself blind to skill (M3). Old M2 mentioned this in half a sentence.
- With 23 instead of 13 arms, the pairing still shows no shared seed effect (mean r = 0.07), and only `vdn` and the two v4.4 arms stay significant after a Holm correction (M5, Script C).

---

## Verification

A separate checker (an automated agent that did not write the review) went through every claim on 2026-12-27. It opened every cited line, ran all scripts on the CPU from the text of this file, and read the 23 paired p-values from the result files.

**Count.** 31 claims were checked: the scope line, the summary paragraph, 3 reasons for the recommendation, 5 strengths, 9 major concerns, 4 minor concerns and 8 entries on missing evidence. 14 stayed as they were, 17 were corrected, and no claim was dropped as a whole.
Four statements inside claims were dropped (below).

**Corrected.**
- Script C: the script printed in the appendix was not the one whose output the review quotes, and it printed nothing when run as described. The checker wrote a new Script C that computes every quoted number. All numbers came out the same.
- Script L: it had no random seed, so its counts changed from run to run (514 of 523 in the review, 524 of 530 in the first repetition). It now sets a seed, and the numbers in M6 are those of the seeded run. The conclusion is the same.
- Reason 3: "comes from an adaptive search" became "was found in an adaptive search and has no independent confirmation". The gain over the baseline is now limited to v4.2, because v4's gain is not established (p = 0.077).
- S2: wrong line range for the table.
- M1: "worth nothing" became "no measurable effect", because the interval for v4 reaches +14.9. "Almost none with delay" was wrong: v4.3 has a conflict rate of 0.39 there. The test-time effect of averaging (−2.54, p = 0.0026) and the admission in Report:4089-4090 were missing. Report:4004 speaks only of job conflicts, not of all three measures.
- M2: only one of the two stated reasons is contradicted. The admission "is now in doubt" (Report:2643-2644) was missing. Delay explains a part of the difference.
- M3: the admissions in Report:1200-1202 and 3794-3795, the row of v4 in the table of 7.3.8, and the report's reason for expecting a small gain were missing. "Cannot show value" was too strong.
- M4: "a product of adaptive search" and "not replicated" said more than the proof. The points in favour of v4.2 were added, and it is now said that the 83 tags include baselines and repeated tags.
- M5: "a pairing that does not exist" became "no support". The admissions in Report:2982-2983, 3789 and 3950-3951 were missing. v4.4 also stays significant.
- M6: the title said that the ablation arms do not test the loss as if this were new; the report says so in problem 31.
- M7: "it is not communication or claims" and "it is the target" became weaker, since the first comparison is not significant and `noplanQ` changes several things. The admissions of the report were added.
- M8: the quoted sentence is about the first version of v4.2, with latent jobs. One of the two cited papers is about recursive reasoning, not intention sharing.
- M9: the title and the text now speak of the radio range inside S5 only, and the tests at 90 % loss and with no messages are named.
- m1 and m2: the report's own cautions were added.
- Missing evidence: items 1, 4, 5 and 7 are open work in the report itself; this is now said. Question 2 now gives the ratio without delay (1.6).

**Dropped.**
- M7: "an exact model of the invader's motion" as something that no baseline has. The baseline's map uses the same rule (`dycon4/aqmix_comm.py:123` calls `tasks.observe`, which calls `advance_invader`).
- M1: the statement that the motivation in Part 1.3 is about agreement. No proof was given.
- M6: the request to mark the three λ_int arms as invalid. Problem 31 already carries this warning.
- M9: the statement that the claimed regime includes "several tasks". No line of the report was cited for it.

**Effect on the recommendation.** It stays "reject". The points that decided it (M1, M2, M3, M4, M7 and M8) hold with the narrower wording. M3 and M6 weigh less as criticism of the report, because it now admits most of them, but the methods themselves are unchanged.
