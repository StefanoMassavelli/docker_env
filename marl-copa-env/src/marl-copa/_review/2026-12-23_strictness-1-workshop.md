# Review of DyCon v4 and v4.2, strictness 1 of 3 (workshop)

**Date:** 2026-12-23. **Git commit:** `ebde3ad`, plus the uncommitted edits of the working tree on that day (among them `docs/TECHNICAL_REPORT.md`, which I read in its edited form).

**What was reviewed.** `docs/TECHNICAL_REPORT.md` Parts 1-7 (mainly Parts 1, 3-7), `docs/ABLATION_PLAN_LEARNING_LAYERS.md` (parts), the READMEs of `dycon4/`, `dycon42/`, `ablations/v4/`, `ablations/v4.2/` and `results/`, the agent code of v4 and v4.2, and the stored S5 results. S5 is the main test set: 5 robots with unseen skills, 1000 episodes per seed. v4.3 and v4.4 are context only.

**Standard applied.** I ask three questions. Is the idea clear and interesting? Do the main claims have basic support? Can a reader follow the text? Small samples and open questions are accepted if they are stated honestly. I report what would confuse or mislead a reader, and I propose concrete fixes. I did not require more seeds, more tasks or finished ablations.

**How to read the proofs.** "Report" means `docs/TECHNICAL_REPORT.md`. "Script A" and "Script B" are printed in full at the end; they use only stored results and stored checkpoints, on the CPU. Intervals in square brackets are 95 % confidence intervals. "Paired" means a paired t-test over the seeds that both runs share. "n.s." means not significant (p of 0.05 or more).

---

## 1. Summary and recommendation

**Summary.** A team of robots collects coloured resources and stops an invader. Each robot sees little and has an unreliable radio. DyCon gives every robot a rule-based map, shared by radio, and a plan over five named jobs. A fixed rule turns the plan into one target per robot. In v4 the robots average their plan copies. In v4.2 they exchange job claims and keep the most certain one, and the value network also reads the teammates' claims. On 12 seeds v4 beats plain A-QMIX (134.1 against 113.0) and v4.2 beats v4 (144.6 against 134.1, paired p = 0.023, Welch p = 0.054; the report rightly calls this "suggestive", Report:2927). COPA, which has an all-seeing coach, stays ahead (164.9). Removing the agreement step costs nothing measurable in either version. Removing map sharing from v4.2 may cost reward (−12.6 on 6 seeds, paired p = 0.077).

**Recommendation: minor revision.** Three reasons decided it:
1. The question is interesting, and the report answers it honestly, including the negative answer about consensus.
2. The basic comparison holds. The best version, v4.2, is clearly above a baseline that has the same information (+19.3, Script A).
3. The description of v4.2 needs one important correction before publication: a v4.2 robot does not use its own colour skills when it chooses its job or its action, so its plan does not match robots to colours (M1). The text also needs a clear main message and a short, current version (M3).

---

## 2. Strengths

**S1. The report states its negative result openly.** It does not hide that the consensus, which gives the method its name, adds little reward.
- Proof: Report:235, "**The agreement itself is worth little in reward.**"; Report:668, "**The consensus is not where the reward is.**"
- Why it matters: a reader can trust the positive claims more, and the negative result is itself useful to a workshop.

**S2. v4.2 beats a baseline that carries the same kind of information.** This baseline, `+AQMIX_memComm`, is A-QMIX with memory, the map and the radio, but with no plan.
- Proof: Script A prints `v42 - memComm n=12 +19.3 [12.4, 26.3] paired p=0.0001`. The means are in `results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`, "All seeds": 144.6 and 125.3.
- Why it matters: this is the strongest support for the job layer as a whole. I found no place in Parts 1-7 that states this difference or its p-value. The authors should add it.

**S3. The gain of v4.2 over v4 also appears on the later seeds.** The first six seeds (1001-1011) gave +7.5. The six seeds trained later (1013-1023) gave a gain of the same sign and a larger size.
- Proof: Script A prints `v42-v4, 1013-1023 n=6 +13.6 [-2.1, 29.3] paired p=0.0758`; the first six are in `ablations/v4.2/_reference/data/v42_vs_v4_paired.txt` (+7.5, p = 0.230).
- Why it matters: neither half is significant alone, but the agreement of the two halves makes a lucky first batch less likely.

**S4. The ablations separate the parts of the method well.** `noCons` removes the received claims and keeps the maps. `noMap` removes map sharing and keeps the claims.
- Proof: Report:3519, "`noCons` and `noMap` each cut one of the two."; the switches are in the code at `dycon42/agent.py:261` (`if not self.exchange_claims:`) and `:279` (`if self.share_map:`).
- Why it matters: the two arms together ask which channel carries the useful information, which is a clean and general question.

**S5. The statistics are reported with care for a project of this size.** The all-seeds table is declared the main result, the report explains how to read a non-significant p-value, and the nine loss-weight arms are corrected for multiple tests.
- Proof: Report:2415, "**The all-seeds table is the main result**"; Report:2410, "A p-value ≥ 0.05 means the seeds cannot separate the two runs, not that they are equal."; Report:3673-3674, "paired p after a Holm correction over the nine arms".
- Limit: the text does not always follow its own rule. Report:3260 says "`auxQ` equals `noplanQ` (+2.8, p = 0.767)", and Report:2928 says "v4.2 equals v4 at radius 0.2 L" for p = 0.853.
- Why it matters: a reader can judge the strength of most claims. The paired tests of Script A for `noCons` and `noMap` match the stored files `ablations/v4.2/{noCons,noMap}/data/v42_*_paired.txt`.

**S6. The evaluation is easy to check.** All methods play the same stored episodes, and results are kept per seed and per episode.
- Proof: Report:1243-1244, "**Every method, seed and ablation therefore plays exactly the same episodes**"; Script A rebuilds the main numbers from `eval.json` and `episodes.csv` alone.
- Why it matters: most of the checks in this review needed no new training.

---

## 3. Major concerns

**M1. A v4.2 robot does not use its own colour skills when it decides, and the text gives the opposite impression.** Colour skill decides the value of a pick-up, so "who should harvest which colour" is presented as a plan decision. In v4.2 the robot's own proposal, its response and its value network all lack this input. The robot only sends its skills to its teammates. v4.2 also picks colours at chance level; the missing input is a likely reason, but not a proven one, because v4 reads the skills in its scorer and is also close to chance.
- Proof (text): Report:824 lists the choice for "v4, v4.2, v4.3" and says "$c$ enters the plan only (scorer, keys, messages)" and that this "makes 'who should harvest which colour' a plan decision". But the scorer and the attention keys are v4 modules, and Report:1904-1905 says that v4.2 "builds but never calls" them. Of the three routes named in Report:824, only the messages remain in v4.2.
- Proof (code): `dycon42/agent.py:191` gives the encoder `torch.zeros_like(c)`. The own proposal at `:217` reads only `[e, h_prev, z_prev]`. The response at `:375-377` adds the candidate targets, the context and the held claim, but no skills. The Q-head at `:325` reads only `[h, z, tau, ctx_a]`. Apart from a diagnostic colour head that does not influence acting, skills enter only at `:164`, in the prediction about a *teammate* (`st['cc']`). That prediction is trained towards the teammate's value target (`:406-410`), which comes from the same Q-head without skills.
- Proof (trained policy): Script B rotates the three colour skills of one robot and replays the same observations. Without radio, v4.2 does not react at all: `max|dQ| 0.000000`, own job changed 0.0 % (seeds 1001 and 1013). With radio the own job changes in 2.1 % and 1.6 % of steps. For comparison, on seed 1001 the own job of v4 changes in 34.6 % of steps, and the greedy action of `memComm` changes in 34.8 %. The greedy action itself changes in 3.1 % (v4.2), 6.9 % (v4) and 34.8 % (`memComm`) of steps, so v4 also makes little use of the skills in its actions.
- Proof (result): Script A gives the mean skill of the picked colour. Chance is 0.5. v4.2 has 0.497 ± 0.001 over 12 seeds, v4 has 0.504, plain A-QMIX 0.563, `memComm` 0.590 and COPA 0.645.
- What the report already admits: Report:1197-1199 says that v4 and v4.2 "pick at exactly that level", and Report:824 says that the choice was not ablated. Report:1865 lists the inputs of the own proposal correctly, without skills. The report does not draw the consequence and does not connect it to the chance-level result. It explains COPA's advantage by the coach's global view (Report:2565-2566). This explanation is incomplete, because `memComm` has only v4's local information and still reaches 0.590.
- Why it matters: the reader believes that the plan assigns robots by skill, but in v4.2 the skills of a robot can influence its job only through a teammate's prediction, and in the two seeds tested that has almost no effect. This changes the meaning of "task allocation" in the paper. It may also explain part of the gap to COPA.
- What would resolve it: correct row O4 and state the limitation in Parts 1 and 4.5. Then add the own skills to $\pi_{self}$ and to the Q-head in one new arm; `v4.c_in_encoder: true` already exists as a switch. The gain is uncertain, because the more selective baselines also collect fewer resources (17.0 for `memComm` against 22.1).

**M2. The stored evaluations do not show the better agreement that is given as a reason for v4.2, and the report overlooks these data.** One of the two design reasons for v4.2 is exact agreement within the hops covered. In the stored evaluations v4.2's robots disagree more often than v4's. Agreement is almost exact only with 5 rounds and no message delay.
- Proof (claims): Report:1849-1850, "max fusion gives exact agreement per agent within the hops covered, where averaging gives only approximate agreement"; Report:4018-4019, "fewer conflicting targets, fewer job switches, a lower `cons_disagree`. No arm has recorded these".
- Proof (data): job switches and a measure of table disagreement were in fact recorded; Parts 1-7 never mention these columns. (`cons_disagree` itself, and conflicts between decoded *targets*, were not recorded for these arms.) Every S5 `episodes.csv` of the DyCon runs has the columns `M3_conflict_rate`, `M4_switch_rate` and `M5_disagreement`. M3 is the share of cases in which two connected robots hold a different job for the same robot (`dycon/metrics.py:78-93`). Script A gives:

| Run | All episodes | Delay 0 | Delay 1 | Delay 2 | S5 reward |
|---|---|---|---|---|---|
| v4 | 0.119 | 0.074 | 0.121 | 0.161 | 134.1 (12 seeds) |
| v4.2 | 0.258 | 0.122 | 0.297 | 0.351 | 144.6 (12 seeds) |
| v4.2, 5 rounds (`K5`) | 0.198 | 0.009 | 0.248 | 0.334 | 150.4 (6 seeds) |
| v4.2 without claims (`noCons`) | 0.478 | 0.476 | 0.479 | 0.478 | 152.6 (6 seeds) |

- What the report already admits: Report:1932-1933 says that "nothing guarantees that two neighbours end a step with the same table". Part 4.5 gives no size for the effect and does not name message delay as a cause. For v4.3 the report does name it: Report:4158 says "Delayed episodes reduce the rounds to almost nothing", as "a reading of the code, not measured". One caution applies to my table: v4 stores plan probabilities and v4.2 stores discrete claims, so the comparison between v4 and v4.2 is less clean than the comparison inside v4.2.
- Why it matters: a reader will believe that v4.2 agrees better than v4 in practice. At the same time these data *help* the authors. They show that `noCons` really did reduce agreement (conflict rate 0.262 to 0.478 on the same six seeds) while no loss of reward was detected (+1.9 [-10.0, 13.8]). This makes the negative result easier to interpret.
- What would resolve it: add this table to Part 6.10, correct the two sentences, and say that agreement is close to exact only with zero delay and 5 rounds (0.009; with the standard 3 rounds it is 0.122).

**M3. The main message is hard to find, and the current text is hard to follow.** The method is introduced as consensus, the evidence points to shared maps and fixed targets, and the status of many results changes from page to page.
- Proof (message): the report title is "DyCon vs COPA vs A-QMIX: technical report", and Report:340 says "DyCon replaces the coach with an agreement among the robots". Report:670 then says that the agreement step adds "a few points at most, and in v4.2 nothing measurable".
- Proof (size): `awk 'NR<4416' docs/TECHNICAL_REPORT.md | wc -w` prints 63238 words for the contents, the preface and Parts 1-7. The same text piped to `grep -c "20:12"` prints 27, the number of lines that carry one particular time-stamped update.
- Proof (old statements): Report:1955 says that `noMap` is "**training now**", and the same entry later gives its result. Report:3723 says that v4.2 on S3, S4, S5_inv2 and S5_inv3 is "not started", but Report:2742-2763 gives those results. Report:4098 says that the skill decomposition "has not been redone for v4 or v4.2 on 12 seeds", but Report:1187-1192 contains it (12-seed runs with two seeds removed).
- What the report already admits: the summary points in Part 1 state the message about consensus clearly (Report:235 and 668), and Report:210-212 warns that some passages still say "training" or "queued" and names the parts that hold the results. The title, the introduction of the method and the old status lines remain a problem.
- Why it matters: a workshop reader will expect a consensus method that works because of consensus, and will be confused by the results.
- What would resolve it: write a separate paper of 6 to 8 pages with one message. One candidate is "When robots share maps, predicting teammates can replace agreeing with them" (the reading of Report:671), but only if the coming arm `noPred` supports it, because no finished arm removes the predictions. Keep the report as a supplement, and replace old status lines instead of adding updates below them.

---

## 4. Minor concerns

**m1. The report contradicts itself about the training team size.**
- Proof: Report:2737 says "The models are always **trained with 5-agent teams**", and Report:2772 says "none was trained with 3 or 4 agents". Report:1251 says training uses $n \sim U\{3,4,5\}$, and `dycon/config/dycon.yaml:240` confirms it: `train_scenarios: {start_n: [3, 4, 5], ...}`.
- Why it matters: S3 and S4 are presented as generalisation to unseen team sizes. They are not. They test unseen robots in team sizes that were seen in training.
- What would resolve it: correct both sentences and rename the test "smaller teams, unseen robots".

**m2. The comparison "map against claims" is made indirectly, although a direct test is available.** The report compares each arm with v4.2 and then compares the two outcomes in words.
- Proof: Report:3991-3992, "It lost (−12.6, lower on 5 of 6 seeds) while noCons lost nothing, so the result points to the first branch above". Script A gives the direct difference: `noMap - noCons n=6 -14.5 [-25.0, -4.1] paired p=0.0159`.
- What the report already admits: it calls the map result "suggestive, not established" (Report:3572) and asks for 12 seeds. I agree. The direct test was chosen after the results were known, so it is also only suggestive.
- Why it matters: "one arm is significant and the other is not" does not show that the two arms differ. The direct test supports the authors' reading better than the argument they use.
- What would resolve it: report the direct difference with its interval, and mark it as an unplanned test.

**m3. The v4 README shows the trimmed results first, while the report calls the untrimmed results the main ones.** "Trimmed" means that the two seeds farthest from the median were removed.
- Proof: the first table of `dycon4/README.md` gives `+v4A_noCons` as "126.2 ± 7.6 | −12.1 (0.017)" (line 43). Line 49 below it says "Outliers removed". Report:2577 calls the same trimmed result "an artefact of the outlier rule".
- What the authors already admit: line 50 of the README gives the untrimmed value (−4.1, p = 0.453) and says that the lead over this arm "is significant only with outliers removed". Only the order of presentation remains a problem.
- Why it matters: a reader who looks only at the README table can conclude that consensus helps v4 significantly.
- What would resolve it: put the all-seeds table first and move the trimmed one below it.

**m4. Parts 1-7 have no related work.**
- Proof: `awk 'NR<4416' docs/TECHNICAL_REPORT.md | grep -n -i -E "auction|CBBA|CommNet|TarMAC|literature|prior work"` prints nothing. The closest known method is cited for an abandoned design (`docs/UMBRA_IMPLEMENTATION.md:329`, "CBBA (Choi, Brunet & How 2009)") and named once, without a citation, in `dycon4/README.md:74` ("CBBA-style lists of task #k").
- Why it matters: v4.2 passes bids and keeps the highest one. A robotics reader will at once think of consensus-based auctions, and an MARL reader of learned communication.
- What would resolve it: add half a page that places DyCon next to CBBA (H.-L. Choi, L. Brunet, J. P. How, "Consensus-Based Decentralized Auctions for Robust Task Allocation", 2009) and next to learned communication methods, and that says what is new.

**m5. The claim about radio robustness has no test, although the numbers for one are stored.**
- Proof: Report:644-645, "no p-value has been computed for the difference between the two arms' drops". From the per-seed values in `ablations/A-QMIX/_tables/data/fair_robustness_S5.txt`, column K0, Script A gives `K=0 drop, v4 - AQ_comm: +12.8, Welch p=0.018, paired p=0.017` (5 seeds each).
- What the report already admits: it calls the claim "likely; not tested, not separated from the map" (Report:663).
- Why it matters: this is described as "the clearest advantage of the plan layer in the files" (Report:644), and it can be supported at no cost.
- What would resolve it: add the test. Keep the caution that a held map may explain the effect. Run the same evaluation for v4.2, which needs no training.

**m6. The same evidence about the plan input is graded "strong" in one table and "supported" in another.** The claim is that the agents must see the decoded targets while they learn. It rests on two arms, `noplanQ` and `auxQ`, which change several things together.
- Proof (grades): Report:3822 rates the evidence "strong (p = 0.021, 0.001)", and Report:661 rates it "supported". By the report's own rule (Report:2407-2408) p = 0.021 is only "suggestive".
- Proof (several changes): Report:3220 shows that `noplanQ` removes the job and target inputs, changes the GRU input, moves the map into the encoder as tokens, puts the skills into the encoder and switches $L_{job}$ off. `dycon4/agent_noplan.py`, in its opening comment, adds that received map facts "reach the action one step later". The arm also behaves differently: mean picked skill 0.600 and 15.5 resources, against 0.504 and 20.5 for v4 (Script A).
- What the report already admits: Report:3225 says that `noplanQ` tests "v4 without a working plan", Report:3264 calls the scaffold reading "an interpretation; no arm tests it directly", and Report:668-669 already gives part of the credit to "named jobs plus fixed decoding".
- Why it matters: the fixed decoding rule contains task knowledge (matching to the nearest resource, position of the invader one step ahead; Report:896), so a reader should know that these arms do not separate the plan from the rule.
- What would resolve it: use one grade, "supported, several changes at once". One control would separate the two: `+AQMIX_memComm` plus the target of a simple fixed rule, for example the nearest known resource, with no plan and no job loss.

---

## 5. Missing evidence

None of these points counts as a fault.
- **Still training or queued:** v4.3 (started on 2026-12-23; its log `ablations/v4.3/_reference/data/chain_v43.log` shows that it has only begun, 1.9 % of the steps at the time of the check), v4.4 in two arms, and seven v4.2 arms: `noGRU`, `noMapMem`, `noMem`, `noPred`, `flatCert`, `noCtxQ` and `vdn` (Report:3831 and 3744-3753). `noPred` and `noCtxQ` matter most for this paper, because they test whether *predicting* teammates is what helps v4.2.
- **`noMap` on 12 seeds.** The authors already ask for it (Report:3884).
- **Evaluations that need no training:** v4.2 under radio loss and with inputs removed at test time (Report:3722), and v4 and v4.2 on teams that change during the episode (Report:2794-2795).
- **An arm in which v4.2 sees its own skills** (M1), and **a baseline with a fixed-rule target and no plan** (m6). Neither is in the planned chain.

## 6. Questions to the authors

1. Did you intend that a v4.2 robot does not use its own colour skills in its own decisions? If yes, what is the reason, now that the v4 scorer, which did read them, is no longer used?
2. v4 can read the skills through its scorer, but it still picks at chance level (0.504). Could the reason be the job loss, whose value target comes from a Q-head without skills?
3. With 5 rounds and no delay the claim tables agree almost completely (conflict rate 0.009), but the S5 reward over all episodes shows no measurable change (−0.3, p = 0.949, `ablations/v4.2/K5/data/v42_K5_paired.txt`). Do you see any setting of this task in which agreement should pay?
4. Why does `noMap` have the lowest conflict rate of the v4.2 arms I checked (0.039) and also a low reward? Do robots without a shared map mostly claim "scout"?
5. If you could keep only one claim for a workshop paper, would it be about consensus, about shared maps, or about named jobs with fixed targets?

---

## Appendix: scripts used for the proofs

Copy a script into the container and run it from `/root/marl-copa`. Script A takes a few seconds. Script B took about 5 seconds per call here.

```
docker cp A.py copa_lab_rtx50:/tmp/A.py        # the same for B.py
docker exec copa_lab_rtx50 bash -c 'cd /root/marl-copa && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python3 -B /tmp/A.py'
docker exec copa_lab_rtx50 bash -c 'cd /root/marl-copa && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 nice -n 10 python3 -B /tmp/B.py v42 1001'
```

The mean skill of the picked colour is computed from the reward rule (Report:1181-1182): (reward − deliveries − 4 × (caught − breaches)) / (10 × collected).

**Script A (statistics)**

```python
import csv, glob, json, math
import numpy as np
from scipy import stats
A, B = 'results/2026-12-06_seeds12/data/', 'ablations/v4.2/'
P = {'v42': 'results/2026-12-16_v42-seeds12/data/+v42A', 'v4': 'results/2026-12-04_seeds12/data/+v4A_std',
     'v4_noCons': 'ablations/v4/noCons_12seeds/data/+v4A_noCons', 'COPA': A + '+COPA_std', 'AQMIX': A + '+AQMIX_std',
     'memComm': A + '+AQMIX_memComm', 'noCons': B + 'noCons/data/tr_A_v42_noCons', 'noMap': B + 'noMap/data/tr_A_v42_noMap',
     'K5': B + 'K5/data/tr_A_v42_K5', 'noplanQ': 'ablations/v4/noplanQ/data/tr_A_v4_noplanQ'}
files = {t: {int(f.split('seed')[-1].split('/')[0]): f for f in sorted(glob.glob(p + '/*/seed*/evals/S5_best_*/eval.json'))}
         for t, p in P.items()}
def m(t, k): return {s: json.load(open(f))['metrics'][k]['mean'] for s, f in files[t].items()}
def paired(a, b, name):
    s = sorted(set(a) & set(b)); d = np.array([a[i] - b[i] for i in s]); n = len(s)
    h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
    print('%-18s n=%d %+.1f [%.1f, %.1f] paired p=%.4f' % (name, n, d.mean(), d.mean() - h, d.mean() + h,
          stats.ttest_rel([a[i] for i in s], [b[i] for i in s]).pvalue))
R = {t: m(t, 'reward') for t in P}
for a, b in (('v42', 'v4'), ('v42', 'memComm'), ('noCons', 'v42'), ('noMap', 'v42'), ('noMap', 'noCons'), ('v4_noCons', 'memComm')):
    paired(R[a], R[b], a + ' - ' + b)
late = lambda d: {s: v for s, v in d.items() if s > 1011}
paired(late(R['v42']), late(R['v4']), 'v42-v4, 1013-1023')
print('run        skill/pick-up   collected  conflict rate: all  delay0 delay1 delay2')
for t in P:
    c, d, g, x = (m(t, k) for k in ('resources_collected', 'deliveries', 'defenses_succeeded', 'defenses_failed'))
    sk = [(R[t][s] - d[s] - 4 * (g[s] - x[s])) / c[s] / 10 for s in c]
    z = {k: [] for k in ('all', 0, 1, 2)}
    for f in files[t].values():
        rows = list(csv.DictReader(open(f.replace('eval.json', 'episodes.csv'))))
        for k in z:
            v = [float(r.get('M3_conflict_rate') or 'nan') for r in rows if k == 'all' or int(float(r['delay'])) == k]
            z[k].append(np.nanmean(v) if np.isfinite(v).any() else np.nan)
    print('%-10s %.3f +- %.3f   %.1f      ' % (t, np.mean(sk), np.std(sk, ddof=1), np.mean(list(c.values()))),
          '  '.join('%.3f' % np.mean(z[k]) for k in z))
v4, aq = [-3.2, -8.8, -3.4, -7.2, -8.2], [-10.5, -15.4, -21.6, -16.3, -31.0]   # fair_robustness_S5.txt, column K0
print('K=0 drop, v4 - AQ_comm: %+.1f, Welch p=%.3f, paired p=%.3f' % (np.mean(v4) - np.mean(aq),
      stats.ttest_ind(v4, aq, equal_var=False).pvalue, stats.ttest_rel(v4, aq).pvalue))
```

Output:

```
v42 - v4           n=12 +10.6 [1.7, 19.4] paired p=0.0234
v42 - memComm      n=12 +19.3 [12.4, 26.3] paired p=0.0001
noCons - v42       n=6 +1.9 [-10.0, 13.8] paired p=0.6980
noMap - v42        n=6 -12.6 [-27.3, 2.0] paired p=0.0773
noMap - noCons     n=6 -14.5 [-25.0, -4.1] paired p=0.0159
v4_noCons - memComm n=12 +4.7 [-4.8, 14.2] paired p=0.3005
v42-v4, 1013-1023  n=6 +13.6 [-2.1, 29.3] paired p=0.0758
run        skill/pick-up   collected  conflict rate: all  delay0 delay1 delay2
v42        0.497 +- 0.001   22.1       0.258  0.122  0.297  0.351
v4         0.504 +- 0.005   20.5       0.119  0.074  0.121  0.161
v4_noCons  0.525 +- 0.020   19.6       0.425  0.408  0.425  0.442
COPA       0.645 +- 0.023   19.9       nan  nan  nan  nan
AQMIX      0.563 +- 0.028   16.0       nan  nan  nan  nan
memComm    0.590 +- 0.017   17.0       nan  nan  nan  nan
noCons     0.498 +- 0.001   23.0       0.478  0.476  0.479  0.478
noMap      0.497 +- 0.002   21.1       0.039  0.009  0.038  0.069
K5         0.497 +- 0.002   22.5       0.198  0.009  0.248  0.334
noplanQ    0.600 +- 0.027   15.5       0.000  0.000  0.000  0.000
K=0 drop, v4 - AQ_comm: +12.8, Welch p=0.018, paired p=0.017
```

**Script B (does a robot react to its own colour skills?)**

```python
import sys, torch
from pathlib import Path
kind, seed = sys.argv[1], sys.argv[2]
torch.set_num_threads(2)
P = {'v42': 'results/2026-12-16_v42-seeds12/data/+v42A', 'v4': 'results/2026-12-04_seeds12/data/+v4A_std',
     'memComm': 'results/2026-12-06_seeds12/data/+AQMIX_memComm'}[kind]
if kind == 'v42':
    from dycon42.install import install; from dycon42.explicit import V42Agent as Agent
else:
    from dycon4.install import install; from dycon4.agent import V4Agent as Agent
    if kind == 'memComm': from dycon4.aqmix_comm import AQAgent as Agent
install()
from dycon.evaluate import load_checkpoint_config
from dycon.env.vec_env import VecEnv
from dycon.rollout import local_view, to_torch
from dycon42.tests.common import DIMS
ck = Path(P) / 'dycon' / ('seed' + seed) / 'best_val'
cfg = load_checkpoint_config(ck); cfg.device = 'cpu'
ag = Agent(cfg, DIMS); print(ag.load_state_dict(torch.load(ck / 'agent.th', map_location='cpu', weights_only=False))); ag.eval()
torch.manual_seed(0); B, seq = 16, []
def unroll(get, radio=True, rotate=False):
    st, hist, Q, J = None, [], [], []
    for t in range(60):
        o = dict(get(t))
        if rotate: c = o['c'].clone(); c[:, 0, :3] = c[:, 0, [1, 2, 0]]; o['c'] = c      # agent 0: colour skills rotated
        if not radio: o['links'] = torch.zeros_like(o['links'])
        st = ag.init_state(o['alive']) if st is None else st
        q, st, msg, aux = ag.forward_step(o, st, hist, 0.3); hist = (hist + [msg])[-2:]; st['a'] = q.argmax(-1)
        Q.append(q[:, 0]); J.append(aux['job'][:, 0] if 'job' in aux else q[:, 0, 0] * 0); step(st['a'], t)
    return torch.stack(Q), torch.stack(J)
with torch.no_grad():
    env = VecEnv(cfg, B, 0, in_process=True); obs = [env.reset()]
    def step(a, t):
        if len(seq) < 60: seq.append(local_view(to_torch(obs[-1], 'cpu'), cfg.obs.mode)); obs.append(env.step(a.numpy())[0])
    unroll(lambda t: local_view(to_torch(obs[-1], 'cpu'), cfg.obs.mode)); env.close()
    for radio in (False, True):
        (q0, j0), (q1, j1) = unroll(seq.__getitem__, radio), unroll(seq.__getitem__, radio, True)
        print('%s seed %s radio %-5s max|dQ| %.6f  own job changed %.1f %%  greedy action changed %.1f %%' % (kind, seed, radio,
              (q0 - q1).abs().max(), 100 * (j0 != j1).float().mean(), 100 * (q0.argmax(-1) != q1.argmax(-1)).float().mean()))
```

Output (`v42 1001`, `v42 1013`, `v4 1001`, `memComm 1001`; `memComm` has no jobs, so its job column is always 0):

```
v42 seed 1001 radio False max|dQ| 0.000000  own job changed 0.0 %  greedy action changed 0.0 %
v42 seed 1001 radio True  max|dQ| 1.364086  own job changed 2.1 %  greedy action changed 3.1 %
v42 seed 1013 radio False max|dQ| 0.000000  own job changed 0.0 %  greedy action changed 0.0 %
v42 seed 1013 radio True  max|dQ| 0.339911  own job changed 1.6 %  greedy action changed 4.0 %
v4 seed 1001 radio False max|dQ| 8.771561  own job changed 16.4 %  greedy action changed 5.6 %
v4 seed 1001 radio True  max|dQ| 7.379070  own job changed 34.6 %  greedy action changed 6.9 %
memComm seed 1001 radio False max|dQ| 10.500250  own job changed 0.0 %  greedy action changed 29.9 %
memComm seed 1001 radio True  max|dQ| 9.552094  own job changed 0.0 %  greedy action changed 34.8 %
```

---

## Verification

A second reader checked this review on 2026-12-23. The check opened the cited lines, ran Script A and Script B again (all four calls), and compared the results with the stored tables. Both scripts gave exactly the printed output.

**Checked: 28 claims.** These are 6 strengths, 4 major and 5 minor concerns (as first numbered), 6 statements in the summary and the recommendation, 4 points on missing evidence, and 3 questions that contain numbers.

**Corrected: 13 claims.**
- **Summary, v4.2 against v4:** the Welch p-value (0.054) and the report's own grade "suggestive" were missing. They were added.
- **Summary, map sharing:** "probably does cost reward" said more than p = 0.077. It now says "may cost".
- **Recommendation, reason 3:** changed in the same way as M1.
- **S5:** the review said that non-significant results are not called "equal". This is false (Report:2928 and 3260). The statement was removed and the two places are now named as a limit. The report declares the all-seeds table the main result, but some tables are trimmed, so "all seeds are kept in the main tables" was also changed.
- **M1:** "never receives" became "does not use", because the robot holds its skills and sends them. "As a result v4.2 picks at chance level" became a likely reason, because v4 reads the skills and also picks near chance. The small change of v4's greedy action (6.9 %), which the review had left out, was added. One line number was corrected (`:375-377`).
- **M2:** the title and the text now keep the report's own condition, "within the hops covered". The report's remark on delay for v4.3 (Report:4158) is now credited. The `noCons` comparison now uses the same six seeds (0.262, not 0.258). "Good only when the delay is zero" was wrong for 3 rounds (0.122) and now also names the 5 rounds.
- **M3 (old), now m6:** moved from major to minor. The review had not seen that Report:661 already says "supported", that Report:3822 speaks of "decoded targets" and not of the plan, and that Report:668-669 already credits the fixed decoding. What remains is the uneven grade and the missing control.
- **M4 (old), now M3:** the clear statements in Report:235 and 668 are now credited. The proposed paper message is now conditional, because no finished arm removes the predictions.
- **m3:** the README's own sentence on the trimmed result is now credited.
- **m4:** the related method is not cited "only" in the UMBRA document; `dycon4/README.md:74` also names it.
- **Missing evidence, first point:** the progress of v4.3 was updated. **Missing evidence, last point:** the reference was changed to m6.
- **Question 3:** "the reward does not change" now gives the measured difference and its p-value. Question 1 only follows the new wording of M1.

**Dropped: 0 numbered claims.** The only statement deleted without a replacement is the one in S5 about the word "equal".

**Extra check for M2.** The stored conflict rate could be wrong if a robot had no claim for a teammate, because an empty row would count as job 0. A replay on seed 1001 (16 environments, 60 steps) found no such entries for v4.2 and `noMap`, and 212 of 12496 (1.7 %) for `noCons`. This is too small to change the reading. To repeat it, load the arm in Script B (for `noCons` and `noMap` use the `V42Agent` branch and the run folders of Script A), replay `seq` once, and in every step count the entries outside the diagonal with `aux['known'] > 0` and `aux['P'].sum(-1) == 0`. The six-seed value 0.262 is the mean of the column `M3_conflict_rate` over seeds 1001-1011 of `results/2026-12-16_v42-seeds12/data/+v42A`.

**Effect on the recommendation.** It stays "minor revision". Three major concerns remain (M1, M2, M3), and none of them removes the basic result (S2).
