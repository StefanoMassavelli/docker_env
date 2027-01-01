# Ablation plan: the learned layers of DyCon v4.2

*Written 2026-12-18 (plan only; nothing here was run for this document). Code references are to this tree (branch
`reorg-v43`). Result files are cited by their path in the new results layout, with the old path in parentheses; the
mapping is `scripts/oneoff/reorganize_20261217_dryrun.txt` (dry run of `scripts/oneoff/reorganize_20261217.py`). For
files that did not exist when the dry run was made (the arms of campaign 2026-12-17 after `noCons`), the new path comes
from the script's rules: loose `v42_<arm>_*` files go to `ablations/v4.2/<arm>/data/`
(`reorganize_20261217.py:76`), and `tr_A_v42_<arm>` folders go to `ablations/v4.2/<arm>/data/`
(`reorganize_20261217.py:135-143`, function `ablation`).*

Related: report Research log §23 (`docs/TECHNICAL_REPORT.md` Appendix A, v4.2 design and results; §23.7 lists the v4 ablations to repeat on
v4.2), `docs/DYCON42_FEASIBILITY.md` (design), `dycon43/README.md` (v4.3).

---

## 1. Why ablate the learned layers of v4.2

v4.2 beats v4, but it has many learned parts, and we do not know which ones earn the gain:

- On the same 6 seeds, v4.2 is +7.5 over v4 (paired, sd 13.4, p = 0.230):
  `ablations/v4.2/_reference/data/v42_vs_v4_paired.txt` (was `results_v42/v42_vs_v4_paired.txt`).
- On 12 seeds, v4.2 is +10.6 over v4 (paired, sd 13.9, p = 0.023):
  `results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt` (was `results_v42/v42_12_vs_v4_paired.txt`).
- Removing the claim exchange did **not** cost reward: `tr_A_v42_noCons` 152.6 against `tr_A_v42` 150.7, paired
  +1.9 (sd 11.3, p = 0.698): `ablations/v4.2/noCons/data/v42_noCons_paired.txt` (was `results_v42/v42_noCons_paired.txt`).

The last result is the main reason for this plan. If the exchange of claims is not what helps, the gain must come
from somewhere else: the learned proposals, the teammates' predictions, the context attention in the Q-head, the
auxiliary losses, or the mixer. Each arm below takes away **one** learned part and keeps everything else equal (same
config otherwise, same 6 seeds, same 7.5 M steps, paired test on the same seeds). Then a loss of reward can be
blamed on the part that was taken away.

A second reason is simplicity. A layer that can be removed or replaced by a fixed rule without losing reward should go:
fewer parameters, fewer things to explain, and (for the consensus) a rule with a proof instead of a learned response.
v4.3 is exactly this step for the learned response Δ_self (§3.7).

### 1.1 What one arm can detect

Every arm is tested against `tr_A_v42` on the same 6 seeds with a paired t-test (`dycon42/paired.py`); the
decision rule printed in the paired files is "WORSE only if the difference is negative and p < 0.05". With n = 6 the
critical t value is 2.571 (5 degrees of freedom), so the smallest mean difference that reaches p < 0.05 is
2.571 · sd / √6. With the sd of the paired differences seen so far:

| Paired comparison (source) | sd of the differences | Smallest significant difference |
|---|---|---|
| lmerge vs v4.2 (`v42_lmerge_paired.txt`) | 8.7 | 9.1 |
| noCons vs v4.2 (`v42_noCons_paired.txt`) | 11.3 | 11.9 |
| v4.2 vs v4 (`v42_vs_v4_paired.txt`) | 13.4 | 14.1 |

So a 6-seed arm only shows effects of about 9 to 14 reward points. A smaller loss reads "NOT_WORSE", which does
**not** mean "equal". An arm that looks interesting (for example a loss of 5 to 9 points on most seeds) should be
repeated on 12 seeds before a decision. The 9 coefficient arms of campaign 2026-12-17 (§3.11-3.13) are 9 tests at
once: at p < 0.05 about 0.45 false positives are expected by chance (9 × 0.05), so a single p just under 0.05 there
is a lead, not a result (a Holm correction over the 9 arms is the safe reading).

---

## 2. One decision step of v4.2, and where each learned layer sits

All references are to `dycon42/agent.py` (`V42LatentAgent.forward_step`, lines 181-359) unless another file is named.
The agent built for v4.2 is `dycon42/explicit.py: V42Agent` (lines 94-187), which adds v4's job mask and v4's fixed
decoding of jobs into targets; neither has parameters.

1. **Encoder** `e_i` from the local observation (line 191).
2. **Map** update from the own sighting (line 199; rule-based, `dycon4/tasks.py`).
3. **Round 0:** own proposal `l_self = pi_self(e_i, h_prev, z_prev)` (line 217) and predictions of the teammates
   `l_pred = pi_pred(...)` (line 218); their **softmax certainty** `p` (lines 220-223); job exploration (225-230);
   fused into the held claim table (line 236).
4. **Rounds k = 0..K-1 (K = 3):** claims received and fused per agent by the maximum of `p · 0.9^age`
   (lines 257-272, `dycon42/belief.py:39-60`); maps merged (lines 279-281, rule or **learned merge**); in round 1 the
   **response** `l_final = l_self + Delta_self(...)` (lines 283-297).
5. **GRU** `h = GRUCell([e; a_prev; z_prev], h0)` (line 315).
6. **Context** `ctx_i(t)` = attention over the teammates' claims (lines 317-321).
7. **Q-head** `q = MLP([h; z; tau; ctx_i(job)])` (line 325): the policy.
8. Training only: the **value target** `pi* = softmax(V(t | ctx) / beta)` (lines 327-334), the **auxiliary losses**
   `L_job`, `L_pred`, `L_int` (lines 382-426, added with their weights in `dycon42/install.py:254`), and the
   **A-QMIX mixer** in the learner (`dycon/learner.py:76-80`).

---

## 3. The learned layers, one by one

Each subsection gives: what the layer computes (file:line); why it matters; why ablating it makes sense (the
question it answers); the replacement; the expected effect; whether it is run in the chain
(`scripts/chain_ablations_20261217.sh`) or not, and why; and what is already done, with results.

### 3.1 Encoder

- **What it computes.** COPA's `LocalEncoder` (`dycon/modules/encoder.py:71-122`): in mode A, a linear embedding of
  the own observation, characteristics and previous action, a linear embedding of each entity, multi-head attention
  over them with the visibility mask, and a 2-layer MLP (`personal`). Built in `dycon42/v5_agent.py:53-54`, called in
  `dycon42/agent.py:191`. Output `e_i` (128 numbers).
- **Why it matters.** Every other learned layer reads `e_i`: `pi_self` (line 217), `pi_pred` (line 164), the context
  query (line 148), Δ_self (line 375), the GRU (line 315).
- **Why one would ablate it.** To know how much of the reward comes from learned observation features rather than
  from the coordination layers.
- **Replacement.** None that keeps the experiment meaningful. Removing it removes the observation: no other layer has
  its own path to the raw input. Any replacement (a frozen random encoder, or mean pooling instead of attention) is
  a different encoder, so the arm would test a representation choice, not a DyCon part.
- **Run?** **Not run.** Besides the reason above, the encoder is the same module in A-QMIX, COPA, v4 and v4.2, so it is
  not a contribution of v4.2; changing it would move every method at once. Later variants are in §6.
- **Already done.** Nothing.

### 3.2 GRU core (recurrent memory)

- **What it computes.** `h = GRUCell([e_i; onehot(a_prev); z_prev], h0)` (`dycon42/v5_agent.py:60`,
  `dycon42/agent.py:315`), `h0` = the carried `h_prev`, zeroed for agents that just joined
  (`dycon4/consensus.py:65-70`, called in `dycon42/agent.py:251-252`). `h` feeds the Q-head (line 325); the carried
  `h_prev` also feeds `pi_self` (line 217) and Δ_self (line 375).
- **Why it matters.** The observation radius is 0.1 L in mode A (report Appendix A), so most of the task is out of
  view. The GRU is the only learned memory; the map (§3.3) and the claim table are rule-based memories.
- **Why ablate it.** Question: *does v4.2 still need learned recurrent memory when the map and the claim table
  (with ages) already carry the state?* In v4, a short memory window hurt: `tr_A_v4_gru5` (GRU reset every 5 steps)
  lost 25.0 points (p = 0.008, 3 seeds, table T2 below). v4.2 carries one more state (the claim table), so the GRU
  may matter less.
- **Replacement (arm `noGRU`).** `v4.gru_reset_every: 1` (`dycon42/config/v42_noGRU.yaml`): `h_prev` is zeroed
  before every use, so `pi_self` and Δ_self get zeros (`dycon42/agent.py:209-213`) and the GRU starts from zeros
  every step (lines 309-310). The GRU cell is kept: it becomes a gated feed-forward layer of the current step's
  `[e; a_prev; z_prev]`. Compute and parameter count are unchanged, so only the memory is removed.
  Unit test: `dycon42/tests/test_v42_ablations.py:74-84` (`TestNoGRU`).
- **Expected effect.** A loss of the size of v4's `gru5` (about 25 points) would say the GRU carries what the map
  and the claims do not. A loss under about 9 points (not detectable, §1.1) would say the map and the claim table
  replace it, as v4's long reset windows suggested (`gru73` −4.0, `gru37` −5.3, both not significant, table T3).
- **Run?** **Yes, chain arm 2.**
- **Already done (v4).** Tables T2 and T3 below.

**T2. v4 memory and consensus ablations, mode A, seeds 1001 1005 1007, Welch vs `tr_A_v4` on the same seeds.**
Source: `ablations/v4/_tables/data/mem_compare_S5.txt` (was `results_v4/mem_compare_S5.txt`); only the rows about
memory and consensus are kept, re-ranked.

| Rank | Run | What is removed | Reward | vs tr_A_v4 |
|---|---|---|---|---|
| 1 | `tr_A_v4` | nothing | 148.4 ± 4.3 | |
| 2 | `tr_A_v4_gru5_mapS` | GRU reset every 5 steps + short map lifetimes | 135.4 ± 21.5 | −13.0 (p = 0.406) |
| 3 | `tr_A_v4_eps0` | consensus averaging | 133.2 ± 16.1 | −15.2 (p = 0.240) |
| 4 | `tr_A_v4_mapS` | short map lifetimes (10 / 15 / 5 steps instead of 60 / 30 / 10, `dycon4/config/v4_mapshort.yaml:5-7`) | 130.7 ± 16.3 | −17.7 (p = 0.196) |
| 5 | `tr_A_v4_K0` | the consensus rounds (K = 0) | 125.8 ± 8.8 | −22.6 (p = 0.030) |
| 6 | `tr_A_v4_gru5` | GRU reset every 5 steps | 123.4 ± 6.6 | −25.0 (p = 0.008) |

**T3. v4 long GRU resets, all seeds, Welch vs `+v4A_std` (12 seeds).** Source: `ablations/v4/_tables/data/v4abl_compare_S5.txt`
(was `results_v4/v4abl_compare_S5.txt`), section "All seeds".

| Rank | Run | Seeds | Reward | vs +v4A_std |
|---|---|---|---|---|
| 1 | `+v4A_std` | 12 | 134.1 ± 14.7 | |
| 2 | `tr_A_v4_gru73` (reset every 73 steps) | 6 | 130.1 ± 11.9 | −4.0 (p = 0.548) |
| 3 | `tr_A_v4_gru37` (reset every 37 steps) | 6 | 128.7 ± 13.1 | −5.3 (p = 0.452) |

### 3.3 Map memory and map merge (rule-based; learned only in the `lmerge` arm)

The map is **not** a learned layer in v4.2: it is v4's rule-based map (`dycon4/tasks.py`), entries expire after
fixed lifetimes (`dycon4/tasks.py:51-52, 105-106`; defaults 60 / 30 / 10 steps for resources / invader / "absent"
facts, `dycon4/config/defaults.yaml:32-34`), and received maps are merged by "freshest wins"
(`dycon4/tasks.py:178`, called in `dycon42/agent.py:279-281`). It belongs in this plan for two reasons: it feeds
learned layers (the job mask of `pi_self`, `pi_pred` and Δ_self, the decoded targets `tau` in the Q-head, the
context tokens), and one arm made the merge learned.

**(a) Learned merge (arm `lmerge`, campaign 2026-12-17, done).**
- **What it computes.** `dycon42/lmerge.py:23-75`: per receiver and map slot, the own entry and every directly heard
  sender's entry get a score `-age / 0.5 + f(features)`; the merged entry is the softmax-weighted candidate. `f`'s last
  layer starts at zero (lines 29-30), so at initialisation it is a soft "freshest wins". Trained by
  `L_map` (merged map vs the simulator's truth, `lmerge.py:78-96`, weight `v42.lambda_map` 0.1, added in
  `dycon42/install.py:248-256`). Built in `dycon42/agent.py:109`.
- **Question.** Can a learned merge decide better whom to trust than the fixed rule?
- **Result.** No. `tr_A_v42_lmerge` 144.5 ± 4.6 against `tr_A_v42` 150.7 ± 6.0; paired −6.2 (sd 8.7, p = 0.139),
  lower on 5 of 6 seeds; Welch −6.2 (p = 0.072). Sources: `ablations/v4.2/lmerge/data/v42_lmerge_paired.txt` (was
  `results_v42/v42_lmerge_paired.txt`), `ablations/v4.2/lmerge/data/v42_lmerge_compare_S5.txt` (was
  `results_v42/v42_lmerge_compare_S5.txt`). The rule stays.

**(b) No map sharing (arm `noMap` of campaign 2026-12-17, done).**
`dycon42/config/v42_noMap.yaml` **in the live tree** sets `v4.share_map: false`: each agent keeps only its own
sightings; messages, ψ and the claim exchange are unchanged (the opposite of `noCons`). Question: is the shared map
what carries v4.2's information between agents, now that the claims alone did not (`noCons`)? The v4 test-time
analogue (received maps not merged, `dycon4/robustness.py:18`) cost −0.5 on 5 seeds:
`ablations/v4/_tables/data/robustness_S5.txt` (was `results_v4/robustness_S5.txt`), column `nomap`, row `tr_A_v4`
(this file gives no p-values). No v4.2 result yet.
**Update, 2026-12-18, 20:12 JST: result in.** The arm finished at 18:59 JST: 138.1 ± 10.4 against `tr_A_v42` 150.7
on the same 6 seeds, paired −12.6 (sd 14.0, t = −2.22, p = 0.077, n = 6), "DECISION NOT_WORSE"; Welch −12.6
(p = 0.033); lower on 5 of 6 seeds (+8.9, −24.1, −15.1, −16.9, −27.6, −1.1)
(`ablations/v4.2/noMap/data/v42_noMap_paired.txt` and `v42_noMap_compare_S5.txt`, by rule `reorganize_20261217.py:76`;
were `results_v42/…`). Suggestive, not significant by the paired test; a case for 12 seeds.

**(c) No map memory (arm `noMapMem` of this chain; renamed from noMap 2026-12-18).**
`dycon42/config/v42_noMapMem.yaml` **in this tree** sets the three lifetimes to 0
(`ttl_resource`, `ttl_invader`, `ttl_absent`): an entry expires at the next step, so the map holds only this step's
sightings and the entries merged from this step's messages (home stays known). Unit test:
`dycon42/tests/test_v42_ablations.py:86-114` (`TestNoMap`).
- **Question.** Does v4.2 need the rule-based memory? With this arm and `noGRU` (§3.2) the two memories are separated;
  `noMem` (§3.14) removes both.
- **Expected effect.** Fewer harvest jobs are available (a harvest job needs a known present resource,
  `dycon42/explicit.py:106-114`), so more scouting and a lower reward. In v4, shorter lifetimes alone cost
  17.7 points on 3 seeds (`mapS`, not significant, T2).
- **Run?** **Yes, chain arm 3** (renamed from `noMap` on 2026-12-18 to avoid the clash with the campaign's `noMap` arm (b), §5.1).

### 3.4 Round-0 own proposal `pi_self`

- **What it computes.** `l_self = MLP([e_i; h_prev; z_prev])` → 5 job logits, masked to the available jobs
  (`dycon42/agent.py:94`, used at line 217). Its argmax, with its softmax probability as certainty, is the agent's
  own claim of round 0 (lines 219-221), unless the job is explored (lines 225-230). If no claim about itself survives
  the rounds, the argmax of `l_final` is the job (line 314).
- **Why it matters.** It is the agent's own decision about its job, the thing the whole consensus is about.
- **Why ablate it.** Question: *is a learned proposal better than a fixed rule?* If a hand-written rule (for example
  v4-style: nearest available resource) gave the same reward, the proposal would not need learning.
- **Replacement.** No neutral one: without `pi_self` the agent has no own job. A rule replacement needs a rule design,
  and the arm would then test that rule, not the layer.
- **Run?** **Not run as a removal.** Partial evidence comes from the coefficient arms: `pi_self` gets gradient only
  from `L_job` (lines 403-405) and `L_int` (lines 420-424, through `l_final = l_self + Δ`), because the claim's
  certainty is computed from detached logits (line 220). So `job0` (λ_job = 0) does **not** freeze `pi_self`: `L_int`
  still trains it. A clean "untrained `pi_self`" arm is `job0 + int0` together (§6).
- **Already done.** Coefficient arms `job0/2/3`, `int0/2/3` (campaign 2026-12-17, done; §3.11, §3.13): −9.7 / −1.4 / −2.4 and −15.0 / −2.2 / −14.7.

### 3.5 Teammate predictions `pi_pred`

- **What it computes.** For every teammate j that holder i has cached data for,
  `l_ij = MLP([e_i; p_j − p_i; hold_j; c_j; previous claim about j; its p; age / 10])`
  (`dycon42/agent.py:95`, features lines 157-165, used at line 218). The prediction enters i's claim table with its
  softmax certainty (lines 219-236) and competes in the max fusion with j's own claim. So a confident prediction can
  **override** j's own claim about itself (a "directive"; Δ_self lets j answer, line 284-297). Trained only by
  `L_pred` (lines 407-410), on pairs where i heard j directly in the step (line 335).
- **Why it matters.** It fills the teammates' columns before (or without) hearing them, which matters under packet
  loss and delay, and it is the only way one agent can assign a job to another.
- **Why ablate it.** Question: *do the predictions and directives help, or do they inject wrong claims?* This is
  sharpened by `noCons`: in that arm the received claims were cut (`dycon42/agent.py:261-262`), but the holder's own
  predictions of its teammates still filled their columns (line 231 does not depend on `exchange_claims`), so the
  context attention still saw (predicted) teammate jobs. `noCons` therefore did not remove teammate-intention
  information; `noPred` removes the predicted part of it.
- **Replacement (arm `noPred`).** `v42.predict_teammates: false` (`dycon42/config/v42_noPred.yaml`): only the
  diagonal proposal is valid in round 0 (lines 232-233), so every claim about j is made by j; `L_pred` has no pairs
  (`lambda_pred: 0`). `pi_pred` is still evaluated (line 218), so compute is unchanged. Unit test:
  `dycon42/tests/test_v42_ablations.py:116-138` (`TestNoPred`).
- **Difference to `pred0`.** In `pred0` (λ_pred = 0) `pi_pred` is never trained but stays active: its predictions from
  the random initialisation enter the tables with their softmax certainties. `pred0` asks "trained vs untrained
  predictor"; `noPred` asks "predictor vs none". Both are needed.
- **Expected effect.** If directives resolve conflicts (two agents on the same job), `noPred` loses reward and raises
  the same-target rate (v4.2 has 0.32 same-target pairs against v4's 0.18:
  `ablations/v4.2/_tables/data/v42_homogeneity.txt`, was `results_v42/v42_homogeneity.txt`). If they mostly inject
  errors, `noPred` gains.
- **Run?** **Yes, chain arm 5.**
- **Already done.** `noCons` (above); `pred0/2/3`: −5.2 / −5.1 / −9.9, none significant.

### 3.6 Certainty (softmax probability)

- **What it computes.** No parameters of its own: a claim's certainty `p` is the largest softmax probability of the
  learned logits (`dycon42/agent.py:220-221` in round 0, line 285 for the response); an explored job gets p = 1
  (line 230). The fusion score is `p · gamma^age` (gamma = 0.9, `dycon42/config/defaults.yaml:15`), plus the per-step
  priority with weight 1e-6 for exact ties (`dycon42/belief.py:21, 54`). Its calibration is learned indirectly
  through the cross-entropy losses `L_job` and `L_pred`.
- **Why it matters.** It decides every fusion: which claim about an agent wins.
- **Why ablate it.** Question: *does the max fusion use real information in the learned confidence, or would freshness
  and the priority order decide as well?* If the latter, the certainty is decoration.
- **Replacement (arm `flatCert`).** `v42.certainty: flat` (`dycon42/config/v42_flatCert.yaml`): every claim has
  p = 1 (lines 222-223, 286-287). The fusion then picks the freshest claim; among claims of the same age the priority
  decides, so a higher-priority teammate's prediction of an agent beats that agent's own proposal (a fixed hierarchy).
  Unit test: `dycon42/tests/test_v42_ablations.py:140-153` (`TestFlatCert`).
- **Expected effect.** If p carries information, reward drops and the share of directives changes; if not, the arm
  equals v4.2 and the certainty could be dropped. v4.3 keeps the learned p (it ranks by freshness first, then p:
  `dycon43/consensus.py`, module docstring), so this arm also tells whether p is worth keeping in v4.3.
- **Run?** **Yes, chain arm 6.**
- **Already done.** Nothing.

### 3.7 Learned response Δ_self

- **What it computes.** For each candidate job t, a scalar correction from
  `[e_i; h_prev; onehot t; tau_t; ctx_i(t); held own claim (job, p, "made by another agent" bit)]`;
  `l_final = l_self + Δ` (not cumulative) (`dycon42/agent.py:100-102`, `respond` lines 361-379). The last layer
  starts at zero, so Δ = 0 at initialisation (lines 101-102). Used in rounds 1..K−2, so with K = 3 only in round 1
  (lines 283-297); the new own claim then competes with a teammate's directive. Trained by the second term of `L_job`
  (line 403) and by `L_int` (line 420).
- **Why it matters.** It is the only learned step that reacts, inside the step, to what the teammates claim: the
  learned "negotiation".
- **Why ablate it.** Question: *is a learned response needed, or does a fixed max rule with a proven agreement do as
  well?* `noCons` (+1.9, p = 0.698) already suggests that the in-step exchange adds little reward.
- **Replacement (v4.3, chain arm 1).** `dycon43/config/v43.yaml`, agent `dycon43/agent.py`: Δ_self is built and deleted
  (`dycon43/agent.py:37`, so every other module keeps v4.2's seeded initialisation); in each of the 3 rounds every
  agent sends its whole table and keeps, per column, the maximum under a fixed total order (`dycon43/consensus.py`).
  Within a connected component of diameter ≤ K every agent ends with the same table (theorem in the docstring of
  `dycon43/consensus.py`; tests `dycon43/tests/test_v43.py:90-193`). `L_job` acts on `l_self` only.
- **Caveat: v4.3 changes three things** (first written as "two"; the third is the `L_job` target, report Part 7.4 item 4). Besides removing Δ, v4.3 orders claims **freshness first** (key
  `(-age, p, priority, index, job)`, user decision 2026-12-18) instead of v4.2's `p · 0.9^age`, and every round fuses
  (no respond round). Third: `L_job` acts on the round-0 proposal only, because v4.3 sets `l_final = l_self`
  (`dycon43/agent.py:13-14`, `:90`), while v4.2 averages it over `l_self` and `l_final` (`dycon42/agent.py:403`). So v4.3 vs v4.2 measures "Δ + v4.2's order" against "no Δ + set rule". To blame a difference on
  Δ alone, a `noDelta` arm with v4.2's order is needed (§6).
- **Expected effect.** About equal to v4.2 (given `noCons`). If so, v4.3 is preferred: fewer learned parts and a proof.
- **Run?** **Yes, chain arm 1** (`tr_A_v43`, results `ablations/v4.3/_reference/data`).
- **Already done.** Indirectly `noCons` (above).

### 3.8 Context attention `ctx_q`, `ctx_k`, `ctx_v`

- **What it computes.** `ctx_i(t)` (32 numbers, `D_CTX`, line 48) = attention with query from
  `(onehot t, own entry of t, e_i)` (`ctx_q`, line 97) over one token per teammate: claimed job, its p, decoded target
  features, map entry, "higher priority" bit, held item (`ctx_k`, `ctx_v`, lines 98-99; tokens lines 126-141;
  attention lines 143-155). Only teammates with a valid claim and cached data are attended (line 140).
- **Why it matters.** It is the path by which the teammates' intentions reach the Q-head (line 324-325), the value
  target `pi*` (lines 330-334) and Δ_self (lines 368-369). Report §23.1 gives "the critic sees what the teammates
  intend" as a reason v4.2 should help.
- **Why ablate it.** Question: *does acting (and the value target) need the teammates' intentions?*
- **Replacement.** Partly by `noCtxQ` (§3.9): `ctx` is zeroed in the Q-head and in `pi*`, but Δ_self still reads it,
  so the attention layers stay trained. Removing `ctx` everywhere, or replacing the attention by a mean over teammate
  tokens, is not in the chain (§6).
- **Run?** **Partly (chain arm 7, `noCtxQ`).**
- **Already done.** In v4 the plan was removed from the Q-head input (`noplanQ`) or replaced by an auxiliary critic
  (`auxQ`); both lost heavily (table T4). In v4, `ctx` did not exist; the closest analogue is the plan input.

**T4. v4: what the Q-head reads, same 6 seeds (1001-1011), all seeds kept, Welch vs `+v4A_std`.**
Source: `ablations/v4/auxQ/data/auxq_compare_S5.txt` (was `results_v4/auxq_compare_S5.txt`), section "Same 6 seeds";
`noplanQ` also in `ablations/v4/noplanQ/data/noplanq_compare_S5.txt` (was `results_v4/noplanq_compare_S5.txt`).

| Rank | Run | What changes | Reward | vs +v4A_std |
|---|---|---|---|---|
| 1 | `+v4A_std` | v4 | 143.2 ± 10.3 | |
| 2 | `+v4A_noCons` | no consensus averaging | 130.1 ± 12.3 | −13.1 (p = 0.075) |
| 3 | `tr_A_v4_auxQ` | plan trained by an auxiliary critic, not read by Q | 117.4 ± 3.7 | −25.8 (p = 0.001) |
| 4 | `tr_A_v4_noplanQ` | plan not read by the Q-head | 114.7 ± 21.4 | −28.6 (p = 0.021) |

At **test time**, v4's Q-head did not use the plan vector but did use the own target features: plan uniform −0.1
(p = 0.702), target features zeroed −4.9 (p = 0.034), both −5.2 (p = 0.040), paired over the 6 seeds:
`results/2026-12-10_plan_knockout/data/knockout_summary.txt` (was `r_evals/plan_knockout_20261210/knockout_summary.txt`).

### 3.9 Q-head and its `ctx` input

- **What it computes.** `q = MLP([h; z; tau; ctx_i(job)])` → one value per action (`dycon42/agent.py:103`, line 325).
  It is the policy (greedy over q) and the source of the value target: `V(t) = max_a Q(h, t, tau_t, ctx_i(t))`,
  `pi* = softmax(V / beta)` (lines 327-334, beta = 1.0, `dycon42/config/defaults.yaml:16`).
- **Why it matters.** It is the policy, and through `pi*` it teaches `pi_self`, Δ_self and `pi_pred`.
- **Why ablate (the ctx input).** The Q-head itself cannot be removed (no policy without it). Its `ctx` input is the
  v4.2-specific part (report §23.7 test 9). Question: *does the value need the teammates' intentions?*
- **Replacement (arm `noCtxQ`).** `v42.q_reads_ctx: false` (`dycon42/config/v42_noCtxQ.yaml`): `ctx` is replaced by
  zeros before the Q-head (lines 320-321); the same parameters read zeros. Because the zeroing happens before line 327,
  `pi*` is computed without `ctx` as well: the job losses then teach the job that is best **ignoring** the
  teammates. Δ_self still reads `ctx` (line 369). Unit test: `dycon42/tests/test_v42_ablations.py:155-168`
  (`TestNoCtxQ`).
- **Expected effect.** If complementarity matters, more same-target pairs and lower reward. In v4 the corresponding
  change (no plan in Q) cost 25-29 points (T4), but there it also removed the only training signal of the plan; in
  v4.2 the claims keep their own losses, so the loss may be smaller.
- **Run?** **Yes, chain arm 7.**
- **Already done (v4).** T4.

### 3.10 A-QMIX mixer (training only)

- **What it computes.** COPA's monotonic mixer: `Q_tot = w2 · ELU(Q_agents W1 + b1) + b2` with positive weights from
  hypernetworks that attend over the global state (`copa/modules/mixer.py:1-11`, `HyperNet` lines 19-53, `Mixer` from
  line 55); built by `dycon/learner.py:76-80`, used online (line 345) and in the target (line 381). It exists only in
  training (centralised training, decentralised execution).
- **Why it matters.** It decides how the team reward is split into the agents' Q-values (credit assignment).
- **Why ablate it.** Question: *does v4.2's gain need state-conditioned credit assignment, or do the coordination
  layers make a plain sum enough?* It also checks that the gain over the A-QMIX baseline is not a mixer effect: both
  use this mixer.
- **Replacement (arm `vdn`).** `model.mixer: vdn` (`dycon42/config/v42_vdn.yaml`): `Q_tot` = sum of the active
  agents' Q (`dycon/learner.py:70-73`, no parameters), online and target. Unit test:
  `dycon42/tests/test_v42_ablations.py:170-191` (`TestVDN`). Execution is unchanged.
- **Expected effect.** A loss if the reward needs non-additive credit (for example, two agents on the same resource
  are worth less than one); about equal if the claims and `ctx` already remove those conflicts.
- **Run?** **Yes, chain arm 8.**
- **Already done.** Nothing on v4 or v4.2.

### 3.11 Auxiliary loss `L_job`

- **What it computes.** `L_job = mean over steps of [CE(l_self, pi*) + CE(l_final, pi*)] / 2`, restricted to the
  allowed jobs (`dycon42/agent.py:390-405, 412`), weight `v42.lambda_job` 0.1 (`dycon42/config/defaults.yaml:17`).
  It distils the critic's job preference into the proposal and the response.
- **Why ablate it.** Question: *does the claim need to be taught by the critic?* In v4, when nothing trained the plan
  through the Q-head, the plan collapsed (`noplanQ`, T4).
- **Replacement.** Coefficient arms `job0` (0), `job2` (0.2), `job3` (0.3); the others stay 0.1
  (`dycon42/config/arms/v42_job{0,2,3}.yaml`). Note (§3.4): with `job0` the proposal is still trained by `L_int`.
- **Expected effect.** `job0` lower if the critic's guidance matters; 0.2 / 0.3 show whether 0.1 was too weak.
- **Run?** **Already in campaign 2026-12-17** (block 4, `scripts/chain_20261217.sh`), not repeated in the chain.
- **Results (2026-12-23).** job0 −9.7 (p = 0.144), job2 −1.4 (0.747), job3 −2.4 (0.723); report Part 6.13. Place: `ablations/v4.2/job{0,2,3}/data/` (was `results_v42/`).

### 3.12 Auxiliary loss `L_pred`

- **What it computes.** `L_pred = CE(l_ij at round 0, pi*_j)` on pairs where i heard j directly in the step
  (`dycon42/agent.py:407-410`, mask line 335), weight 0.1 (`defaults.yaml:18`). The only training signal of `pi_pred`.
- **Why ablate it.** Question: *does a trained predictor beat an untrained one, and how much weight does it need?*
- **Replacement.** `pred0` / `pred2` / `pred3` (`dycon42/config/arms/v42_pred{0,2,3}.yaml`). See §3.5 for why `pred0`
  is not the same as `noPred`.
- **Run?** **Already in campaign 2026-12-17.** **Results:** not yet. New place `ablations/v4.2/pred{0,2,3}/data/`.

### 3.13 Auxiliary loss `L_int`

- **What it computes.** At the first step of each training window, `−log Σ_t softmax(l_final)_t · w[t, label]`,
  where `w[t, ·]` is the map entry that job t decodes to and `label` is the map slot within `r_reach` of the agent
  12 steps later (`dycon42/agent.py:413-424`; labels `dycon42/install.py:67-74`, delay `v42.int_delay` 8). Weight 0.1
  (`defaults.yaml:19`). It grounds the claim in where the agent actually goes (taken from the deleted Mag1).
- **Why ablate it.** Question: *does it help that claims are honest?* Teammates read the claims through `ctx`; a claim
  that does not match the behaviour misleads them.
- **Replacement.** `int0` / `int2` / `int3` (`dycon42/config/arms/v42_int{0,2,3}.yaml`).
- **Run?** **Already in campaign 2026-12-17.** **Results:** not yet. New place `ablations/v4.2/int{0,2,3}/data/`.

### 3.14 Memory as a whole (`noMem`)

- **What it changes.** `noGRU` + `noMap` (read: `noMapMem`, renamed 2026-12-18) together (`dycon42/config/v42_noMem.yaml`): GRU state zeroed every step and
  map lifetimes 0.
- **Why.** The user asked for a memoryless v4.2, "like standard COPA". COPA's agent indeed carries no GRU output from
  step to step: the value passed back as the next hidden state is the attention feature, not the GRU output
  (`copa/modules/agent.py:141-144`).
- **What is still carried (so it is not fully memoryless).** The claim table with its ages (`dycon42/agent.py:207,
  236, 306`, returned in the new state line 357), the previous action (encoder input, lines 189-191), the previous job
  `z_prev` (input of `pi_self` line 217 and of the GRU line 315), and the cached teammate data `cc` / `cpsi`
  (lines 275-276). These are part of the consensus protocol and cannot be cut without changing it.
- **Expected effect.** At least the larger of the `noGRU` and `noMap` (read: `noMapMem`) losses. If the sum of the two single losses is
  much larger than the `noMem` loss, the two memories back each other up.
- **Run?** **Yes, chain arm 4.**

---

## 4. The chain `scripts/chain_ablations_20261217.sh`

**Finished 2026-12-27, all 10 arms** (S5, 6 seeds, paired against `tr_A_v42` 150.7; full table and reading: report Part 6.15): flatCert
−2.6, noPred −3.1, noMem −4.6, noGRU −4.7, noMapMem −6.2, noCtxQ −8.2, v4.3 −11.1 (none significant); v4.4 rule −22.3, v4.4 learned
−23.0, vdn −29.0 (all three significant after a Holm correction over the 10 arms).

**Update 2026-12-23 (user):** two arms were inserted right after v4.3: `tr_A_v44_rule` and `tr_A_v44_learned` (DyCon v4.4,
`docs/DYCON44_PLAN.md`), 6 seeds each. The seven v4.2 arms below keep their order and move back by two arms, about 21 to
24 h at the rates of §6.4; the chain now has 10 arms.

Started by `archive/scripts/after_campaign_20261217.sh` once campaign 2026-12-17 is committed and pushed, `reorg-v43` is
merged, the results are reorganized and the unit tests pass. Every arm goes through `scripts/chain_arm.sh`: 6 seeds
(1001 1003 1005 1007 1009 1011), 3 in parallel under the shared training lock, radius 0.1 L (mode A), S5 final
evaluation of `best_val`, the 1 seed farthest from the median removed for the trimmed tables, then a paired test
against `tr_A_v42` on the same 6 seeds (all seeds kept, `dycon42.paired`). The reference is found with
`dycon.paths.find_run` (`ablations/v4.2/_reference/data/tr_A_v42`, was `results_v42/tr_A_v42`). At the end,
`results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt` holds the tier list of every arm (Welch vs `tr_A_v42`, same 6 seeds) and
the paired lines.

| Order | Arm (tag) | Config | Layer removed / replaced | Section | Results folder |
|---|---|---|---|---|---|
| 1 | v4.3 (`tr_A_v43`) | `dycon43/config/v43.yaml` | Δ_self → fixed max rule (freshness first) | 3.7 | `ablations/v4.3/_reference/data` |
| 2 | `tr_A_v42_noGRU` | `dycon42/config/v42_noGRU.yaml` | GRU memory (h zeroed every step) | 3.2 | `ablations/v4.2/noGRU/data` |
| 3 | `tr_A_v42_noMapMem` (renamed, §5.1) | `dycon42/config/v42_noMapMem.yaml` | map memory (lifetimes 0) | 3.3 (c) | `ablations/v4.2/noMapMem/data` |
| 4 | `tr_A_v42_noMem` | `dycon42/config/v42_noMem.yaml` | GRU + map memory | 3.14 | `ablations/v4.2/noMem/data` |
| 5 | `tr_A_v42_noPred` | `dycon42/config/v42_noPred.yaml` | teammate predictions | 3.5 | `ablations/v4.2/noPred/data` |
| 6 | `tr_A_v42_flatCert` | `dycon42/config/v42_flatCert.yaml` | learned certainty → p = 1 | 3.6 | `ablations/v4.2/flatCert/data` |
| 7 | `tr_A_v42_noCtxQ` | `dycon42/config/v42_noCtxQ.yaml` | ctx in the Q-head and in pi* | 3.8, 3.9 | `ablations/v4.2/noCtxQ/data` |
| 8 | `tr_A_v42_vdn` | `dycon42/config/v42_vdn.yaml` | A-QMIX mixer → VDN sum | 3.10 | `ablations/v4.2/vdn/data` |

**Status of every learned layer.**

| Layer | Section | Ablation | Status |
|---|---|---|---|
| Encoder | 3.1 | none possible without changing the input | not run (reason in 3.1) |
| GRU core | 3.2 | `noGRU`; with the map `noMem` | done: −4.7 (p = 0.36); −4.6 (p = 0.44) |
| Map merge (learned) | 3.3 | `lmerge` | done: −6.2 (p = 0.139), rule kept |
| Map sharing / map memory (rules) | 3.3 | campaign `noMap` (sharing off); chain `noMapMem` (lifetimes 0) | `noMap` done: −12.6, paired p = 0.077 (§3.3 (b)); `noMapMem` done: −6.2 (p = 0.32) |
| `pi_self` | 3.4 | no removal; `job0` + `int0` would leave it untrained | not run (reason in 3.4); §6 |
| `pi_pred` | 3.5 | `noPred`; `pred0` (untrained) | `pred0` done: −5.2 (p = 0.267); `noPred` done: −3.1 (p = 0.60) |
| Certainty | 3.6 | `flatCert` | done: −2.6 (p = 0.70) |
| Δ_self | 3.7 | v4.3 (also changes the order); `noDelta` | v4.3 done: −11.1 (p = 0.086); `noDelta` in §6 |
| ctx attention | 3.8 | `noCtxQ` (Q and pi* only) | done: −8.2 (p = 0.27); full removal in §6 |
| Q-head ctx input | 3.9 | `noCtxQ` | done: −8.2 (p = 0.27) |
| A-QMIX mixer | 3.10 | `vdn` | done: −29.0 (p = 0.0003), essential |
| `L_job`, `L_pred`, `L_int` | 3.11-3.13 | λ ∈ {0, 0.2, 0.3} | done: nothing beats 0.1; λ_int 0 / 0.3 −15.0 / −14.7, p = 0.034 / 0.048, Holm 0.31 / 0.38 |
| Claim exchange (not a layer) | — | `noCons` | done: +1.9 (p = 0.698) |
| Consensus rounds (not a layer) | — | `K5` | done: −0.3 (p = 0.949) |

**T1. v4.2 ablations already done, same 6 seeds, all seeds kept.** Sources:
`ablations/v4.2/noCons/data/v42_noCons_compare_S5.txt` and `v42_noCons_paired.txt` (was `results_v42/…`),
`ablations/v4.2/lmerge/data/v42_lmerge_compare_S5.txt` and `v42_lmerge_paired.txt` (was `results_v42/…`),
`ablations/v4.2/_reference/data/v42_vs_v4_paired.txt` (was `results_v42/v42_vs_v4_paired.txt`).

| Rank | Run | Reward | Paired vs tr_A_v42 | Welch vs tr_A_v42 |
|---|---|---|---|---|
| 1 | `tr_A_v42_noCons` | 152.6 ± 9.8 | +1.9 (sd 11.3, p = 0.698) | +1.9 (p = 0.694) |
| 2 | `tr_A_v42` | 150.7 ± 6.0 | | |
| 3 | `tr_A_v42_lmerge` | 144.5 ± 4.6 | −6.2 (sd 8.7, p = 0.139) | −6.2 (p = 0.072) |
| 4 | `+v4A_std` (v4, same seeds) | 143.2 ± 10.3 | −7.5 (sd 13.4, p = 0.230) | |

**Secondary metric (recommended, evaluation only).** For `noPred`, `flatCert`, `noCtxQ` and v4.3, run
`dycon42.homogeneity` (same-target pairs, `dycon42/homogeneity.py`) on the best_val checkpoints: these arms are
expected to change how complementary the jobs are, which the reward alone may not show at n = 6.

---

## 5. Before the chain starts: two problems found while writing this plan

### 5.1 The tag `tr_A_v42_noMap` is used by two different arms (must be fixed before `after_campaign` merges)

**Fixed 2026-12-18:** this branch's arm is renamed `noMapMem` (config `dycon42/config/v42_noMapMem.yaml`, tag `tr_A_v42_noMapMem`, folder `ablations/v4.2/noMapMem/`). The name `noMap` now belongs only to the campaign's no-map-sharing arm.

- Campaign 2026-12-17 trains `tr_A_v42_noMap` = **no map sharing** (`share_map: false`, the live tree's
  `dycon42/config/v42_noMap.yaml`, user 2026-12-18). It is training now.
- This tree's chain trains `tr_A_v42_noMap` = **no map memory** (lifetimes 0, this tree's `dycon42/config/v42_noMap.yaml`).
- The reorganization moves the campaign's run to `ablations/v4.2/noMap/data/tr_A_v42_noMap` (rule
  `reorganize_20261217.py:135-143`) and its `chain_v42_noMap.log`, `v42_noMap_*` files to the same folder (rule line 76).
  That is exactly the folder, tag, log and paired-file name the chain uses for its arm 3. `chain_arm.sh` would then
  find every seed trained (its `all_trained` check) and write "skip training … done", and the chain would report the
  **sharing** run as the **memory** arm.
- Before that, the merge would already stop: the campaign commit adds the live `dycon42/` folder
  (`scripts/host_commit_20261217.sh`, `git add` of `docs dycon4 dycon42 dycon_mag3 scripts .gitignore`), so the live
  `dycon42/config/v42_noMap.yaml` (sharing off) and this branch's new file of the same name (lifetimes 0) are an
  add/add conflict; `after_campaign_20261217.sh` aborts the merge and stops at step 2. Other files changed in both
  trees should be checked the same way (the live tree's `git status` shows `scripts/chain_20261217.sh`,
  `dycon42/tests/test_v42_arms.py` and `dycon4/config/excluded_seeds.yaml` modified).
- **Fix (not applied here, this task is the plan only):** rename this tree's arm, e.g. `noMapMem`
  (`dycon42/config/v42_noMapMem.yaml`, `ARMS` in `scripts/chain_ablations_20261217.sh`, the test class `TestNoMap` in
  `dycon42/tests/test_v42_ablations.py`, and the arm list in `scripts/progress_ablations_20261217.py:16`), and take the
  live tree's `v42_noMap.yaml` as is.

### 5.2 Two copies of the campaign chain are running

`ps` at 2026-12-18 09:53 JST shows two `bash scripts/chain_20261217.sh` processes (PIDs 3735305 and 3735575, started
01:55:45 and 01:56:01), each the `exec` of its own `scripts/resume_nomap_20261218.sh` waiter. In
`results_v42/chain_20261217.log` (new place `ablations/v4.2/_tables/data/chain_20261217.log`), the copy restarted at
08:52:05 trains `noMap`; the copy restarted at 08:52:49 found `noMap` incomplete ("FAILED: arm tr_A_v42_noMap"), went on
to `K5`, and waits for the training lock (`ablations/v4.2/K5/data/chain_v42_K5.log`, was
`results_v42/chain_v42_K5.log`: "waiting for the training lock").

- **Effect on the training itself:** small. The lock lets only one arm train at a time, so the two copies take turns;
  each arm is trained once, and evaluations of one arm overlap the training of the next.
- **Risk at the end:** the copy that finishes first (with the last arm skipped as "INCOMPLETE") writes the summary and
  `results_v42/.campaign_20261217_done` unconditionally (`scripts/chain_20261217.sh`, block 5) while the other copy's
  last arm still trains. `host_commit_20261217.sh` would then commit an incomplete summary, and
  `after_campaign_20261217.sh` would merge (step 2) and then stop at step 3, because the reorganization refuses to run
  while a training process is alive or the lock is held (`reorganize_20261217.py:22`). The chain would not start
  until a manual restart.
- **Suggested handling** (live tree, needs the user): before the last arm, check that the summary lists all 13 arms,
  or stop one of the two copies when it is idle between arms.

---

## 6. ETA

### 6.1 Measured wall times (3 seeds in parallel, nothing else training)

| Arm | Training (2 batches of 3 seeds) | Batch 1 / batch 2 | S5 evaluations | Whole arm | Source (new path, was) |
|---|---|---|---|---|---|
| `tr_A_v42_noCons` | 10.08 h (2026-12-17 10:30:28 → 20:35:16) | 5.13 h / 4.93 h | 0.36 h | 10.44 h | `ablations/v4.2/noCons/data/chain_v42_noCons.log` (was `results_v42/chain_v42_noCons.log`) |
| `tr_A_v42_lmerge` | 11.59 h (2026-12-17 20:56:41 → 12-18 08:32:20) | 6.42 h / 5.17 h | 0.33 h | 11.92 h | `ablations/v4.2/lmerge/data/chain_v42_lmerge.log` (was `results_v42/chain_v42_lmerge.log`) |
| `tr_A_v42_noMap` (campaign, running) | 1,531,200-1,546,280 of 7,499,400 steps after 3,701 s → 418 steps/s per seed → 4.99 h per batch | | | | `progress.json` of seeds 1001-1005 in `ablations/v4.2/noMap/data/tr_A_v42_noMap/dycon/` (was `results_v42/tr_A_v42_noMap/dycon/`), read 2026-12-18 09:53 JST |

Times are from the "=== TRAINING START", "SEED END", "ALL SEEDS TRAINED" and "EVALUATIONS DONE" lines. `lmerge` has an
extra learned module and loss, so it is used as the upper bound; `noCons` as the lower bound for an ordinary v4.2 arm.
(The 12-seed `+v42A` launch took 7.4-7.5 h per batch, `results/2026-12-16_v42-seeds12/data/chain_v42_12.log` (was
`results_v42/chain_v42_12.log`); the log does not say why it was slower, so it is not used.)

### 6.2 End of campaign 2026-12-17

`python3 scripts/progress_20261217.py` (live tree, 2026-12-18 09:53 JST): **"Campaign 19 % · now v4.2 noMap, 10 %"**.
Done: Mag3 stage 1 (3 seeds), `noCons`, `lmerge` (6 each) and part of `noMap`'s first batch = 15.6 of 81 seed
trainings. Left: the rest of `noMap`, then `K5` and the 9 coefficient arms = 21.8 batches of 3 seeds.

- From the batch rate: 21.8 × 4.99 h → **2026-12-22 22:40**; 21.8 × 5.80 h (lmerge's mean) → **2026-12-23 16:20**;
  plus about 0.35 h for the last evaluations.
- From whole arms: `noMap` training ends about 2026-12-18 18:50 (rate above), then 10 arms × 10.08-11.59 h (evaluations
  overlap, §5.2) or × 10.44-11.92 h (one chain) → **2026-12-23 00:00 to 18:20**.
- **Campaign end: about 2026-12-22 23:00 to 2026-12-23 18:30 JST.** Not measured: `K5` runs 5 rounds instead of 3
  per step, so it may be slower than the other arms.
- **Update, 2026-12-18, 20:12 JST.** `noMap` trained until 18:41:48 and finished its evaluations at 18:59:58
  (`chain_v42_noMap.log:8256-8257`); the training end is 8 minutes before the estimate above (18:50); `K5` started at 19:00:00
  (`chain_v42_K5.log:5`) and was at 9.4 % of its steps at 20:12 (both logs in `ablations/v4.2/<arm>/data/` by rule;
  were `results_v42/`).

### 6.3 Expected start of the ablation chain

After the campaign's done marker, `after_campaign_20261217.sh` polls every 300 s, waits for the campaign commit and
push, merges, reorganizes (moves on the same disk), restarts the RAM guard and runs the unit tests in the container.
None of this has been timed; assuming it takes well under 1 h (an assumption), the chain starts **about
2026-12-23 00:00 to 19:30 JST** — provided §5.1 is fixed and §5.2 does not stop `after_campaign`.

### 6.4 Per arm and total (one chain, sequential, evaluations included)

Per arm 10.44 h (as `noCons`) to 11.92 h (as `lmerge`). Hours after the chain start (T0):

| Order | Arm | Start | End |
|---|---|---|---|
| 1 | v4.3 | T0 | T0 + 10.4 to 11.9 h |
| 2 | noGRU | T0 + 10.4 to 11.9 h | T0 + 20.9 to 23.8 h |
| 3 | noMapMem (memory) | T0 + 20.9 to 23.8 h | T0 + 31.3 to 35.8 h |
| 4 | noMem | T0 + 31.3 to 35.8 h | T0 + 41.8 to 47.7 h |
| 5 | noPred | T0 + 41.8 to 47.7 h | T0 + 52.2 to 59.6 h |
| 6 | flatCert | T0 + 52.2 to 59.6 h | T0 + 62.6 to 71.5 h |
| 7 | noCtxQ | T0 + 62.6 to 71.5 h | T0 + 73.1 to 83.4 h |
| 8 | vdn | T0 + 73.1 to 83.4 h | T0 + 83.5 to 95.4 h |

**Total: 83.5 to 95.4 h (3.5 to 4.0 days). Expected end: about 2026-12-26 10:30 to 2026-12-27 18:00 JST.**

Per-arm notes (none measured): v4.3 drops one MLP (Δ_self) but fuses in all 3 rounds; `noPred` still evaluates
`pi_pred` (line 218), so it costs the same; `vdn` drops the hypernetwork mixer (training only), so it may be a little
faster; `noGRU`, `noMap` (read `noMapMem`, chain arm 3), `noMem`, `flatCert`, `noCtxQ` keep every computation. RAM: about 11.3 GB per training
(report §23.5), 3 at once under the 55 GiB guard.

---

## 7. Further learned-layer ablations, not in the chain (for later)

Each is listed with the question it answers and why it is not in the chain now.

| # | Arm (proposed name) | What it changes | Question | Why not now |
|---|---|---|---|---|
| 1 | `noDelta` | v4.2 with Δ_self ≡ 0 (`l_final = l_self`), v4.2's fusion order kept | Is a v4.2–v4.3 difference due to Δ or to the new order? | Needs a new flag; only worth it if v4.3 ≠ v4.2 (if v4.3 ≈ v4.2 the question is moot) |
| 2 | `noCons_noPred` | no claim exchange and no predictions | Does any teammate-intention information matter? (`noCons` kept the predictions, §3.5) | Read `noCons` and `noPred` first; together they bound it |
| 3 | `noCtx` | `ctx` zeroed in Q, pi* **and** Δ_self | The full value of the attention layers | `noCtxQ` first; if it loses nothing, `noCtx` is nearly the same arm |
| 4 | `ctxMean` | mean over teammate tokens instead of attention | Is attention needed, or only the pooled teammate information? | Only after `noCtxQ` shows `ctx` matters |
| 5 | `piSelfFrozen` (= `job0` + `int0`) | `pi_self` never trained (Δ untrained too) | Does a learned proposal beat a random one? | Read `job0` and `int0` first (campaign) |
| 6 | `piSelfRule` | `pi_self` replaced by a fixed rule (e.g. nearest available resource, else intercept / scout) | Does the proposal need learning at all? | Needs a rule design and review |
| 7 | `noAux` | λ_job = λ_pred = λ_int = 0 | Are the auxiliary losses needed at all? | Read the 9 single-λ arms first |
| 8 | `auxNoGrad` | aux losses do not reach the encoder / GRU (detach `e`, `h_prev` in `pi_self`, `pi_pred`, Δ) | Do the aux losses help by shaping the shared features? | Only if the λ arms show the losses matter |
| 9 | `beta` sweep | temperature of pi* (1.0 now, `defaults.yaml:16`) | How sharp should the critic's job target be? | Hyperparameter, not a layer |
| 10 | `iql` | no mixer (each agent its own TD target) | Is any credit assignment needed? | Read `vdn` first |
| 11 | `encFrozen` / `encNoMHA` | encoder frozen at initialisation / no attention | How much comes from learned observation features? | §3.1: moves every method; not a DyCon question |
| 12 | Test-time knockouts on `tr_A_v42` (report §23.7 test 12) | claims uniform, `ctx` zeroed, no fusion — **at evaluation only** | What does the trained policy actually use? | Evaluation only: can run any time no training holds the GPU; complements the training-time arms (v4's version: §3.8) |
| 13 | `gamma_age` sweep | 0.9 now (`defaults.yaml:15`) | How fast should claims age? | Rule parameter, not learned; v4.3 does not use it in the rounds |

**Parameters that exist but are not used by v4.2 (not ablation candidates).** v4.2 builds v4's consensus module
(`dycon42/v5_agent.py:55-58`), whose attention (`query`, `key`, `dycon/modules/consensus.py:99-100`) and v4 proposal
scorer (`prop_e`, `prop_c`, `prop_f`, `prop_out`, `dycon4/consensus.py:48-51`) are not called by the v4.2 step: it uses
only `prepare`, `select_inbox`, `join_hidden` (v4's version, no parameters unless `joiner_from_psi`, off in
`dycon4/config/defaults.yaml:6`) and `expire` (`dycon42/agent.py:205, 249, 252, 307`). The colour `target_head`
(line 342) reads stop-gradient inputs and is a diagnostic (`dycon/modules/losses.py`, `L_target`), and the role
posterior is used only with `loss.use_mi` (`dycon/learner.py:391`), which is false in every v4.2 config. Ablating
these would change nothing; a one-off gradient-norm check could confirm that they receive no gradient.
