# DyCon v2: what we found

*Status on 2026-11-26. Section 1 was written on 2026-11-25 (3 seeds per arm). Sections 2–4 hold the final results of `scripts/chain_v2.sh` (finished 2026-11-26 06:54 JST). Numbers come from `results/aggregate_final_eval_S5_best.csv`, the per-seed `evals/S5_best_*/eval.json` files and `results/<run>/{robust,knockout}/seed<S>_<test>/summary.json`. All are S5, best_val checkpoint, 1,000 episodes per seed. p-values are from Welch's t-test (unequal variances).*

## Versions

| Version | What it is | How to train it |
|---|---|---|
| **v1** ("old") | The brief DyCon: no plan losses, no ψ read by the Q-head, no coherence reset | `scripts/dycon_train_old.sh` (= `--legacy`) |
| **v1.5** ("new", 2026-11-21 → 24) | Adds the sharp L_div + L_cap (calibrated, gated on the invader), the Q-head reading the received ψ, and the coherence reset | before 2026-11-25: `scripts/dycon_train.sh`; now `--lambda-div 0.087 --lambda-cap 0.024` |
| **v2** (default since 2026-11-25) | v1.5 **without L_div / L_cap**; 5 seeds, 5 at a time | `scripts/dycon_train.sh` |
| v3 | Resource map, invader prediction, meaningful roles | superseded by v4, never written |
| **v4** (2026-11-25) | Consensus on 5 interchangeable job types, explicit shared map; see `dycon4/README.md` | `bash dycon4/scripts/train_v4.sh` (separate package, results in `results_v4/`) |

## 1. What the ablation showed (mode A, 3 seeds each)

| Arm | What is removed | Reward | Per seed (1001 / 1003 / 1005) |
|---|---|---|---|
| **v2 = no plan losses** (`tr_A_abl_noplan`) | L_div, L_cap | **129.0 ± 13.2** | 122.1 / 144.2 / 120.6 |
| v1.5 (`tr_A2`) | — | 126.9 ± 4.3 | 123.3 / 131.7 / 125.6 |
| v1 (`tr_A_old1`) | — | 117.7 ± 5.3 | 115.7 / 123.7 / 113.7 |
| v1.5 trained with K = 0 (`tr_A_abl_K0`) | all messages | 116.5 ± 3.4 | 114.5 / 120.4 / 114.5 |
| v1.5 without ψ read (`tr_A_abl_noread`) | Q-head reading ψ | 111.3 ± 2.3 | 112.2 / 108.7 / 112.9 |
| A-QMIX (`tr_AQMIX1`, 5 seeds) | — | 111.3 ± 12.2 | 129.4 / 117.6 / 99.2 / 106.1 / 104.2 |
| COPA (`tr_COPA1`) | — | 168.2 ± 16.9 | 164.3 / 153.6 / 186.7 |

**Statistics (Welch t-test, unequal variances):**

| Comparison | Difference | p |
|---|---|---|
| v1.5 vs v1.5 trained with K = 0 | +10.4 | 0.034 |
| v1.5 vs A-QMIX (5 seeds) | +15.6 | 0.045 |
| v1.5 with K = 0 vs A-QMIX | +5.2 | 0.41 |
| v2 vs v1.5 | +2.1 | 0.81 |
| v1.5 without ψ read vs v1.5 | −15.6 | 0.012 |
| COPA vs v2 | +39.2 | 0.037 |

**Knockout** (the same trained policy tested with K = 0, i.e. no messages):

| Run | Reward drop per seed (1001 / 1003 / 1005) |
|---|---|
| v1.5 | 5.9 / 9.4 / 6.2 |
| v1 | 9.5 / 8.2 / 9.7 |
| v1.5 without ψ read | 4.2 / −0.2 / −0.1 |
| v2 | 15.7 / 34.2 / **89.4** (seed 1005 falls to 31.2) |

**Plan sharpness** (last 200 logged updates):

| Run | Role entropy per agent (uniform = 1.10) | Team role entropy |
|---|---|---|
| v1.5 | 1.08–1.10 (uniform) | — |
| v1.5 without ψ read | 1.07–1.10 (uniform) | — |
| v1 | 0.05–0.08 | 0.56–0.58 (everyone picks the same role) |
| **v2** | **0.23–0.39** | **0.88–0.90** (roles spread out) |
| v1.5 trained with K = 0 | 0.64–0.82 | — |

### What this means
1. **Communication helps.**
   - Removing it (K = 0 in training) costs about 10 points on every seed.
   - Cutting it at test time costs 6–9 points on every seed.
   - Without messages, the DyCon network is no better than A-QMIX (p = 0.41). So DyCon's advantage over A-QMIX comes from the messages, not from a bigger network.
2. **In v1.5 the plan carries nothing.**
   - The div/cap losses keep the plan rows uniform.
   - The whole communication gain goes through the Q-head reading teammates' ψ. Without that read, the messages are useless (knockout ≈ 0 on two seeds) and the model is the worst arm.
3. **In v2 the plan finally means something.**
   - Each agent commits to a role, and the team spreads its roles.
   - The policy then relies heavily on messages (knockout drop 16–89).
   - It is the best arm, but with 3 seeds it is not significantly better than v1.5 (p = 0.81).
4. **Risk: v2 depends on the radio.** One seed collapses without messages. Packet-loss tests are needed.
5. **The gap to COPA is still large** (+39, p = 0.037). COPA's coach sees everything. Our biggest losses are invaders nobody saw (0.70–0.88 breaches per episode vs 0.17 for COPA) and lower-value resources picked (skill per pick-up 0.55 vs 0.65).

### Does A-QMIX communicate?
**No.** A-QMIX agents act on their own local observation only; M7 = 0 bytes per step. A-QMIX-full sees the global state M* instead of communicating, and COPA's coach broadcasts a strategy every 4 steps (658 B/step). DyCon sends 1,634–1,887 B/step. The campaign below re-checks this: A-QMIX under 90 % packet loss should not change at all.

## 2. What ran: `scripts/chain_v2.sh`
Ran from 2026-11-25 13:53 to 2026-11-26 06:54 JST inside `copa_lab_rtx50`; every step ended OK. Log: `results/chain_v2.log`.

| Step | What | Result folder |
|---|---|---|
| 1 | v2 mode A, seeds 1007 and 1009 | `tr_A_abl_noplan` → 5 seeds (merged by hand, see below) |
| 2 | A-QMIX seeds 1011, 1013, 1015, 1017, 1019; merged | `tr_AQMIX1` → 10 seeds |
| 3 | v2 mode B + ego, seeds 1001–1009 | `tr_Bego3` |
| 4 | Final evaluation on S5 of the three runs above, then the aggregate table | `results/aggregate_final_eval_S5_best.*` |
| 5 | Robustness: packet loss 0.3 / 0.6 / 0.9, ε = 0, K = 0 for v1, v1.5 and v2 (A and B); packet loss 0.9 for all 10 A-QMIX seeds | `results/<run>/robust/seed<S>_<test>/` |

**Step-1 merge done by hand (2026-11-25).**
- The config check `same_config` reported "CONFIG DIFFERS". This was a false alarm: its grep filter drops the line `seeds:` but not the list items under it (`- 1007`, `- 1009`). The training settings are identical.
- Seeds 1007 and 1009 (with their logs and dashboard folders) were moved from `tr_A_noplan_s79` into `tr_A_abl_noplan` by hand, before step 4. Steps 4 and 5 therefore cover all 5 seeds.
- A note line was added to `results/chain_v2.log`. The script itself was not changed while it ran.

Training draws the packet loss per episode from U(0, 0.3), so 0.6 and 0.9 are outside the training range. **ε = 0** keeps every message (c, ψ, plan copies) but switches off the averaging of the plan copies; **K = 0** removes all messages.

## 3. Results

### Reward and Welch tests vs A-QMIX

| Run | Seeds | Reward | Caught | Breaches | Collected | vs A-QMIX | p |
|---|---|---|---|---|---|---|---|
| **v2 A** (`tr_A_abl_noplan`) | 5 | 126.2 ± 10.1 | 4.3 | 1.7 | 17.7 | +12.5 | 0.075 |
| v1.5 A (`tr_A2`) | 3 | 126.9 ± 4.3 | 4.3 | 1.8 | 18.1 | +13.1 | 0.027 |
| v1 A (`tr_A_old1`) | 3 | 117.7 ± 5.3 | 4.0 | 2.0 | 16.9 | +3.9 | — |
| v1.5 trained with K = 0 (`tr_A_abl_K0`) | 3 | 116.5 ± 3.4 | 4.1 | 1.9 | 16.2 | +2.7 | 0.59 |
| **v2 B + ego** (`tr_Bego3`) | 5 | 124.2 ± 4.0 | 3.4 | 2.5 | 18.4 | +10.4 | 0.051 |
| v1.5 B (`tr_Bego2`) | 3 | 124.3 ± 1.5 | 3.3 | 2.6 | 18.6 | +10.5 | 0.043 |
| A-QMIX (`tr_AQMIX1`) | 10 | 113.8 ± 14.0 | 4.1 | 2.0 | 16.0 | — | — |
| COPA (`tr_COPA1`) | 3 | 168.2 ± 16.9 | 5.8 | 0.7 | 19.9 | +54.4 | — |

- Per seed, v2 A: 122.1 / 144.2 / 120.6 / 122.1 / 122.2 (1001–1009). The two new seeds pulled the mean down from 129.0 (3 seeds); seed 1003 causes most of the spread.
- Per seed, A-QMIX: 129.4 / 117.6 / 99.2 / 106.1 / 104.2 / 98.8 / 119.2 / 110.7 / 109.2 / 143.2 (1001–1019). The new seeds raised its mean from 111.3 to 113.8.
- v2 vs v1.5: mode A −0.6 (p = 0.91), mode B −0.1 (p = 0.95).
- COPA vs v2 A: +42.0 (p = 0.032).

### Communication or consensus: same trained policy, tested with ε = 0 or K = 0

| Run | ε = 0 (messages kept, no averaging) | K = 0 (no messages) |
|---|---|---|
| v2 A | −3.8 (negative on 5/5 seeds) | −36.0 (−15.7 / −34.2 / −89.4 / −20.3 / −20.5) |
| v2 B | −3.4 (5/5 seeds) | −39.0 (−61.1 / −28.1 / −27.5 / −37.8 / −40.5) |
| v1.5 A | −0.4 | −7.2 |
| v1.5 B | 0.0 | −7.6 |
| v1 A | −1.4 | −9.2 |

### Packet loss (change in reward, mean over seeds)

| Run | 0.3 | 0.6 | 0.9 |
|---|---|---|---|
| v2 A | −0.2 | +0.2 | −4.3 |
| v2 B | −0.3 | −0.2 | −3.3 |
| v1.5 A | +0.3 | +0.7 | −2.4 |
| v1.5 B | +0.2 | −0.3 | −2.3 |
| v1 A | 0.0 | +0.1 | −1.3 |
| A-QMIX (control) | — | — | **0.0 on all 10 seeds** |

- v2 A seed 1005 loses 89.4 with K = 0 (falls to 31.2) but only 2.6 at 90 % loss.
- At 90 % loss every DyCon version is still above A-QMIX's mean (v2 A: 121.9 vs 113.8).

## 4. Answers

| Question | Answer |
|---|---|
| Is the gain over A-QMIX real? | Consistent but borderline: +10 to +13 in all four DyCon arms, p = 0.027–0.075. Trained without messages, DyCon is no better than A-QMIX (p = 0.59). |
| Communication or consensus? | Mostly communication. In v2 the consensus (ε = 0) is worth 3–4 points on every seed, about 10 % of the message effect (K = 0: −36 to −39). In v1.5 it is worth nothing (uniform plan). |
| Is v2 better than v1.5? | No (p ≥ 0.9 in both modes). v2 relies ~5× more on messages (K = 0: −36 vs −7) for the same reward. |
| How robust is v2 to radio loss? | Flat up to 0.6 loss, −3 to −4 at 0.9, and still above A-QMIX. The risk is total silence, not an unreliable radio. |
| Does A-QMIX communicate? | No: 90 % loss changes nothing on all 10 seeds. |
| Does v2 help in mode B? | Same as v1.5 B; both +10 over A-QMIX. Mode B catches fewer invaders than mode A (3.4 vs 4.3, 2.5 breaches vs 1.7) and collects slightly more (18.4 vs 17.7). |
| Gap to COPA | Still ~42 points (p = 0.032); missed invaders are the largest part (1.7 breaches per episode vs 0.7). This motivates v4 (`dycon4/README.md`): a shared map, scout / intercept jobs, and the gain forced through the plan. |
