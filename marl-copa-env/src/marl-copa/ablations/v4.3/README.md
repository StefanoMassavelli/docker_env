# ablations/v4.3/: DyCon v4.3, v4.2 with a fixed consensus rule instead of the learned response

*Results since 2026-12-23: `_reference/data/`. The rest of this note was written on 2026-12-18 on branch `reorg-v43`: the reorganization
dry run moves nothing to `ablations/v4.3/` (`scripts/oneoff/reorganize_20261217_dryrun.txt`). The ablation chain writes
`_reference/data/` directly (`scripts/chain_ablations_20261217.sh:56-60`, arm 1, `RR=ablations/v4.3/_reference/data`).
`reorganize_20261217.py` neither moves nor trips on this README (it moves only items of the old roots, lines 41,
238-245; it refuses only existing destinations, line 351). Code: [`dycon43/README.md`](../../dycon43/README.md). Why v4.3
is an ablation of v4.2: [`docs/ABLATION_PLAN_LEARNING_LAYERS.md`](../../docs/ABLATION_PLAN_LEARNING_LAYERS.md) §3.7.*

## In short

### What it does
v4.2 minus its learned response `Delta_self` (built, then deleted, so every other module keeps v4.2's seeded weights:
`dycon43/agent.py:37`). Round 0 is learned as in v4.2: own job proposal and predictions of the teammates' jobs, each
with its softmax certainty p. Rounds 1-3 are a fixed rule with no parameters: every agent sends its whole claim table
and keeps, per agent, the maximum under a total order, **freshness first**, key `(-age, p, claimant priority, claimant
index, job)` (`dycon43/consensus.py:40-44`, called at `dycon43/agent.py:115`). Why: the user (2026-12-17) wanted a
consensus with a proof: max under a total order is a semilattice, so every connected component of diameter ≤ K = 3
ends with one table (theorem, `dycon43/consensus.py:24-33`). Why freshness first: under v4.3's first key `(p·0.9^age, ...)`, which had no per-claimant freshness rule, teammates
could relay an agent's old own claim back to it and beat its fresh proposal (`dycon43/consensus.py:17-22`). (This case
does not arise in v4.2: its fusion drops any claim when a fresher claim of the same claimant is a candidate,
`dycon42/belief.py:49-53`. v4.2's analogue is a step-old *teammate* claim beating a weaker fresh claim by p·0.9^age.)
As an ablation it asks: is a learned response needed, or does a fixed rule with a proof do as well? Caveat: it also
changes the order (v4.2: `p · 0.9^age`) and every round fuses, so a difference cannot be blamed on `Delta_self` alone
(plan §3.7; the clean `noDelta` arm is in plan §7).

### What it needs (inputs)
- Observations: mode A local keys only (`o, e, m, c, alive, links, delay`, `rc`; `dycon/modules/agent.py:47`); others
  refused (`dycon43/agent.py:43-45`). Radius 0.1 L.
- Messages, per round per agent (`dycon43/agent.py:97`): claim table (N × 7), `known`, `age`, `c`, ψ (47), `alive`.
- Config: `dycon43/config/v43.yaml` (`v42.fixed_rounds: true`, `consensus.K: 3`, `v43.enabled: true`) over
  `dycon43/config/defaults.yaml`. Theorem assumptions: fixed undirected receive graph, no delay, everyone sends every
  round; violations are counted per step as `cons_disagree` and `diam_gt_K` (`dycon43/consensus.py:77-98`).
- Training only: the global state for the A-QMIX mixer (`dycon/learner.py:279-288`), intent labels (`dycon42/install.py:182`).

### Where the learning is
| Learned module | Built at | Trained by |
|---|---|---|
| encoder `LocalEncoder`; GRU | `dycon42/v5_agent.py:53`; `:60` | L_td (encoder also by L_job / L_pred / L_int) |
| own proposal `pi_self` | `dycon42/agent.py:94` | L_job (`dycon42/agent.py:403`), L_int (`:424`) |
| teammate prediction `pi_pred` | `dycon42/agent.py:95` | L_pred (`dycon42/agent.py:410`) |
| context attention `ctx_q/k/v`; Q-head | `dycon42/agent.py:97-99`; `:103` | L_td |
| A-QMIX mixer (training only) | `dycon/learner.py:238` | L_td = MSE(Q_tot, r + γ max Q_tot') (`dycon/learner.py:389`) |
| colour head (diagnostic, detached inputs) | `dycon42/v5_agent.py:63` | L_target only (`dycon/learner.py:403`) |

L_job = CE(l_self, pi*), pi* = softmax(V / β) of the Q-head without gradient (`dycon43/agent.py:153-157`); weights
λ_job = λ_pred = λ_int = 0.1 (`dycon42/config/defaults.yaml:17-19`), summed at `dycon42/install.py:254`. Not learned:
the consensus rounds, the job mask, the target decoding (v4's rule).

### What it achieves
Trained 2026-12-23, S5, 6 seeds, all kept (`ablations/v4.3/_reference/data/v43_paired.txt`, `v43_compare_S5.txt`):

| Rank | Run | Reward | Paired vs v4.2 |
|---|---|---|---|
| 1 | v4.2 without the claim exchange (`tr_A_v42_noCons`) | 152.6 ± 9.8 | +1.9 (p = 0.698) |
| 2 | v4.2 (`tr_A_v42`) | 150.7 ± 6.0 | |
| 3 | v4 (`+v4A_std`, same seeds) | 143.2 ± 10.3 | −7.5 (p = 0.230) |
| 4 | **v4.3 (`tr_A_v43`)** | **139.6 ± 12.6** | −11.1 (sd 12.8, p = 0.086), lower on 5 of 6 seeds |

- Not significant: no proof that a learned response is needed.
- The guarantee works only without message delay: connected agents disagree in 9.1 % of the steps without delay and in 98 to 99 % with
  a delay of 1 or 2 steps (`v43_agreement_by_delay.txt`, same folder). Reading: report Parts 6.15 and 7.4.

Expected before the run: about equal to v4.2, because cutting the in-step exchange cost nothing (noCons vs v4.2 paired +1.9, sd 11.3,
p 0.698: `ablations/v4.2/noCons/data/v42_noCons_paired.txt`, was `results_v42/v42_noCons_paired.txt`). It came out lower.

## The folders
| Folder | What it will hold | What is removed or changed vs v4.2 | Config | Status |
|---|---|---|---|---|
| `_reference` | `tr_A_v43`, `v43_compare_S5.txt`, `v43_outliers.txt`, `v43_paired.txt`, `chain_v43.log` | `Delta_self` → fixed max rule, freshness first, all 3 rounds fuse | `dycon43/config/v43.yaml` | chain arm 1, after campaign 2026-12-17 |

Each file name follows `scripts/chain_arm.sh` with NAME `v43` (`scripts/chain_ablations_20261217.sh:59`) and the paired
call at line 60. No v4.3 ablation arm is planned yet; candidates (`flatCert` would tell whether p is worth keeping in
v4.3) are discussed in plan §3.6 and §7.
