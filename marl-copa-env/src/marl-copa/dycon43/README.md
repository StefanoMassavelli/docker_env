# dycon43: DyCon v4.3, v4.2 with a fixed (not learned) consensus rule

## In short

### What it does
- v4.2 (v4's five explicit jobs, claim tables, 3 fixed rounds) minus v4.2's learned response `Delta_self`
  (deleted after build, so every other module keeps v4.2's seeded initialisation: `dycon43/agent.py:37`).
- Round 0 is learned, as in v4.2: own job proposal `l_self` and a prediction `l_pred` of each teammate's job, each
  with its softmax certainty p (`dycon43/agent.py:69-90`).
- Rounds 1-3 are a set rule with no parameters: every agent sends its whole claim table and keeps, per agent column,
  the max under the total order, freshness first (user decision 2026-12-18), key most significant first
  `(-age, p, claimant priority, claimant index, job)` (`dycon43/consensus.py:40-63`, called at `dycon43/agent.py:115`).
  The committed job is the diagonal claim.
- Why freshness first: the first key, `(p * gamma**age, claimant priority, claimant index, -age, job, p)`, let the
  teammates relay an agent's OLD own claim (e.g. an explored job, p = 1, one step old: 1 * 0.9 = 0.9) back to it and
  beat its fresh round-0 proposal (any p below 0.9) (reviewer finding 2026-12-18). Now a
  claim made in this step beats every older one **in the rounds 1-3**; round 0 still merges the held table with the
  fresh proposals by v4.2's `fuse_with` (`dycon43/agent.py:87`), which ranks claims of different claimants by
  p · γ^age, so a step-old teammate claim about the agent (p 0.99 → 0.891) still beats a fresh own proposal with
  p 0.85 there (report Part 4.6 "residual stale-claim case", Part 7.4 item 1; open user decision, report 7.8 #3);
  p decides only among claims of the same age
  (`dycon43/consensus.py:17-22`; test `test_relayed_old_own_claim_does_not_beat_the_fresh_proposal`).
- Why: the user (2026-12-17) wanted a consensus with a proof. Max under a total order is a semilattice, so a connected
  component of diameter D <= K = 3 ends with one table (theorem and assumptions: `dycon43/consensus.py:24-33`).

### What it needs (inputs)
- Observations: mode A local keys only (o, e, m, c, alive, links, delay, rc: `dycon/modules/agent.py:47`); others are
  refused (`dycon43/agent.py:43-45`).
- Messages, per round per agent (`dycon43/agent.py:97`): claim table `L` (N x 7, `dycon42/belief.py:24-28`), `known`,
  `age`, own attributes `c`, `psi` (47 = v4's 46 + priority, `dycon42/agent.py:46`), `alive`.
- Config: `dycon43/config/v43.yaml` (`v42.fixed_rounds: true`, `consensus.K: 3`, `v43.enabled: true`).
- Training only (CTDE): global state for the A-QMIX mixer (`dycon/learner.py:279-288`), intent labels
  (`dycon42/install.py:182`), colour labels of the diagnostic head.

### Where the learning is
| Learned module | Built at | Trained by |
|---|---|---|
| encoder (`LocalEncoder`) | `dycon42/v5_agent.py:53` | L_td, and L_job / L_pred / L_int through `e` |
| GRU (`rnn`) | `dycon42/v5_agent.py:60` | L_td |
| own proposal `pi_self` | `dycon42/agent.py:94` | L_job (`dycon42/agent.py:403`), L_int (`dycon42/agent.py:424`) |
| teammate prediction `pi_pred` | `dycon42/agent.py:95` | L_pred (`dycon42/agent.py:410`) |
| context attention `ctx_q/k/v` | `dycon42/agent.py:97-99` | L_td |
| Q head | `dycon42/agent.py:103` | L_td |
| A-QMIX mixer | `dycon/learner.py:238` | L_td = MSE(Q_tot, r + gamma max Q_tot') (`dycon/learner.py:389`) |
| target head (diagnostic) | `dycon42/v5_agent.py:63` | L_target only (`dycon/learner.py:403`), detached inputs |

- L_job = CE(l_self, pi*), pi* = softmax(V / beta) of the Q head, no gradient (`dycon43/agent.py:153-157`); weights
  `lambda_job = lambda_pred = lambda_int = 0.1` (`dycon42/config/defaults.yaml:17-19`), summed at `dycon42/install.py:254`.
- Not learned: the consensus rounds, the job mask and the target decoding (v4's rule).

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

- noCons vs v4.2 paired +1.9 (p = 0.698, n = 6): the learned claim exchange gave no measurable gain on these seeds
  (`ablations/v4.2/noCons/data/v42_noCons_paired.txt`, was `results_v42/v42_noCons_paired.txt`).
- 12 seeds, v4.2 vs v4 paired: 144.6 vs 134.1, +10.6 (p = 0.023)
  (`results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt`, was `results_v42/v42_12_vs_v4_paired.txt`).

## Details
- v4.2's `(CE(l_self) + CE(l_final)) / 2` equals CE(l_self) here, because `l_final = l_self` (`dycon43/agent.py:90`).
  L_int is the intent label = map slot within `r_reach` 12 steps after the window start (`dycon42/config/defaults.yaml:19-21`).
  The other base terms are off in `v43.yaml` (`use_acc/mi/coh/balance: false`, `lambda_div/cap: 0`).
- Theorem assumptions: fixed undirected receive graph, no delay, every agent sends in every round. Outside them (D > 3,
  packet loss in a later round, delay) agents can disagree; logged per step as `cons_disagree` and `diam_gt_K`
  (`dycon43/consensus.py:77-98`; training metrics: `dycon43/install.py:124-138`).
- `check_config` refuses dynamic rounds and the v4.2 ablation switches it does not implement (`dycon43/agent.py:186-196`).
- The target of the committed job comes from v4's fixed decoding rule (`dycon43/agent.py:139-151`).

## Commands (inside the container, from `/root/marl-copa`)
| Command | What it does |
|---|---|
| `python3 -B -m dycon43.train --tag TAG --seed 1001` | train one seed (`--config dycon43/config/v43.yaml` by default) |
| `python3 -B -m dycon43.run_seeds --tag TAG --seeds 1001 1003` | several seeds |
| `python3 -B -m dycon43.final_eval --run TAG --set S5 --no_gif` | final evaluation |
| `python3 -B -m unittest dycon43.tests.test_v43` | tests (CPU: `CUDA_VISIBLE_DEVICES=`) |

New runs go to `$DYCON_RESULTS_ROOT`, else `results/<YYYY-MM-DD>_v4.3/data` (`dycon/paths.py:51-58`).

## Files
- `agent.py`: `V43Agent`, v4.2's forward step without the responses, the set rule in the rounds.
- `consensus.py`: the total order, `fuse`, `reach`, `comm_stats`, and the theorem in the module docstring.
- `install.py`: patch layer over `dycon42.install` (config section `v43`, results root, agent factory, child
  commands rewritten to `-m dycon43.X`, consensus counters in the learner). No file of another package is edited.
- `config/defaults.yaml` (`v43.enabled: false`, so other runs load unchanged), `config/v43.yaml` (the v4.3 run).
- `tests/test_v43.py`: the theorem on random connected graphs with D <= 3, a path of 5 that disagrees after 3 rounds and
  is flagged, the semilattice laws, freshness first and an injective key (total order), tie-break by claimant (not by
  route), build without `Delta_self`, same initialisation as v4.2, the counters, relay on the agent, a relayed older
  own claim (p = 1) that must not beat the fresh proposal in `forward_step` (and did under the first key), refusals,
  child command rewrite, a training smoke test.
