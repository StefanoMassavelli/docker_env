# dycon43 changelog

## 2027-01-01
- Mode B with `--ego` (2027-01-01), as v4.2.

## 1.0.0 = DyCon v4.3 (2026-12-17/18)
**Requested by the user** (2026-12-17: "a consensus that is a set rule, not learned, with a proven convergence"; the
order of the rule is the user's decision of 2026-12-18).
- **What v4.3 is:** v4.2 (`dycon42`, explicit jobs, claim tables, 3 fixed rounds) minus v4.2's learned response
  `Delta_self`. `Delta_self` is built and then deleted (`agent.py:37`), so every other module keeps v4.2's seeded
  initialisation. Round 0 (own proposal, predictions of the teammates, their softmax certainties, v4.2's `fuse_with`)
  is unchanged and still learned.
- **The rule** (`consensus.py`): in each of the `consensus.K` = 3 rounds every agent sends its whole claim table and
  keeps, per agent column, the maximum under the lexicographic key `(-age, p, claimant priority, claimant index, job)`
  (`consensus.py: order_keys`, `fuse`). The key is injective, so the order is total and the max is a semilattice.
- **Freshness first (2026-12-18).** The first key, `(p * gamma**age, priority, claimant, -age, job, p)`, let a
  teammate relay an agent's old own claim back to it (for example an explored job with p = 1, one step old: score
  0.9) and beat the agent's fresh round-0 proposal of p < 0.9 (reviewer finding, `consensus.py:17-22`). With freshness
  first a claim of this step beats every older one; `v42.gamma_age` now acts only in round 0. Test
  `test_relayed_old_own_claim_does_not_beat_the_fresh_proposal`.
- **Theorem** (`consensus.py:24-33`): with every agent sending in every round, a fixed undirected receive graph and no
  delay, after r rounds each agent holds the maximum over the agents within r hops; a component of diameter D <= 3
  ends the step with one table. Proof and consequences: `docs/ALGORITHMS.md` §15.
- **Counters:** `cons_disagree` and `diam_gt_K` per step (`consensus.py: comm_stats`), in `aux` and, averaged over the
  replayed steps, in the training metrics (`install.py:126-138`).
- **Loss:** v4.2's `L_td + 0.1 L_job + 0.1 L_pred + 0.1 L_int`, with `L_job` on the round-0 proposal only (the final
  logits are the round-0 ones, `agent.py:90`).
- **Refusals** (`agent.py:186-196`): `v42.enabled` must be true, `v42.fixed_rounds` must be true, and the v4.2 ablation
  switches `v42.predict_teammates`, `v42.certainty`, `v42.q_reads_ctx`, `v4.gru_reset_every` are not implemented.
- **Package:** a patch layer over `dycon42.install` (`install.py`; config section `v43` from `config/defaults.yaml`,
  `v43.enabled: false` by default, so other runs load unchanged); entry modules `train`, `run_seeds`, `final_eval`,
  `evaluate`, `periodic_eval`; config `config/v43.yaml`. New runs go to `$DYCON_RESULTS_ROOT`, else
  `results/<YYYY-MM-DD>_v4.3/data` (`dycon.paths.results_root`).
- **Tests** `tests/test_v43.py` (14): agreement on the global max for random connected graphs with D <= 3, a path of 5
  that disagrees after 3 rounds and is flagged, the semilattice laws, freshness first, the injective key, tie-break by
  claimant priority (not by route), build and step without `Delta_self`, same initialisation as v4.2, the counters,
  relay on the agent, the relayed old own claim, refusals, child command rewrite, a training smoke test.
- **Not trained yet.** `scripts/chain_ablations_20261217.sh:56-60` trains `tr_A_v43` (seeds 1001-1011) into
  `ablations/v4.3/_reference/data/` and writes the paired test vs `tr_A_v42` (`v43_paired.txt`).
