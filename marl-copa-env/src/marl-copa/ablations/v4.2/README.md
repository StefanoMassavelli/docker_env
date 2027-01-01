# ablations/v4.2/: which learned part of DyCon v4.2 earns its gain

*Written 2026-12-18 on branch `reorg-v43`, before the move. The folders are filled once, after campaign 2026-12-17, by
`scripts/oneoff/reorganize_20261217.py --apply` (dry run: `scripts/oneoff/reorganize_20261217_dryrun.txt`); later arms
write here directly (`scripts/chain_ablations_20261217.sh`, `RR=ablations/v4.2/$a/data`). The script neither moves nor
trips on this README (it moves only items of the old roots, `reorganize_20261217.py:41, 238-245`; it refuses only
existing destinations, `:351`). Paths: new path first, old path in parentheses. Code:
[`dycon42/README.md`](../../dycon42/README.md). Plan, one section per learned layer:
[`docs/ABLATION_PLAN_LEARNING_LAYERS.md`](../../docs/ABLATION_PLAN_LEARNING_LAYERS.md).*

## In short

### What it does
DyCon v4.2: each agent picks one of v4's 5 jobs; a claim table holds, per teammate, a job and its certainty p (softmax
probability). In 3 fixed rounds the agents exchange tables and keep the claim with the largest `p · 0.9^age`
(`dycon42/belief.py:39`); in round 1 a learned response `Delta_self` re-scores the own job (`dycon42/agent.py:283, 361`);
v4's fixed rule turns the job into a target and the Q-head reads `[h; z; τ; ctx]` (`dycon42/README.md`, "In short").
Each folder retrains v4.2 with **one** part removed, replaced or re-weighted, on the same 6 seeds (1001-1011), with a
paired t-test against `_reference` (`tr_A_v42`). Why: v4.2 beats v4 on 12 seeds (+10.6, paired p 0.023), yet removing
the claim exchange (`noCons`) cost nothing, so the gain must come from another part.

### What it needs (inputs)
- Observations: mode A only (`dycon42/agent.py:431`), local keys only (`:183`), radius 0.1 L (`obs02`: 0.2 L).
- Messages, every round (`dycon42/agent.py:247`): claim table (N × 7), `known`, `age`, `c`, ψ (47 = v4's 46 + priority).
- Config: `dycon42/config/v42.yaml` over `dycon42/config/defaults.yaml`; an arm = `dycon42/config/v42_<arm>.yaml` or
  `dycon42/config/arms/v42_{job,pred,int}{0,2,3}.yaml` (`noMap`: only in the live tree, `v4.share_map: false`).
- Data: S5 for the tables, `val35` for `best_val`; training only: float16 replay windows (`dycon42/install.py:35`),
  intent labels 8 steps late (`:67`), the global state for the mixer.

### Where the learning is (and which folder removes it)
| Learned module | Defined | Trained by | Folder |
|---|---|---|---|
| encoder `LocalEncoder` | `dycon42/v5_agent.py:53` | TD; aux losses through e_i | none (shared by every method) |
| GRU | `dycon42/v5_agent.py:60` | TD | `noGRU`, `noMem` |
| own proposal `pi_self` | `dycon42/agent.py:94` | L_job (`:400-405`), L_int (`:413-424`) | `job0/2/3`, `int0/2/3` |
| teammate prediction `pi_pred` | `dycon42/agent.py:95` | L_pred (`:406-410`) | `noPred`, `pred0/2/3` |
| context attention `ctx_q/k/v` | `dycon42/agent.py:97-99` | TD, L_job via `Delta_self` | `noCtxQ` (Q-head and pi* only) |
| response `Delta_self` (starts at 0) | `dycon42/agent.py:100-102` | L_job, L_int | `ablations/v4.3/` |
| Q-head; value target pi* (no gradient) | `dycon42/agent.py:103`; `:327-334` | TD (`dycon/learner.py:389`) | `noCtxQ` |
| A-QMIX mixer (training only) | `dycon/learner.py:76-80` | TD | `vdn` |
| learned map merge (arm only) | `dycon42/lmerge.py:28` | L_map (`dycon42/lmerge.py:78`) | `lmerge` (adds it) |
| certainty p (no parameters) | `dycon42/agent.py:220-223` | via L_job, L_pred | `flatCert` |

Loss = L_td + 0.1 L_job + 0.1 L_pred + 0.1 L_int (+ 0.1 L_map) (`dycon42/install.py:254-256`, weights
`dycon42/config/defaults.yaml:17-19, 24`). The colour head (`dycon42/v5_agent.py:63`) is a diagnostic: L_target only.

### What it achieves (S5, best_val, same 6 seeds, all kept, paired t-test vs `tr_A_v42`)
| Rank | Folder (run) | Reward | vs v4.2: diff (sd, p) | File (new path; was `results_v42/<same name>`) |
|---|---|---|---|---|
| 1 | `obs02` (radius 0.2 L) | 155.8 ± 3.4 | +5.0 (7.3, 0.153) | `ablations/v4.2/obs02/data/v42_obs02_paired.txt` |
| 2 | `noCons` (no claim exchange) | 152.6 ± 9.8 | +1.9 (11.3, 0.698) | `ablations/v4.2/noCons/data/v42_noCons_paired.txt` |
| 3 | `_reference` (`tr_A_v42`) | 150.7 ± 6.0 | | `ablations/v4.2/_reference/data/v42_compare_S5.txt` |
| 4 | `K5` (5 rounds) | 150.4 ± 8.0 | −0.3 (10.7, 0.949) | `ablations/v4.2/K5/data/v42_K5_paired.txt` |
| 5 | `job2` (λ_job 0.2) | 149.3 ± 9.7 | −1.4 (10.0, 0.747) | `ablations/v4.2/job2/data/v42_job2_paired.txt` |
| 6 | `int2` (λ_int 0.2) | 148.6 ± 11.1 | −2.2 (12.9, 0.696) | `ablations/v4.2/int2/data/v42_int2_paired.txt` |
| 7 | `job3` (λ_job 0.3) | 148.3 ± 12.3 | −2.4 (15.9, 0.723) | `ablations/v4.2/job3/data/v42_job3_paired.txt` |
| 8 | `flatCert` (every claim p = 1) | 148.2 ± 11.1 | −2.6 (15.2, 0.696) | `ablations/v4.2/flatCert/data/v42_flatCert_paired.txt` |
| 9 | `noPred` (no teammate predictions) | 147.7 ± 10.7 | −3.1 (13.5, 0.600) | `ablations/v4.2/noPred/data/v42_noPred_paired.txt` |
| 10 | `noMem` (no GRU, no map memory) | 146.2 ± 14.4 | −4.6 (13.3, 0.439) | `ablations/v4.2/noMem/data/v42_noMem_paired.txt` |
| 11 | `noGRU` (no GRU memory) | 146.1 ± 10.3 | −4.7 (11.3, 0.360) | `ablations/v4.2/noGRU/data/v42_noGRU_paired.txt` |
| 12 | `pred2` (λ_pred 0.2) | 145.6 ± 13.6 | −5.1 (15.9, 0.467) | `ablations/v4.2/pred2/data/v42_pred2_paired.txt` |
| 13 | `pred0` (λ_pred 0) | 145.5 ± 8.1 | −5.2 (10.3, 0.267) | `ablations/v4.2/pred0/data/v42_pred0_paired.txt` |
| 14 | `lmerge` (learned map merge) | 144.5 ± 4.6 | −6.2 (8.7, 0.139) | `ablations/v4.2/lmerge/data/v42_lmerge_paired.txt` |
| 15 | `noMapMem` (no map memory) | 144.5 ± 14.1 | −6.2 (13.9, 0.322) | `ablations/v4.2/noMapMem/data/v42_noMapMem_paired.txt` |
| 16 | v4 (`+v4A_std`, same seeds) | 143.2 ± 10.3 | −7.5 (13.4, 0.230) | `ablations/v4.2/_reference/data/v42_vs_v4_paired.txt` |
| 17 | `noCtxQ` (no teammates' claims in Q) | 142.5 ± 14.6 | −8.2 (16.4, 0.272) | `ablations/v4.2/noCtxQ/data/v42_noCtxQ_paired.txt` |
| 18 | `job0` (λ_job 0) | 141.1 ± 14.4 | −9.7 (13.7, 0.144) | `ablations/v4.2/job0/data/v42_job0_paired.txt` |
| 19 | `pred3` (λ_pred 0.3) | 140.9 ± 10.8 | −9.9 (14.3, 0.151) | `ablations/v4.2/pred3/data/v42_pred3_paired.txt` |
| 20 | `noMap` (no map sharing) | 138.1 ± 10.4 | −12.6 (14.0, 0.077) | `ablations/v4.2/noMap/data/v42_noMap_paired.txt` |
| 21 | `int3` (λ_int 0.3) | 136.0 ± 14.0 | −14.7 (13.8, 0.048) | `ablations/v4.2/int3/data/v42_int3_paired.txt` |
| 22 | `int0` (λ_int 0) | 135.7 ± 15.6 | −15.0 (12.7, 0.034) | `ablations/v4.2/int0/data/v42_int0_paired.txt` |
| 23 | `vdn` (sum instead of the mixer) | 121.8 ± 11.6 | **−29.0** (7.7, 0.0003) | `ablations/v4.2/vdn/data/v42_vdn_paired.txt` |

- Rewards ± std: `v42_{obs02,noCons,lmerge}_compare_S5.txt` in the same folders, section "Same seeds".
- 12 seeds: `+v42A` 144.6 vs `+v4A_std` 134.1, +10.6 (sd 13.9, p 0.023): `results/2026-12-16_v42-seeds12/data/
  v42_12_vs_v4_paired.txt` (was `results_v42/v42_12_vs_v4_paired.txt`).
- Reading: the p-values are uncorrected. After a Holm correction for the 13 campaign arms none is significant (`int0` 0.44,
  `int3` 0.58, `noMap` 0.85; report Part 6.13). With n = 6 only differences of about 9-14 points can reach p < 0.05
  (plan §1.1), so "NOT_WORSE" is not "equal". At 0.2 L, v4.2 equals v4: +0.5 (sd 6.0, p 0.853, same `obs02` file).
- Chain of 2026-12-27 (`flatCert`, `noPred`, `noMem`, `noGRU`, `noMapMem`, `noCtxQ`, `vdn`): only `vdn` is significant (Holm 0.002 over the
  10 arms of the chain). Without the state-conditioned mixer v4.2 does not work. Reading: report Part 6.15.

## The folders
Rule: `results_v42/tr_A_v42_<arm>` → `ablations/v4.2/<arm>/data/tr_A_v42_<arm>` (`reorganize_20261217.py:135-143`); its
loose files `v42_<arm>_{compare_S5,outliers,paired}.txt`, `chain_v42_<arm>.log` → the same folder (`:76`). Every arm:
6 seeds (1001-1011), radius 0.1 L unless named, through `scripts/chain_arm.sh`. Section = section of the plan.

**In the dry run (done or training):**

| Folder | What it holds | What is removed or changed | Config | Plan § |
|---|---|---|---|---|
| `_reference` | `tr_A_v42`, `v42_compare_S5.txt`, `v42_outliers.txt`, `v42_vs_v4_paired.txt`, `chain_v42.log`, `chain_20261214.log` (was `results_v4/`), media `v42_best_policy_seed1009_S5-0.gif` (was `r_evals/`) | nothing: the base run | `dycon42/config/v42.yaml` | 2 |
| `_tables` | `chain_20261217.log`, `chain_v42_K6.log`, `v42_homogeneity.{json,log,txt}` | shared logs and the same-target analysis | | |
| `noCons` | `tr_A_v42_noCons` + tables | the claim exchange (received claims cut; own predictions kept) | `v42_noCons.yaml` (`exchange_claims: false`) | 3.5, 3.7 |
| `lmerge` | `tr_A_v42_lmerge` + tables | the map merge rule "freshest wins" → a learned merge | `v42_lmerge.yaml` (`map_merge: learned`) | 3.3 (a) |
| `obs02` | `tr_A_v42_obs02` + tables, early-eval logs (was `r_evals/`) | the view radius: 0.2 L | `v42_obs02.yaml` (`rho_o_frac: 0.2`) | |
| `noMap` | `tr_A_v42_noMap` + tables | map **sharing**: each agent keeps only its own sightings | `v42_noMap.yaml` (`share_map: false`) | 3.3 (b) |
| `K5` | `tr_A_v42_K5` + tables | 5 rounds per step instead of 3 | `v42_K5.yaml` (`consensus.K: 5`) | 4 |

**Not in the dry run yet (by the same rule):**

| Folder | What is removed or changed | Config | Plan § | When |
|---|---|---|---|---|
| `job0`, `job2`, `job3` | weight of L_job: 0 / 0.2 / 0.3 (default 0.1) | `arms/v42_job{0,2,3}.yaml` | 3.11 | done (campaign 2026-12-17) |
| `pred0`, `pred2`, `pred3` | weight of L_pred (0 = `pi_pred` untrained but active) | `arms/v42_pred{0,2,3}.yaml` | 3.12 | done (campaign 2026-12-17) |
| `int0`, `int2`, `int3` | weight of L_int | `arms/v42_int{0,2,3}.yaml` | 3.13 | done (campaign 2026-12-17) |
| `noGRU` | GRU memory: h zeroed every step (`v4.gru_reset_every: 1`) | `v42_noGRU.yaml` | 3.2 | done (chain 2026-12-27) |
| `noMapMem` | map **memory**: lifetimes 0 (not `noMap`, which cuts sharing) | `v42_noMapMem.yaml` | 3.3 (c) | done (chain 2026-12-27) |
| `noMem` | `noGRU` + `noMapMem` | `v42_noMem.yaml` | 3.14 | done (chain 2026-12-27) |
| `noPred` | teammate predictions (`predict_teammates: false`, `lambda_pred: 0`) | `v42_noPred.yaml` | 3.5 | done (chain 2026-12-27) |
| `flatCert` | the certainty: every claim p = 1, freshest wins | `v42_flatCert.yaml` | 3.6 | done (chain 2026-12-27) |
| `noCtxQ` | `ctx` in the Q-head and in pi* (`q_reads_ctx: false`) | `v42_noCtxQ.yaml` | 3.8, 3.9 | done (chain 2026-12-27) |
| `vdn` | the A-QMIX mixer → sum of Q_i | `v42_vdn.yaml` (`model.mixer: vdn`) | 3.10 | done (chain 2026-12-27) |

Configs are in `dycon42/config/`. Chain arm 1 is v4.3 (`Delta_self` → fixed max rule), in `ablations/v4.3/`. The chain
writes `results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt` (tier list of every arm, Welch vs `tr_A_v42`, plus the paired lines)
and each arm's `v42_<arm>_paired.txt` (`scripts/chain_ablations_20261217.sh:62-87`). Switch code locations:
`dycon42/README.md`, "Ablation switches". Not here: the 12-seed run `+v42A` (`results/2026-12-16_v42-seeds12/data/`),
v4.2 latent (`archive/v5/data/tr_A_v42_latent`), the aborted K6 run and the `probe_lmerge` probe (deleted by the script).
