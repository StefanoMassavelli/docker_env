# dycon42 changelog

## 6.3.1 (2026-12-15, documentation)
- v4.2 documented as the current DyCon: `docs/TECHNICAL_REPORT.md` §23 (results, homogeneity, cost, the v4
  ablations to repeat), `docs/ALGORITHMS.md` §14, `docs/COMMANDS.md`, `docs/DYCON42_FEASIBILITY.md` §9, this README.
- New measurements: `results_v42/v42_homogeneity.txt` (same-target pairs 0.32; 0.29 on resources against v4's 0.17),
  `r_evals/v5fl_plan_vs_behaviour_20261214/pairs_v42_jobs.log`; early S5 of `tr_A_v42_obs02` seeds 1001 / 1003 (159.7 / 160.1).

## 6.3.0 = v4.2 (2026-12-15)
- **Renamed** after the paired S5 test of the 3-round explicit-job run against v4 on the same 6 seeds
  (`results_v42/v42_vs_v4_paired.txt`: 150.7 vs 143.2, +7.5, p = 0.23, DECISION NOT_WORSE; user rule: rename unless
  significantly worse). DyCon v6 → **v4.2 latent** (latent jobs; tag `tr_A_v42_latent`), v6x → **v4.2** (v4's explicit jobs, 3 fixed rounds; tag `tr_A_v42`), package `dycon6` → `dycon42`, `results_v6` → `results_v42`, config section `v6:` → `v42:` (old configs with `v6:` still load). Names in older text, quotes included, were updated by `scripts/oneoff/rename_v6_to_v42.py`.
- `install.legacy_sections`: a `v6:` section in an old config is read as `v42:`.
## 6.2.0 (2026-12-14)
After the RAM incident (three v4.2 trainings filled the 62 GB host at 10:59, host frozen, hard reboot):
- **Exactly 3 consensus rounds, as v4** (user): `consensus.K: 3`, `v42.fixed_rounds: true` in `config/v42_latent.yaml` and `config/v42.yaml`.
- **Compact replay** (`install.py: compact_window`): every float array of a window is stored as float16, except the
  rewards, the hash seed `s0_jseed` and the step counter. Window: 56 KB → 19.5 KB (v4: 36 KB); a full buffer
  5.6 GB → 2.0 GB.
- `paired.py`: paired t-test of a launch against `+v4A_std` on the same seeds, ending with `DECISION NOT_WORSE|WORSE`.
- Test `TestCompactWindow`.

## 6.1.0 (2026-12-14)
**Requested by the user** (2026-12-13: "a 6 seeds DyCon6 run using explicit jobs like DyCon4, but still with a dynamic
number of rounds").
- **v4.2** (`v42.jobs: explicit`, `explicit.py`, `config/v42.yaml`): the v4.2 latent consensus on v4's five named jobs, v4's
  availability mask and v4's deterministic decoding (greedy matching on the claim table, scout ring). No public decoder.
- `agent.py`: hooks `job_mask`, `mate_targets`, `N_SLOT` and `own_decode(..., C, st)`; with latent jobs they change
  nothing (`job_mask` is None).
- Fix found by the v4.2 GPU check: `L_job` / `L_pred` are restricted to the jobs allowed in the trained logits (a target on
  a job masked in another view of the map gave losses of about 1e7). No effect on v4.2 latent (nothing is masked).
- Chain `scripts/chain_v42_K6.sh` (6 seeds, after the Mag1 12-seed training); tests `tests/test_v42.py` (8).

## 6.0.0 (2026-12-12)
**Requested by the user** (specification "DyCon v4.2 latent: consensus on a per-agent belief row"; corrections of 2026-12-11 and
2026-12-12).
- First version: claim rows with softmax certainty, max fusion per agent, dynamic rounds (standard) and the
  `v42.fixed_rounds` flag, priority tie-break, public decoder, context attention, `L_job` / `L_pred` / `L_int`.
- v4.2 latent strategy recording and GIF (`viz.py`); the problem-3 measure and gate (`homogeneity.py`).
- Chain `scripts/chain_v42_latent.sh`: 12 seeds after the 2026-12-11 campaign, killed after 3 seeds unless the mean same-target
  pairs are at most 0.25.
