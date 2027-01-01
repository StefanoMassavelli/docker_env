# dycon42 changelog

## 2027-01-01
- Mode B with `--ego` (2027-01-01): the encoder reads the sensor tokens. Mode A is unchanged, never trained in mode B.

## 6.4.0 (2026-12-17/18): self-contained, seven ablation switches, new results root
**Requested by the user** (2026-12-17): archive v5, remove Mag, repeat the v4 learning-layer ablations on v4.2, one
dated results layout. Every default keeps v4.2 unchanged, with the same seeded weights (`tests/test_v42_ablations.py`).
- **v5 parts absorbed:** `v5_agent.py` (the constructor of the archived `archive/v5/dycon5/agent.py`, same module
  order, so the same initial weights and checkpoint keys) and `jobs.py` (from `archive/v5/dycon5/jobs.py`: map-slot
  presence, target features, job exploration, the latent decoder's parameters). The `v5:` section moved into
  `config/defaults.yaml`. dycon42 no longer imports `dycon5`; a v5-only config is refused (`install.py:158`).
- **Mag1 part absorbed:** the intent recorder of the deleted `dycon_mag1` (`L_int` labels) is `install.py: IntentRecorder`
  (`install.py:12-14`, `install.py:179`).
- **v4.2 latent archived with v5:** `config/v42_latent.yaml` -> `archive/v5/v42_latent.yaml`, `tests/test_v42_latent.py`
  -> `archive/v5/test_v42_latent.py`, `scripts/chain_v42_latent.sh` -> `archive/v5/chain_v42_latent.sh`;
  `v42.jobs: latent` is refused (`agent.py:435-436`). `V42LatentAgent` stays as the base class of `V42Agent`.
- **Seven ablation arms** (configs `config/v42_<arm>.yaml`, chain `scripts/chain_ablations_20261217.sh`):
  noGRU (`v4.gru_reset_every: 1`, also cuts `h_prev` in `pi_self` / `Delta_self`, `agent.py:210-213`), noMapMem
  (`v4.ttl_resource / ttl_invader / ttl_absent: 0`), noMem (both), noPred (`v42.predict_teammates: false`), flatCert
  (`v42.certainty: flat`), noCtxQ (`v42.q_reads_ctx: false`), vdn (`model.mixer: vdn`, `dycon/learner.py:76-80`).
  New keys and their meaning: `config/defaults.yaml` (`predict_teammates`, `certainty`, `q_reads_ctx`). Tests
  `tests/test_v42_ablations.py` (13), shared helpers `tests/common.py`.
- **Results root:** new runs go to `$DYCON_RESULTS_ROOT`, else `results/<YYYY-MM-DD>_v4.2/data`
  (`install.py:55-58`, `dycon.paths.results_root`; was `results_v42/`); other tags are found with
  `dycon.paths.find_run`. Tests `tests/test_v42_paths.py` (2).
- **Chains removed** (git history): `scripts/chain_v42_12.sh`, `scripts/chain_v42_K6.sh`, `scripts/chain_v42_obs02.sh`;
  arms now run through `scripts/chain_arm.sh` (repository root).
- DyCon v4.3 (`dycon43/`) is a patch layer over this package; nothing here was edited for it.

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
