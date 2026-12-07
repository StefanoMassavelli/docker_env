# DyCon v5 changelog

## 5.0.0: first version (2026-12-07)
**Requested by the user:** "DyCon v5: implement the idea (no task-specific parts), everything else keep from v4"; both versions of the idea, behind a flag.

**Package `dycon5/`** over `dycon4/` (neither `dycon/` nor `dycon4/` is edited):
- `install.py`: the `v5` config section, results root `results_v5/`, the `V5Agent` factory, child commands `-m dycon5.*`;
- `jobs.py`: the job layer (EB / FL availability, generic features, slot targets, `LatentDecoder`, generic job exploration);
- `agent.py`: `V5Agent`, v4's step with the job layer replaced;
- entry modules `train`, `run_seeds`, `final_eval`, `evaluate`, `periodic_eval`;
- configs `config/defaults.yaml`, `config/v5_eb.yaml` (entity jobs, m = 8), `config/v5_fl.yaml` (latent jobs, m = 5).

**One switch, no speed cost:** `v5.job_mode` only selects which small modules are built; the forward step is within 1.5× of v4 on the CPU in both modes (tested), so no separate `v5.EB` / `v5.FL` branches were needed.

**Tests:** `tests/test_v5.py`: slot targets and availability (EB); decoder points only at known entries and receives a gradient (FL); both modes' forward step and refusals; factory and child-command rewrite; speed against v4; a short CPU training of each mode (TD and `L_job` finite).

**Not trained yet:** a training chain (6 seeds per mode) waits for the user's go.
