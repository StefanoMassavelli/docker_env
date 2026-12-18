> **ARCHIVED 2026-12-17 (user): DyCon v5 (EB/FL). Frozen, not importable from the project root, not tested. Results in archive/v5/data.**

# DyCon v5: DyCon v4 without task-specific job rules

**Idea (user, 2026-12-07):** v4 hard-codes its job layer for this task (5 named jobs, per-job availability rules, 12 hand features, per-job decoding). v5 replaces exactly that with generic parts and keeps everything else from v4.

**Two modes**, selected by `v5.job_mode` in the config:

| | Entity-based (EB) `v5_eb.yaml` | Fully latent (FL) `v5_fl.yaml` |
|---|---|---|
| Jobs | the 8 map slots ("serve slot k") | 5 unnamed jobs |
| Availability | slot known and present in the agent's map | always |
| Scorer features | distance to the slot, its age and presence, slot one-hot, held item | job one-hot, held item, position |
| Target | the slot's position | learned pointer over the 8 map entries |

**Kept from v4:** encoder, rule-based map and ψ, consensus (warm start, K rounds, map merge), GRU, Q-head on `[h; z; τ]`, value-guided job loss, job exploration, the consensus-timing and memory switches.

**Commands** (inside the container, from `/root/marl-copa`):

| What | Command |
|---|---|
| Train seeds (EB by default) | `python3 -B -m dycon5.run_seeds --tag T --seeds 1001 1005 1007 --max_parallel 3` |
| Train FL | add `--config dycon5/config/v5_fl.yaml` |
| Final evaluation | `python3 -B -m dycon5.final_eval --run T --set S5` |
| Tests | `python3 -B -m unittest discover -s dycon5/tests -t .` |

Results go to `results_v5/<TAG>/` (git-ignored). Math: `docs/ALGORITHMS.md` §10. History: `CHANGELOG.md`.
