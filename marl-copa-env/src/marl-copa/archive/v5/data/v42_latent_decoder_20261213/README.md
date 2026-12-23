# v4.2 latent: does the public decoder send different jobs to the same target? (2026-12-13)

**Script:** `decoder_check.py`, inside the container: `python3 -B r_evals/v42_latent_decoder_20261213/decoder_check.py seed1001 seed1003 seed1005`.
**Method:** the replays of the gate (greedy, first 10 S5 scenarios, `best_val`). The decoder's job → map-entry choice for all 5 jobs is captured from `own_decode`.
**Free pairs:** both agents alive and not carrying. Pairs are pooled over steps, so `target_pair_same` differs slightly from the gate's mean over steps.
**Raw numbers:** `decoder_check.json`.

| | seed1001 | seed1003 | seed1005 |
|---|---|---|---|
| Same-target free pairs | 0.48 | 0.47 | 0.58 |
| … of which with **different** jobs | 0.52 | 0.39 | 0.43 |
| P(same target \| different jobs) | 0.36 | 0.29 | 0.41 |
| P(same target \| same job) | 0.73 | 0.81 | 0.83 |
| Distinct entries the 5 jobs decode to (per agent and step) | 1.93 | 2.03 | 1.87 |
| All 5 jobs → one entry | 0.12 | 0.12 | 0.18 |
| Shared target = home | 0.60 | 0.62 | 0.49 |
| Shared target = resource | 0.39 | 0.33 | 0.47 |
| Shared target = invader | 0.01 | 0.05 | 0.03 |
| Same-target pairs the 2nd agent could have avoided (another of its jobs decodes elsewhere) | 0.72 | 0.71 | 0.65 |
| Free-agent steps targeting home (job use × job → kind) | ≈ 0.47 | ≈ 0.48 | ≈ 0.43 |

Job → kind of decoded entry (rows = jobs 0–4; columns home / resource / invader):
- seed1001: home, home, resource, resource, home
- seed1003: home, resource, resource, home, home
- seed1005: resource, home, resource, home, home
