# dycon42: DyCon v4.2 latent, consensus on per-agent belief rows

**Renamed 2026-12-15 (user):** DyCon v6 → **v4.2 latent** (latent jobs; tag `tr_A_v42_latent`), v6x → **v4.2** (v4's explicit jobs, 3 fixed rounds; tag `tr_A_v42`), package `dycon6` → `dycon42`, `results_v6` → `results_v42`, config section `v6:` → `v42:` (old configs with `v6:` still load). Names in older text, quotes included, were updated by `scripts/oneoff/rename_v6_to_v42.py`.
Design, implementation notes and results: `docs/DYCON42_FEASIBILITY.md`. Algorithm summary: `docs/ALGORITHMS.md` §13.

**What it is.** DyCon v5 FL with the plan replaced:
- every agent holds a **claim row**: for each agent, a latent job and its certainty (the claimant's softmax
  probability at T = 1);
- claims are fused **per agent by the maximum** over **dynamic consensus rounds**: an agent sends only when its row
  changed, and the step's consensus ends when nobody sends (cap `consensus.K` = 6). `v42.fixed_rounds: true` gives a
  fixed number of rounds instead;
- the agent responds with its own job to what the others intend; a more certain teammate can decide its job;
- a **public decoder** turns any agent's job into a target from data every holder has.

Mode A only. A patch layer over `dycon5` (`dycon42/install.py`); results go to `results_v42/`.

| Command (inside the container, from `/root/marl-copa`) | What it does |
|---|---|
| `python3 -B -m dycon42.train --tag TAG --seed 1001` | train one seed (`--config dycon42/config/v42_latent.yaml` by default) |
| `python3 -B -m dycon42.run_seeds --tag TAG --seeds 1001 1003 --max_parallel 3` | several seeds |
| `python3 -B -m dycon42.final_eval --run TAG/dycon/seed1001 --set S5 --no_gif` | final evaluation |
| `python3 -B -m dycon42.homogeneity --root results_v42 --tag TAG --gate 0.25` | problem-3 measure (same-target pairs) and gate |
| `python3 -B -m unittest discover -s dycon42/tests -t .` | tests |
| `bash dycon42/scripts/chain_v42_latent.sh` | the 12-seed chain with the 3-seed gate (see `docs/COMMANDS.md`) |

**Strategy matrix:** recorded at every checkpoint; dashboard `/strategy`, "Matrix (DyCon v4.2 latent)". Each cell is one claim:
- the job number;
- its certainty (the colour fades to grey as it falls);
- a small square for the map entry the job points to.

The diagonal is the job the agent will do, always at 100 %, with "←l" when teammate l's claim decided it.

## v4.2: explicit jobs (2026-12-14)
`--config dycon42/config/v42.yaml` (`v42.jobs: explicit`, `dycon42/explicit.py`). The same consensus (claim rows, softmax
certainty, max fusion, dynamic rounds), but on v4's five named jobs: harvest red / green / blue, intercept, scout.
- Only available jobs can be claimed (v4's mask: a known resource of the colour, a known invader; scout always).
- The own target is v4's rule on the claim table: two agents claimed on the same colour take different resources
  (greedy matching), scouts spread on the guard ring.
- Chain: `bash dycon42/scripts/chain_v42_K6.sh` (6 seeds, `results_v42/tr_A_v42_K6`). Tests: `python3 -B -m unittest dycon42.tests.test_v42`.
