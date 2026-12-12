# dycon6: DyCon v6, consensus on per-agent belief rows

Design, implementation notes and results: `docs/DYCON6_FEASIBILITY.md`. Algorithm summary: `docs/ALGORITHMS.md` §13.

**What it is.** DyCon v5 FL with the plan replaced:
- every agent holds a **claim row**: for each agent, a latent job and its certainty (the claimant's softmax
  probability at T = 1);
- claims are fused **per agent by the maximum** over **dynamic consensus rounds**: an agent sends only when its row
  changed, and the step's consensus ends when nobody sends (cap `consensus.K` = 6). `v6.fixed_rounds: true` gives a
  fixed number of rounds instead;
- the agent responds with its own job to what the others intend; a more certain teammate can decide its job;
- a **public decoder** turns any agent's job into a target from data every holder has.

Mode A only. A patch layer over `dycon5` (`dycon6/install.py`); results go to `results_v6/`.

| Command (inside the container, from `/root/marl-copa`) | What it does |
|---|---|
| `python3 -B -m dycon6.train --tag TAG --seed 1001` | train one seed (`--config dycon6/config/v6.yaml` by default) |
| `python3 -B -m dycon6.run_seeds --tag TAG --seeds 1001 1003 --max_parallel 3` | several seeds |
| `python3 -B -m dycon6.final_eval --run TAG/dycon/seed1001 --set S5 --no_gif` | final evaluation |
| `python3 -B -m dycon6.homogeneity --root results_v6 --tag TAG --gate 0.25` | problem-3 measure (same-target pairs) and gate |
| `python3 -B -m unittest discover -s dycon6/tests -t .` | tests |
| `bash dycon6/scripts/chain_v6.sh` | the 12-seed chain with the 3-seed gate (see `docs/COMMANDS.md`) |

**Strategy matrix:** recorded at every checkpoint; dashboard `/strategy`, "Matrix (DyCon v6)". Each cell is one claim:
- the job number;
- its certainty (the colour fades to grey as it falls);
- a small square for the map entry the job points to.

The diagonal is the job the agent will do, always at 100 %, with "←l" when teammate l's claim decided it.
