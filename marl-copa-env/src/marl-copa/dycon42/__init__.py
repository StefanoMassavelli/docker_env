"""DyCon v4.2: consensus on per-agent belief rows (user, 2026-12-11/12; design docs/DYCON42_FEASIBILITY.md).

A patch layer over :mod:`dycon5` (and so :mod:`dycon4` / :mod:`dycon`); nothing in those packages is edited by the
patches. Each agent holds a claim row (for every agent: latent job + softmax certainty + claimant), fuses the claims it
receives by the maximum per agent over dynamic consensus rounds (until nobody changes; cap ``consensus.K``), responds
with its own job to what the others intend, and acts on the agreed own job through a public decoder.
Entry modules: ``dycon42.train``, ``run_seeds``, ``final_eval``, ``evaluate``, ``periodic_eval``. Results: ``results_v42/``.
"""
