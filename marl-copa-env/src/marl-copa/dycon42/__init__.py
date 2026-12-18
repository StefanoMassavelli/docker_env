"""DyCon v4.2: consensus on per-agent belief rows (user, 2026-12-11/12; design docs/DYCON42_FEASIBILITY.md).

A patch layer over :mod:`dycon4` (and so :mod:`dycon`); nothing in those packages is edited by the patches. Since
2026-12-17 (user) independent of the archived v5 (``archive/v5/``): the parts of v5 it builds on are
:mod:`dycon42.jobs` and :mod:`dycon42.v5_agent`. Each agent holds a claim row (for every agent: one of v4's five jobs +
softmax certainty + claimant), fuses the claims it receives by the maximum per agent over the consensus rounds (dynamic
or fixed, cap ``consensus.K``), responds with its own job to what the others intend, and acts on the agreed own job
through v4's decoding rule (:mod:`dycon42.explicit`).
Entry modules: ``dycon42.train``, ``run_seeds``, ``final_eval``, ``evaluate``, ``periodic_eval``.
Results: ``$DYCON_RESULTS_ROOT`` or ``results/<date>_v4.2/data`` (:func:`dycon42.install.v42_root`).
"""
