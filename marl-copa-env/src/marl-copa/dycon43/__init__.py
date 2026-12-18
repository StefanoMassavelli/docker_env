"""DyCon v4.3 (user 2026-12-17): v4.2 on explicit jobs with the consensus as a set rule, not learned.

A patch layer over :mod:`dycon42` (nothing there is edited). Learned: the round-0 proposals (own job and predictions
of the teammates, with their softmax certainties), the encoder, the GRU, the context and the Q head. Set rule: in each
of the fixed ``consensus.K`` = 3 rounds every agent sends its claim table and keeps, per agent column, the maximum
under a fixed total order (:mod:`dycon43.consensus`, with the convergence theorem; freshness first since the user's
decision of 2026-12-18: key ``(-age, p, claimant priority, claimant index, job)``). v4.2's learned response
``Delta_self`` is removed (:mod:`dycon43.agent`).
Entry modules: ``dycon43.train``, ``run_seeds``, ``final_eval``, ``evaluate``, ``periodic_eval``.
Config: ``dycon43/config/v43.yaml``. Results: :func:`dycon.paths.results_root` ``('v4.3')``.
"""
