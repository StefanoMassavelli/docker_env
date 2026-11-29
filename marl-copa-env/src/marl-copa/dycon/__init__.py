"""DyCon: Dynamic Consensus for role assignment in multi-agent RL.

This package implements the method described in ``01_DyCon_method.md``:
team roles (collect / defend / deliver) are assigned by decentralised
consensus between neighbours instead of by an omniscient coach (COPA).

Layout
------
- ``config``      : YAML with every hyperparameter + loader that logs the
                    flagged ``assumptions:`` block at the start of each run.
- ``env``         : dynamic-team resource-collection environment (subclass
                    of the COPA ``mpe84`` scenario, reward inherited
                    unchanged), stored scenario sets, onboard sensing
                    (observation mode B) and a generic subprocess vector env.
- ``comm``        : radio channel (graph G_t, per-round message drops, delay,
                    message/byte accounting for metric M7).
- ``modules``     : local encoder, plan consensus, DyCon agent and losses.
- ``learner``     : CTDE learner (TD + L_acc + L_MI + L_coh, A-QMIX mixer).
- ``baselines``   : unmodified COPA / A-QMIX agents running on the same env.
- ``metrics``     : M1-M7 and the per-episode event log.
- ``train`` / ``evaluate`` / ``generate_scenarios`` / ``grid_search``: CLIs.

The original COPA code in ``copa/`` and the toolkit in ``support/`` are
imported but never modified, so the existing baselines keep running from the
same repository.
"""
