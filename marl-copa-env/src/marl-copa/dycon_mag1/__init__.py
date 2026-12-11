"""DyCon_Mag1: MAGNET on the DyCon v5 entity-based machinery (user, 2026-12-11; design docs/MAGNET_IMPLEMENTATION.md).

A patch layer over :mod:`dycon5` (and so :mod:`dycon4` / :mod:`dycon`); nothing in those packages is edited. Each agent
keeps a per-entity importance copy ``u``, negotiates claim rows (v5 EB plan, one column per map slot) over the radio,
builds a personal potential field ``Phi_i`` from importance x skill-shaped amplitudes and the others' claims, sets its
own claim row from the field, and acts on the field's descent: ``Q_i(a) = -beta dPhi_i(a) + gamma rho(...)_a``.
Entry modules: ``dycon_mag1.train``, ``run_seeds``, ``final_eval``, ``evaluate``, ``periodic_eval``. Results:
``results_mag1/``. Main arm only (the M0 scripted gate and the ablation arms of the design document are deferred).
"""
