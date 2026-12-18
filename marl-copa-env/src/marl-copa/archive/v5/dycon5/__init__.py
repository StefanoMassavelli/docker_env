"""ARCHIVED 2026-12-17 (user): DyCon v5 (EB/FL). Frozen, not importable from the project root, not tested. Results in archive/v5/data.

DyCon v5: DyCon v4 without task-specific job rules (user, 2026-12-07).

A separate package over :mod:`dycon4` (which itself patches :mod:`dycon`); nothing in ``dycon/`` or ``dycon4/`` is
edited. The v5 entry modules (``dycon5.train``, ``run_seeds``, ``evaluate``, ``final_eval``, ``periodic_eval``) call
:func:`dycon5.install.install`, which adds the ``v5`` config section, the results root ``results_v5/`` and the
:class:`dycon5.agent.V5Agent` factory. Job modes: ``v5.job_mode = entity`` (EB) or ``latent`` (FL); see
:mod:`dycon5.jobs` and ``dycon5/README.md``.
"""
