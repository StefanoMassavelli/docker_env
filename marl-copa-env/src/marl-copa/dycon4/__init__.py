"""DyCon v4: consensus on interchangeable job types with an explicit, shared landmark map (user, 2026-11-25).

A separate package: nothing in ``dycon/`` is modified. The v4 entry modules (``dycon4.train``,
``dycon4.run_seeds``, ``dycon4.evaluate``, ``dycon4.final_eval``, ``dycon4.periodic_eval``) call
:func:`dycon4.install.install` on import, which plugs the v4 agent into the unchanged DyCon trainer /
evaluator and sends every v4 result to ``<results root>/<TAG>/`` (:func:`dycon.paths.results_root`). Importing this package has no side effects.

Design and commands: ``dycon4/README.md``.
"""
__version__ = '4.0.0'
