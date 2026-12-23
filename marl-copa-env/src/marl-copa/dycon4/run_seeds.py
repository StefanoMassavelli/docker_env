"""DyCon v4, several seeds in parallel: ``python3 -B -m dycon4.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` (5 seeds of the config, at most 5 at a time) with the v4 patches
(:mod:`dycon4.install`): every child runs ``-m dycon4.train`` with ``--config dycon4/config/v4.yaml`` (unless
``--config`` is given) and writes to ``<results root>/<TAG>/`` (:func:`dycon.paths.results_root`).
"""
from dycon4.install import install, with_v4_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the v4 seeds; returns the exit code of the launcher."""
    return _base.main(with_v4_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
