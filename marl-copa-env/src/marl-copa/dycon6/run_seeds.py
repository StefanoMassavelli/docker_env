"""DyCon v6, several seeds in parallel: ``python3 -B -m dycon6.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the v6 patches: every child runs ``-m dycon6.train`` with
``--config dycon6/config/v6.yaml`` unless ``--config`` is given, and writes to ``results_v6/<TAG>/``.
"""
from dycon6.install import install, with_v6_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the v6 seeds; returns the exit code of the launcher."""
    return _base.main(with_v6_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
