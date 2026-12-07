"""DyCon v5, several seeds in parallel: ``python3 -B -m dycon5.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the v5 patches: every child runs ``-m dycon5.train`` with
``--config dycon5/config/v5_eb.yaml`` unless ``--config`` is given, and writes to ``results_v5/<TAG>/``.
"""
from dycon5.install import install, with_v5_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the v5 seeds; returns the exit code of the launcher."""
    return _base.main(with_v5_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
