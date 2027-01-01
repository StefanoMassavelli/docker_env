"""DyCon v4.5, several seeds in parallel: ``python3 -B -m dycon45.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the v4.5 patches: every child runs ``-m dycon45.train`` with
``--config dycon45/config/v45.yaml`` unless ``--config`` is given.
"""
from dycon45.install import install, with_v45_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the v4.5 seeds; returns the exit code of the launcher."""
    return _base.main(with_v45_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
