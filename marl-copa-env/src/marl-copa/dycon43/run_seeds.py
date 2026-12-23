"""DyCon v4.3, several seeds in parallel: ``python3 -B -m dycon43.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the v4.3 patches: every child runs ``-m dycon43.train`` with
``--config dycon43/config/v43.yaml`` unless ``--config`` is given.
"""
from dycon43.install import install, with_v43_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the v4.3 seeds; returns the exit code of the launcher."""
    return _base.main(with_v43_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
