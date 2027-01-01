"""DyCon v4.6, several seeds in parallel: ``python3 -B -m dycon46.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the v4.6 patches: every child runs ``-m dycon46.train`` with
``--config dycon46/config/v46.yaml`` unless ``--config`` is given.
"""
from dycon46.install import install, with_v46_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the v4.6 seeds; returns the exit code of the launcher."""
    return _base.main(with_v46_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
