"""Magnet3, several seeds in parallel: ``python3 -B -m dycon_mag3.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the Mag3 patches: every child runs ``-m dycon_mag3.train`` with
``--config dycon_mag3/config/mag3.yaml`` unless ``--config`` is given, and writes to ``results_mag3/<TAG>/``.
"""
from dycon_mag3.install import install, with_mag3_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the Mag3 seeds; returns the exit code of the launcher."""
    return _base.main(with_mag3_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
