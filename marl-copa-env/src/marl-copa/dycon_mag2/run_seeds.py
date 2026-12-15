"""Magnet2, several seeds in parallel: ``python3 -B -m dycon_mag2.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the Mag2 patches: every child runs ``-m dycon_mag2.train`` with
``--config dycon_mag2/config/mag2.yaml`` unless ``--config`` is given, and writes to ``results_mag2/<TAG>/``.
"""
from dycon_mag2.install import install, with_mag2_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the Mag2 seeds; returns the exit code of the launcher."""
    return _base.main(with_mag2_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
