"""DyCon_Mag1, several seeds in parallel: ``python3 -B -m dycon_mag1.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the Mag1 patches: every child runs ``-m dycon_mag1.train`` with
``--config dycon_mag1/config/mag1.yaml`` unless ``--config`` is given, and writes to ``results_mag1/<TAG>/``.
"""
from dycon_mag1.install import install, with_mag1_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the Mag1 seeds; returns the exit code of the launcher."""
    return _base.main(with_mag1_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
