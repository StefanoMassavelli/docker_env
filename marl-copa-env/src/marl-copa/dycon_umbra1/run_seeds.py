"""DyCon_Umbra1, several seeds in parallel: ``python3 -B -m dycon_umbra1.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the Umbra1 patches: every child runs ``-m dycon_umbra1.train`` with
``--config dycon_umbra1/config/umbra1.yaml`` unless ``--config`` is given, and writes to ``results_umbra1/<TAG>/``.
"""
from dycon_umbra1.install import install, with_umbra1_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the Umbra1 seeds; returns the exit code of the launcher."""
    return _base.main(with_umbra1_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
