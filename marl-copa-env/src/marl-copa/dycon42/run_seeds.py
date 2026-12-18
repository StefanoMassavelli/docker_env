"""DyCon v4.2, several seeds in parallel: ``python3 -B -m dycon42.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the v42 patches: every child runs ``-m dycon42.train`` with
``--config dycon42/config/v42.yaml`` unless ``--config`` is given, and writes to ``<v4.2 results root>/<TAG>/``
(:func:`dycon42.install.v42_root`).
"""
from dycon42.install import install, with_v42_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the v42 seeds; returns the exit code of the launcher."""
    return _base.main(with_v42_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
