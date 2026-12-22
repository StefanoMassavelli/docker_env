"""DyCon v4.4, several seeds in parallel: ``python3 -B -m dycon44.run_seeds --tag TAG [--seeds ...] [flags]``.

Exactly :mod:`dycon.run_seeds` with the v4.4 patches: every child runs ``-m dycon44.train`` with
``--config dycon44/config/v44_rule.yaml`` unless ``--config`` is given.
"""
from dycon44.install import install, with_v44_config

install()

from dycon import run_seeds as _base   # noqa: E402


def main(argv=None):
    """Launch the v4.4 seeds; returns the exit code of the launcher."""
    return _base.main(with_v44_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
