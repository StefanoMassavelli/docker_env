"""DyCon v4.5 evaluation of one checkpoint: ``python3 -B -m dycon45.evaluate --checkpoint DIR --scenario_set S5 [...]``.

Exactly :mod:`dycon.evaluate` with the v4.5 patches (the configuration is the checkpoint's own).
"""
from dycon45.install import install

install()

from dycon import evaluate as _base   # noqa: E402


def main(argv=None):
    """Evaluate one checkpoint."""
    return _base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
