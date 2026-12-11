"""DyCon_Umbra1 evaluation of one checkpoint: ``python3 -B -m dycon_umbra1.evaluate --checkpoint DIR --scenario_set S5 [...]``.

Exactly :mod:`dycon.evaluate` with the Umbra1 patches (the configuration is the checkpoint's own).
"""
from dycon_umbra1.install import install

install()

from dycon import evaluate as _base   # noqa: E402


def main(argv=None):
    """Evaluate one checkpoint."""
    return _base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
