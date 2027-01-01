"""DyCon v4.5 training (one seed): ``python3 -B -m dycon45.train --tag TAG --seed 1001 [--config dycon45/config/v45.yaml]``.

Exactly :mod:`dycon.train` with the v4.5 patches (:mod:`dycon45.install`) and, unless ``--config`` is given,
``--config dycon45/config/v45.yaml``.
"""
from dycon45.install import install, with_v45_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one v4.5 run; returns 0 on success."""
    return _base.main(with_v45_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
