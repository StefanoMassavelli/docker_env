"""DyCon v4.3 training (one seed): ``python3 -B -m dycon43.train --tag TAG --seed 1001 [--config dycon43/config/v43.yaml]``.

Exactly :mod:`dycon.train` with the v4.3 patches (:mod:`dycon43.install`) and, unless ``--config`` is given,
``--config dycon43/config/v43.yaml``.
"""
from dycon43.install import install, with_v43_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one v4.3 run; returns 0 on success."""
    return _base.main(with_v43_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
