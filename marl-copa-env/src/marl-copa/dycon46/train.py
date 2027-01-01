"""DyCon v4.6 training (one seed): ``python3 -B -m dycon46.train --tag TAG --seed 1001 [--config dycon46/config/v46.yaml]``.

Exactly :mod:`dycon.train` with the v4.6 patches (:mod:`dycon46.install`) and, unless ``--config`` is given,
``--config dycon46/config/v46.yaml``.
"""
from dycon46.install import install, with_v46_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one v4.6 run; returns 0 on success."""
    return _base.main(with_v46_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
