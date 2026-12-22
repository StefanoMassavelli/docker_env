"""DyCon v4.4 training (one seed): ``python3 -B -m dycon44.train --tag TAG --seed 1001 [--config dycon44/config/v44_rule.yaml]``.

Exactly :mod:`dycon.train` with the v4.4 patches (:mod:`dycon44.install`) and, unless ``--config`` is given,
``--config dycon44/config/v44_rule.yaml``.
"""
from dycon44.install import install, with_v44_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one v4.4 run; returns 0 on success."""
    return _base.main(with_v44_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
