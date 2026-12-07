"""DyCon v5 training (one seed): ``python3 -B -m dycon5.train --tag TAG --seed 1001 [--config dycon5/config/v5_fl.yaml]``.

Exactly :mod:`dycon.train` with the v5 patches (:mod:`dycon5.install`) and, unless ``--config`` is given,
``--config dycon5/config/v5_eb.yaml`` (entity jobs). Results: ``results_v5/<TAG>/dycon/seed<S>/``.
"""
from dycon5.install import install, with_v5_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one v5 run; returns 0 on success."""
    return _base.main(with_v5_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
