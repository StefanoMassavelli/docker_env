"""DyCon v6 training (one seed): ``python3 -B -m dycon6.train --tag TAG --seed 1001 [--config dycon6/config/v6.yaml]``.

Exactly :mod:`dycon.train` with the v6 patches (:mod:`dycon6.install`) and, unless ``--config`` is given,
``--config dycon6/config/v6.yaml``. Results: ``results_v6/<TAG>/dycon/seed<S>/``.
"""
from dycon6.install import install, with_v6_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one v6 run; returns 0 on success."""
    return _base.main(with_v6_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
