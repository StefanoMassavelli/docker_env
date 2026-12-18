"""DyCon v4 training (one seed): ``python3 -B -m dycon4.train --tag TAG --seed 1001 [any dycon.train flag]``.

Exactly :mod:`dycon.train` with the v4 patches (:mod:`dycon4.install`) and, unless ``--config`` is given,
``--config dycon4/config/v4.yaml``. Results: ``<results root>/<TAG>/dycon/seed<S>/`` (:func:`dycon.paths.results_root`).
"""
from dycon4.install import install, with_v4_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one v4 run; returns 0 on success."""
    return _base.main(with_v4_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
