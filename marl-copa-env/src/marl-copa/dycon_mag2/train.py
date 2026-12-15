"""Magnet2 training (one seed): ``python3 -B -m dycon_mag2.train --tag TAG --seed 1001 [--config dycon_mag2/config/mag2.yaml]``.

Exactly :mod:`dycon.train` with the Mag2 patches (:mod:`dycon_mag2.install`) and, unless ``--config`` is given,
``--config dycon_mag2/config/mag2.yaml``. Results: ``results_mag2/<TAG>/dycon/seed<S>/``.
"""
from dycon_mag2.install import install, with_mag2_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one Mag2 run; returns 0 on success."""
    return _base.main(with_mag2_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
