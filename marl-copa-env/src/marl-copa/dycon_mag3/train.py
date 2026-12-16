"""Magnet3 training (one seed): ``python3 -B -m dycon_mag3.train --tag TAG --seed 1001 [--config dycon_mag3/config/mag3.yaml]``.

Exactly :mod:`dycon.train` with the Mag3 patches (:mod:`dycon_mag3.install`) and, unless ``--config`` is given,
``--config dycon_mag3/config/mag3.yaml``. Results: ``results_mag3/<TAG>/dycon/seed<S>/``.
"""
from dycon_mag3.install import install, with_mag3_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one Mag3 run; returns 0 on success."""
    return _base.main(with_mag3_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
