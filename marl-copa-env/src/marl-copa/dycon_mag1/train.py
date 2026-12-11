"""DyCon_Mag1 training (one seed): ``python3 -B -m dycon_mag1.train --tag TAG --seed 1001 [--config dycon_mag1/config/mag1.yaml]``.

Exactly :mod:`dycon.train` with the Mag1 patches (:mod:`dycon_mag1.install`) and, unless ``--config`` is given,
``--config dycon_mag1/config/mag1.yaml``. Results: ``results_mag1/<TAG>/dycon/seed<S>/``.
"""
from dycon_mag1.install import install, with_mag1_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one Mag1 run; returns 0 on success."""
    return _base.main(with_mag1_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
