"""DyCon_Umbra1 training (one seed): ``python3 -B -m dycon_umbra1.train --tag TAG --seed 1001 [--config dycon_umbra1/config/umbra1.yaml]``.

Exactly :mod:`dycon.train` with the Umbra1 patches (:mod:`dycon_umbra1.install`) and, unless ``--config`` is given,
``--config dycon_umbra1/config/umbra1.yaml``. Results: ``results_umbra1/<TAG>/dycon/seed<S>/``.
"""
from dycon_umbra1.install import install, with_umbra1_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one Umbra1 run; returns 0 on success."""
    return _base.main(with_umbra1_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
