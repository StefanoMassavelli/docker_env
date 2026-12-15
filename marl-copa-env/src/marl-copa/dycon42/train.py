"""DyCon v4.2 training (one seed): ``python3 -B -m dycon42.train --tag TAG --seed 1001 [--config dycon42/config/v42_latent.yaml]``.

Exactly :mod:`dycon.train` with the v42 patches (:mod:`dycon42.install`) and, unless ``--config`` is given,
``--config dycon42/config/v42_latent.yaml``. Results: ``results_v42/<TAG>/dycon/seed<S>/``.
"""
from dycon42.install import install, with_v42_config

install()

from dycon import train as _base   # noqa: E402


def main(argv=None):
    """Train one v42 run; returns 0 on success."""
    return _base.main(with_v42_config(argv))


if __name__ == '__main__':
    raise SystemExit(main())
