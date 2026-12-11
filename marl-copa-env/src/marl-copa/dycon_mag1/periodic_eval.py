"""DyCon_Mag1 periodic evaluation: ``python3 -B -m dycon_mag1.periodic_eval --run TAG [...]`` (:mod:`dycon.periodic_eval`
on ``results_mag1/`` with the Mag1 patches)."""
from dycon_mag1.install import install

install()

from dycon import periodic_eval as _base   # noqa: E402


def main(argv=None):
    """Run the periodic evaluation."""
    return _base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
