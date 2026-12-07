"""DyCon v5 periodic evaluation: ``python3 -B -m dycon5.periodic_eval --run TAG [...]`` (:mod:`dycon.periodic_eval`
on ``results_v5/`` with the v5 patches)."""
from dycon5.install import install

install()

from dycon import periodic_eval as _base   # noqa: E402


def main(argv=None):
    """Run the periodic evaluation."""
    return _base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
