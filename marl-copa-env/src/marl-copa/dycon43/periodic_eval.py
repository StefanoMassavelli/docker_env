"""DyCon v4.3 periodic evaluation: ``python3 -B -m dycon43.periodic_eval --run TAG [...]`` (:mod:`dycon.periodic_eval`
with the v4.3 patches)."""
from dycon43.install import install

install()

from dycon import periodic_eval as _base   # noqa: E402


def main(argv=None):
    """Run the periodic evaluation."""
    return _base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
