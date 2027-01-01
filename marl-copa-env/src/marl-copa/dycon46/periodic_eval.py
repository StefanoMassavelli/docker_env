"""DyCon v4.6 periodic evaluation: ``python3 -B -m dycon46.periodic_eval --run TAG [...]`` (:mod:`dycon.periodic_eval`
with the v4.6 patches)."""
from dycon46.install import install

install()

from dycon import periodic_eval as _base   # noqa: E402


def main(argv=None):
    """Run the periodic evaluation."""
    return _base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
