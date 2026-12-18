"""DyCon v4.2 periodic evaluation: ``python3 -B -m dycon42.periodic_eval --run TAG [...]`` (:mod:`dycon.periodic_eval`
on the v4.2 results root with the v42 patches)."""
from dycon42.install import install

install()

from dycon import periodic_eval as _base   # noqa: E402


def main(argv=None):
    """Run the periodic evaluation."""
    return _base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
