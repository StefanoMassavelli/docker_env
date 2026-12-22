"""DyCon v4.4 final evaluation of a launch: ``python3 -B -m dycon44.final_eval --run TAG [--set S5] [--no_gif]``.

Exactly :mod:`dycon.final_eval` with the v4.4 patches.
"""
import sys

from dycon44.install import install

install()

from dycon import final_eval as _base   # noqa: E402


def main(argv=None):
    """Launcher (``--run`` / ``--list-runs``) or, with ``--one``, the evaluation of one seed."""
    return _base.main(list(sys.argv[1:] if argv is None else argv))


if __name__ == '__main__':
    raise SystemExit(main())
