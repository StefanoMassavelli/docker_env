"""DyCon v4.2 final evaluation of a launch: ``python3 -B -m dycon42.final_eval --run TAG [--set S5] [--no_gif]``.

Exactly :mod:`dycon.final_eval` on the v4.2 results root with the v42 patches (claim tables,
latent jobs labelled by index).
"""
import sys

from dycon42.install import install

install()

from dycon import final_eval as _base   # noqa: E402


def main(argv=None):
    """Launcher (``--run`` / ``--list-runs``) or, with ``--one``, the evaluation of one seed."""
    return _base.main(list(sys.argv[1:] if argv is None else argv))


if __name__ == '__main__':
    raise SystemExit(main())
