"""DyCon_Umbra1 final evaluation of a launch: ``python3 -B -m dycon_umbra1.final_eval --run TAG [--set S5] [--no_gif]``.

Exactly :mod:`dycon.final_eval` on ``results_umbra1/`` with the Umbra1 patches (option-level
policy, navigator, claim round).
"""
import sys

from dycon_umbra1.install import install

install()

from dycon import final_eval as _base   # noqa: E402


def main(argv=None):
    """Launcher (``--run`` / ``--list-runs``) or, with ``--one``, the evaluation of one seed."""
    return _base.main(list(sys.argv[1:] if argv is None else argv))


if __name__ == '__main__':
    raise SystemExit(main())
