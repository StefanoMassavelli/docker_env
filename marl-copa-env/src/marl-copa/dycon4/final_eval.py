"""DyCon v4 final evaluation of a launch: ``python3 -B -m dycon4.final_eval --run TAG [--set S5] [--gif]``.

Exactly :mod:`dycon.final_eval` on ``results_v4/`` (v4 patches). The policy GIF is OFF by default (``--gif``
turns it on): the renderer draws 3 latent roles, v4 has 5 job types.
"""
import sys

from dycon4.install import install

install()

from dycon import final_eval as _base   # noqa: E402


def v4_argv(argv):
    """``--no_gif`` unless ``--gif`` (removed: the base parser does not know it)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--gif' in argv:
        return [a for a in argv if a != '--gif']
    return argv if '--no_gif' in argv else argv + ['--no_gif']


def main(argv=None):
    """Launcher (``--run`` / ``--list-runs``) or, with ``--one``, the evaluation of one seed."""
    return _base.main(v4_argv(argv))


if __name__ == '__main__':
    raise SystemExit(main())
