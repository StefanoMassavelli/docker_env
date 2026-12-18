"""DyCon v4 final evaluation of a launch: ``python3 -B -m dycon4.final_eval --run TAG [--set S5] [--no_gif]``.

Exactly :mod:`dycon.final_eval` on the v4 results root (v4 patches; other tags via :func:`dycon.paths.find_run`). The policy GIF is ON by default again since
2026-12-07: the renderer labels the agents with the 5 v4 job names (:func:`dycon.strategy.job_names`). ``--no_gif``
turns it off; ``--gif`` is still accepted (ignored).
"""
import sys

from dycon4.install import install

install()

from dycon import final_eval as _base   # noqa: E402


def v4_argv(argv):
    """The arguments for the base parser: ``--gif`` (the old opt-in, now the default) is removed."""
    argv = list(sys.argv[1:] if argv is None else argv)
    return [a for a in argv if a != '--gif']


def main(argv=None):
    """Launcher (``--run`` / ``--list-runs``) or, with ``--one``, the evaluation of one seed."""
    return _base.main(v4_argv(argv))


if __name__ == '__main__':
    raise SystemExit(main())
