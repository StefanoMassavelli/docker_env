"""DyCon v4 live training dashboard: ``python3 -B -u -m dycon4.dashboard [--run TAG] [--port 8088] [--gifs]``.

Exactly :mod:`dycon.dashboard` with the v4 patches (:mod:`dycon4.install`): it reads the v4 results root (:func:`dycon4.install.v4_root`) instead of
the stock one, accepts the ``v4`` config section and builds the v4 agent. Episode GIFs are off unless ``--gifs``
(the renderer and the strategy panels assume 3 latent roles; v4 has 5 job types), as in :mod:`dycon4.final_eval`.
Usually started through :mod:`dycon4.launch_dashboards` / ``dycon4/scripts/dashboard_v4.sh`` (with TensorBoard).
"""
import sys

from dycon4.install import install, v4_root

install()

from dycon import dashboard as _base   # noqa: E402

GIFS = '--gifs'


def point_to_v4():
    """``RESULTS`` and every ``results=`` default of :mod:`dycon.dashboard` -> the v4 results root (idempotent)."""
    old, new = _base.RESULTS, v4_root()
    _base.RESULTS = new
    for f in (_base.latest_launch, _base.train_only_launches, _base.Target.__init__, _base.serve):
        f.__defaults__ = tuple(new if d == old else d for d in f.__defaults__)


def v4_argv(argv):
    """argv with ``--no_gifs`` added unless ``--gifs`` (removed) or ``--no_gifs`` is given."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if GIFS in argv:
        return [a for a in argv if a != GIFS]
    return argv if '--no_gifs' in argv else argv + ['--no_gifs']


point_to_v4()


def main(argv=None):
    """Serve the dashboard of the newest (or the given) v4 launch."""
    return _base.main(v4_argv(argv))


if __name__ == '__main__':
    raise SystemExit(main())
