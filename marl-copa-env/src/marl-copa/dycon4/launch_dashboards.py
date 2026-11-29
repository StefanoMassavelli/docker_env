"""DyCon v4 dashboard + TensorBoard: ``python3 -B -u -m dycon4.launch_dashboards [--run TAG] [--no_browser]``.

Exactly :mod:`dycon.launch_dashboards` with the v4 patches: the launcher follows the launches in ``results_v4/``
(TensorBoard on ``results_v4/<TAG>``, state file ``results_v4/.dashboards.json``) and starts
``-m dycon4.dashboard`` instead of ``-m dycon.dashboard``. Host wrapper: ``dycon4/scripts/dashboard_v4.sh``.
"""
import sys

from dycon4.install import install, v4_root

install()

from dycon import launch_dashboards as _base   # noqa: E402


def dashboard_cmd(port, tag=None, extra=()):
    """Argument list of the v4 dashboard (``tag`` = the launch to show, passed as ``--run``)."""
    cmd = [sys.executable, '-B', '-u', '-m', 'dycon4.dashboard', '--port', str(port)]
    if tag:
        cmd += ['--run', tag]
    return cmd + list(extra)


class Launcher(_base.Launcher):
    """:class:`dycon.launch_dashboards.Launcher` on ``results_v4/`` (whatever results folder it is given)."""
    def __init__(self, results, *args, **kwargs):
        """Same arguments; ``results`` is replaced by ``results_v4/``."""
        kwargs.setdefault('dash_cmd', dashboard_cmd)
        super().__init__(v4_root(), *args, **kwargs)


def point_to_v4():
    """Patch the launcher module (idempotent)."""
    _base.dashboard_cmd = dashboard_cmd
    _base.Launcher = Launcher


point_to_v4()


def main(argv=None):
    """Start the v4 dashboard and TensorBoard; Ctrl+C stops both."""
    return _base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
