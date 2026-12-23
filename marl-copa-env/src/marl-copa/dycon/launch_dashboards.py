"""Start the DyCon dashboard AND TensorBoard together; stop both on Ctrl+C (task 7).

Usage::

    bash scripts/dashboard.sh [--run TAG] [--logdir DIR] [--port 8088] [--tb_port 6006] [--no_browser]
    bash scripts/dashboard.sh --run TAG/dycon/seed1001   # a single run: its whole launch is shown
    bash scripts/dashboard.sh --train-only       # every --train-only launch: stacked reward charts only

(from the host or inside the container; on the host the script runs this
launcher in the container and opens both pages in the host browser), or
directly inside the container::

    python3 -B -m dycon.launch_dashboards [same options]

* **Ports:** the defaults (``dashboard.port`` = 8088, 6006) or, if busy, the next free
  ones (:func:`free_port`); both URLs are printed and written to
  ``<results root>/.dashboards.json`` (read by the host script to open the browser; results root =
  :func:`dycon.paths.results_root`, ``results/<YYYY-MM-DD>_dycon/data`` unless ``$DYCON_RESULTS_ROOT``).
* **TensorBoard logdir:** ``--logdir`` if given; else ``<results root>/<TAG>`` with
  ``--run``; else the newest DyCon launch, followed like the dashboard does:
  TensorBoard is restarted on the new ``<results root>/<TAG>`` when a new launch starts.
* **Browser:** opened with :mod:`webbrowser` when this machine has one (not
  inside the container: the host script opens it there).
* **Ctrl+C / SIGTERM:** both children get SIGTERM, then SIGKILL after 10 s.
* ``--train-only``: the dashboard opens on its ``/train_only`` page (every ``--train-only``
  launch, one reward chart each); no TensorBoard and no GIF rendering (CPU stays free for training).
* Children are started with argument lists (``subprocess.Popen([...])``), never
  through a shell string.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from dycon import paths

STATE_FILE = '.dashboards.json'


def free_port(preferred, avoid=(), tries=100):
    """``preferred`` if it can be bound, else the next free port (skipping ``avoid``)."""
    for port in range(int(preferred), int(preferred) + tries):
        if port in avoid:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('', port))
                return port
            except OSError:
                continue
    raise RuntimeError('no free port in [%d, %d)' % (preferred, preferred + tries))


def dashboard_cmd(port, tag=None, extra=()):
    """Argument list of the DyCon dashboard (``tag`` = the launch to show, passed as ``--run``)."""
    cmd = [sys.executable, '-B', '-u', '-m', 'dycon.dashboard', '--port', str(port)]
    if tag:
        cmd += ['--run', tag]
    return cmd + list(extra)


def tensorboard_cmd(port, logdir):
    """Argument list of TensorBoard on ``logdir``."""
    return ['tensorboard', '--logdir', str(logdir), '--port', str(port), '--bind_all', '--reload_interval', '15']


def stop(proc, timeout=10.0):
    """SIGTERM, then SIGKILL after ``timeout`` seconds."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def has_browser():
    """Whether :mod:`webbrowser` can open a page here (False in a headless container)."""
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY') or sys.platform == 'darwin'):
        return False
    try:
        webbrowser.get()
        return True
    except webbrowser.Error:
        return False


class Launcher:
    """Owns the two child processes.

    Args:
        results: ``results/`` directory.
        tag / logdir: What to show (see module docstring).
        port / tb_port: Preferred ports.
        dash_cmd / tb_cmd: Command builders (replaced by dummies in tests).
    """
    def __init__(self, results, tag=None, logdir=None, port=8088, tb_port=6006, dash_cmd=dashboard_cmd,
                 tb_cmd=tensorboard_cmd, dash_extra=(), train_only=False):
        """Pick the ports (nothing is started yet). ``train_only``: /train_only page, no TensorBoard."""
        self.results, self.tag, self.logdir = Path(results), tag, Path(logdir) if logdir else None
        self.train_only = bool(train_only)
        self.port = free_port(port)
        self.tb_port = None if self.train_only else free_port(tb_port, avoid={self.port})
        self.dash_cmd, self.tb_cmd, self.dash_extra = dash_cmd, tb_cmd, dash_extra
        self.dash = self.tb = None
        self.tb_dir = None

    def urls(self):
        """``(dashboard URL, TensorBoard URL)`` (``--train-only``: the /train_only page and None)."""
        if self.train_only:
            return 'http://localhost:%d/train_only' % self.port, None
        return 'http://localhost:%d' % self.port, 'http://localhost:%d' % self.tb_port

    def wanted_logdir(self):
        """Directory TensorBoard should show now (None while there is no launch yet)."""
        if self.logdir is not None:
            return self.logdir
        if self.tag:
            return self.results / self.tag
        from dycon.dashboard import latest_launch
        tag, root = latest_launch(self.results, include_train_only=False)     # as the dashboard page
        return Path(root) if root else None

    def start(self):
        """Start the dashboard, TensorBoard (if there is something to show) and write the state file."""
        self.dash = subprocess.Popen(self.dash_cmd(self.port, self.tag, self.dash_extra))
        self.sync_tensorboard()
        dash_url, tb_url = self.urls()
        state = dict(dashboard=dash_url, pid=os.getpid(), started=time.time())
        if tb_url:
            state['tensorboard'] = tb_url
        tmp = self.results / (STATE_FILE + '.tmp')
        self.results.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(state))
        os.replace(tmp, self.results / STATE_FILE)

    def sync_tensorboard(self):
        """(Re)start TensorBoard when the directory to show changed."""
        if self.train_only:
            return False
        want = self.wanted_logdir()
        if want is None or (self.tb is not None and want == self.tb_dir and self.tb.poll() is None):
            return False
        stop(self.tb)
        self.tb = subprocess.Popen(self.tb_cmd(self.tb_port, want))
        self.tb_dir = want
        print('TensorBoard on %s' % want, flush=True)
        return True

    def close(self):
        """Stop both children and remove the state file."""
        stop(self.dash)
        stop(self.tb)
        try:
            (self.results / STATE_FILE).unlink()
        except OSError:
            pass


def main(argv=None):
    """CLI entry point (see module docstring)."""
    paths.setup()
    from dycon.config import load
    cfg = load()
    from dycon.commands import epilog
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=epilog())
    parser.add_argument('--run', help='show this launch: TAG (results/<TAG>) or TAG/<method>/seed<N> (its launch); '
                                      'default: follow the newest launch')
    parser.add_argument('--logdir', type=Path, help='TensorBoard logdir (default: <results root>/<TAG> of the shown launch)')
    parser.add_argument('--port', type=int, default=cfg.dashboard.port, help='preferred dashboard port')
    parser.add_argument('--tb_port', type=int, default=6006, help='preferred TensorBoard port')
    parser.add_argument('--no_browser', action='store_true', help='only print the URLs')
    parser.add_argument('--fps', type=float, help='forwarded to the dashboard')
    parser.add_argument('--fixed_length', action='store_true', help='forwarded to the dashboard')
    parser.add_argument('--no_gifs', action='store_true', help='forwarded to the dashboard')
    parser.add_argument('--train-only', '--train_only', dest='train_only', action='store_true',
                        help='open the page of every --train-only launch (reward charts); no TensorBoard, no GIFs')
    args = parser.parse_args(argv)
    extra = (['--fps', str(args.fps)] if args.fps else []) + (['--fixed_length'] if args.fixed_length else []) + \
        (['--no_gifs'] if args.no_gifs or args.train_only else [])
    from dycon.dashboard import launch_of
    launcher = Launcher(paths.results_root('dycon'), launch_of(args.run) if args.run else None, args.logdir,
                        args.port, args.tb_port, dash_extra=extra, train_only=args.train_only)

    def on_signal(signum, frame):
        """SIGTERM behaves like Ctrl+C."""
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_signal)
    launcher.start()
    dash_url, tb_url = launcher.urls()
    print('=' * 70)
    print('DyCon dashboard : %s' % dash_url)
    if tb_url:
        print('TensorBoard     : %s%s' % (tb_url, '' if launcher.tb else '   (starts with the first launch)'))
        print('Ctrl+C stops both.')
    else:
        print('Train-only runs: reward charts of every --train-only launch (no TensorBoard, no GIFs). Ctrl+C stops it.')
    print('=' * 70, flush=True)
    if not args.no_browser and has_browser():
        webbrowser.open(dash_url)
        if tb_url:
            webbrowser.open(tb_url)
    try:
        while True:
            time.sleep(5)
            if launcher.dash.poll() is not None:
                print('The dashboard exited (code %s); stopping.' % launcher.dash.returncode, flush=True)
                return 1
            launcher.sync_tensorboard()              # follows a new launch / restarts a crashed TensorBoard
    except KeyboardInterrupt:
        print('\nStopping the dashboard and TensorBoard...', flush=True)
        return 0
    finally:
        launcher.close()


if __name__ == '__main__':
    raise SystemExit(main())
