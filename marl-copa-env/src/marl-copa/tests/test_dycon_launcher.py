"""Tests of the one-command launcher (task 7, dycon/launch_dashboards.py).

Dummy ``python -c`` children stand in for the dashboard and TensorBoard.

* a busy preferred port is skipped; the two ports differ;
* both children start from argument lists, the state file holds both URLs;
* TensorBoard follows the newest launch (restarted on a new one);
* close() stops both children and removes the state file; stop() escalates to SIGKILL.
"""
import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dycon import launch_dashboards as L   # noqa: E402

SLEEPER = [sys.executable, '-c', 'import time, sys; time.sleep(60)']


def dummy_dash(port, tag=None, extra=()):
    """A child that just sleeps (records nothing)."""
    return list(SLEEPER)


def dummy_tb(port, logdir):
    """A child that sleeps; its logdir is passed as an argument so the test can read it."""
    return SLEEPER + [str(logdir)]


def make_launch(results, tag, created):
    """A results/<tag>/launch.json the dashboard's follow logic accepts."""
    d = Path(results) / tag
    d.mkdir(parents=True)
    (d / 'launch.json').write_text(json.dumps(dict(dycon=True, tag=tag, created_epoch=created, jobs=[])))


class TestLauncher(unittest.TestCase):
    """Ports, children, follow mode, shutdown."""

    def test_free_port_skips_busy(self):
        """The preferred port is skipped when something listens on it."""
        with socket.socket() as s:
            s.bind(('', 0))
            s.listen()
            busy = s.getsockname()[1]
            self.assertNotEqual(L.free_port(busy), busy)
        p = L.free_port(20000)
        self.assertNotEqual(L.free_port(20000, avoid={p}), p)

    def test_start_follow_close(self):
        """Both children run; the state file has both URLs; TB moves to a newer launch; close stops all."""
        with tempfile.TemporaryDirectory() as tmp:
            make_launch(tmp, 'old', 1.0)
            la = L.Launcher(tmp, port=21000, tb_port=21000, dash_cmd=dummy_dash, tb_cmd=dummy_tb)
            self.assertNotEqual(la.port, la.tb_port)
            la.start()
            try:
                state = json.loads((Path(tmp) / L.STATE_FILE).read_text())
                self.assertEqual((state['dashboard'], state['tensorboard']), la.urls())
                self.assertIsNone(la.dash.poll())
                self.assertEqual(la.tb.args[-1], str(Path(tmp) / 'old'))
                self.assertFalse(la.sync_tensorboard())                  # nothing new: no restart
                first = la.tb
                make_launch(tmp, 'new', time.time())
                self.assertTrue(la.sync_tensorboard())
                self.assertEqual(la.tb.args[-1], str(Path(tmp) / 'new'))
                self.assertIsNotNone(first.poll())                       # the old TensorBoard was stopped
            finally:
                la.close()
            self.assertIsNotNone(la.dash.poll())
            self.assertIsNotNone(la.tb.poll())
            self.assertFalse((Path(tmp) / L.STATE_FILE).exists())

    def test_fixed_tag_and_no_launch(self):
        """--tag pins TensorBoard to results/TAG; with no launch at all TensorBoard waits."""
        with tempfile.TemporaryDirectory() as tmp:
            la = L.Launcher(tmp, port=21100, tb_port=21200, dash_cmd=dummy_dash, tb_cmd=dummy_tb)
            self.assertIsNone(la.wanted_logdir())
            la.tag = 'X'
            self.assertEqual(la.wanted_logdir(), Path(tmp) / 'X')

    def test_stop_escalates(self):
        """A child ignoring SIGTERM is killed after the timeout."""
        proc = subprocess.Popen([sys.executable, '-c',
                                 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
                                 'print("ready", flush=True); time.sleep(60)'], stdout=subprocess.PIPE)
        proc.stdout.readline()
        t0 = time.time()
        L.stop(proc, timeout=0.5)
        self.assertIsNotNone(proc.poll())
        self.assertLess(time.time() - t0, 5)

    def test_commands_are_lists(self):
        """Real commands are argument lists (no shell strings)."""
        self.assertEqual(L.tensorboard_cmd(6006, 'results/T')[:3], ['tensorboard', '--logdir', 'results/T'])
        cmd = L.dashboard_cmd(8088, 'T', ['--fps', '6'])
        self.assertEqual(cmd[-6:], ['--port', '8088', '--run', 'T', '--fps', '6'])

    def test_run_flag(self):
        """--run TAG or TAG/<method>/seed<N> selects a launch; --tag is gone (user request 2026-11-21)."""
        import contextlib
        import io
        from dycon import dashboard
        self.assertEqual(dashboard.launch_of('T_run3'), 'T_run3')
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(dashboard.launch_of('T_run3/dycon/seed1001/'), 'T_run3')
        self.assertIn('whole launch T_run3', out.getvalue())
        for bad in ('', 'bad tag', '../x'):
            with self.assertRaises(SystemExit):
                dashboard.launch_of(bad)
        for main in (L.main, dashboard.main):                      # argparse refuses --tag before starting anything
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
                main(['--tag', 'T_run3'])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn('unrecognized arguments: --tag', err.getvalue())
        for module in ('dycon.launch_dashboards', 'dycon.dashboard'):
            text = subprocess.run([sys.executable, '-B', '-m', module, '--help'], capture_output=True, text=True,
                                  cwd=Path(__file__).resolve().parents[1], timeout=120).stdout
            self.assertIn('--run RUN', text)
            self.assertNotIn('--tag', text.split('How to run')[0])   # the epilog lists training commands (--tag TAG)


if __name__ == '__main__':
    unittest.main()
