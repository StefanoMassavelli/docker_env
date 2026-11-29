"""--train-only runs, CPU display, train-only dashboard page, policy GIF command, eval page colour
(user request 2026-11-20).

* ``--train-only``: no Val process, no val_history.csv, no live/ snapshots; checkpoints kept; completed.json
  ``best_val: null``; training numbers identical to a normal run of the same seed;
* launcher: ``launch.json`` ``train_only: true`` and a CPU column / machine line (:class:`dycon.jobs.CpuMonitor`);
* dashboard: train-only launches are not followed by the main page, never get GIFs, and are listed by
  ``/api/train_only`` (page ``/train_only``); ``dashboard.sh --train-only`` opens it without TensorBoard;
* ``dycon.render --run``: best checkpoint (its never-rewritten checkpoints/ copy), latest when there is no
  best yet (train-only / no Val result), last, step; output next to the dashboard GIFs;
* final eval page main colour #0098FF.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

try:
    import psutil   # noqa: F401
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

SMALL = ('env:\n  max_steps: 24\ntraining:\n  batch_size: 4\n  checkpoint_every: 48\n'
         'evaluation:\n  n_envs: 2\ninherited_from_copa:\n  update_every: 16\n')
VAL_TAGS = ('val_', 'role_purity')          # metrics.csv rows written from Val results


@unittest.skipUnless(HAS_TORCH, 'container only (same environment as the other DyCon tests)')
class TestFlag(unittest.TestCase):
    """The option itself."""

    def test_parse_and_round_trip(self):
        """--train-only / --train_only set training.train_only; default off; kept in the saved config."""
        from dycon.config import assumption_report, dump, from_cli, load_run_config
        self.assertFalse(from_cli([])[0].training.train_only)
        self.assertTrue(from_cli(['--train_only'])[0].training.train_only)
        cfg = from_cli(['--train-only', '--method', 'copa'])[0]
        self.assertTrue(cfg.training.train_only)
        self.assertIn('training.train_only', assumption_report(cfg))
        with tempfile.TemporaryDirectory() as tmp:
            dump(cfg, tmp)
            self.assertTrue(load_run_config(Path(tmp) / 'effective_config.yaml').training.train_only)


@unittest.skipUnless(HAS_TORCH, 'container only (same environment as the other DyCon tests)')
class TestTrainOnlyRun(unittest.TestCase):
    """A tiny normal run and a tiny train-only run of the same seed (CPU, --no_fast)."""

    @classmethod
    def setUpClass(cls):
        """Train both runs once."""
        from dycon import train
        cls.tmp = tempfile.TemporaryDirectory()
        cls.results = Path(cls.tmp.name) / 'results'
        cfg_file = Path(cls.tmp.name) / 'small.yaml'
        cfg_file.write_text(SMALL)
        cls.runs = {}
        for tag, extra in (('T_norm', []), ('T_only', ['--train-only'])):
            out = cls.results / tag / 'dycon' / 'seed1003'
            code = train.main(['--tag', tag, '--output', str(out), '--device', 'cpu', '--total_steps', '96',
                               '--n_envs', '2', '--seed', '1003', '--config', str(cfg_file), '--no_fast'] + extra)
            assert code == 0
            cls.runs[tag] = out

    @classmethod
    def tearDownClass(cls):
        """Remove the runs."""
        cls.tmp.cleanup()

    def test_outputs(self):
        """Train-only: checkpoints, no Val / live outputs, best_val null; the normal run keeps all of them."""
        only, norm = self.runs['T_only'], self.runs['T_norm']
        for name in ('live', 'val_history.csv', 'best_val', 'best_val.json'):
            self.assertFalse((only / name).exists(), name)
            self.assertTrue((norm / name).exists(), name)
        from dycon.final_eval import best_checkpoint, finished_checkpoints
        self.assertEqual(finished_checkpoints(only), [48, 96])
        self.assertFalse((only / 'checkpoints' / 'step_000000048' / 'val_summary.json').exists())
        done = json.loads((only / 'completed.json').read_text())
        self.assertIsNone(done['best_val'])
        self.assertTrue(done['train_only'])
        self.assertIsNone(best_checkpoint(only))
        self.assertIsNotNone(json.loads((norm / 'completed.json').read_text())['best_val'])

    def test_same_training(self):
        """metrics.csv rows are identical once the Val-derived rows of the normal run are left out."""
        def rows(run):
            lines = (run / 'metrics.csv').read_text().splitlines()
            return [r for r in lines if not r.split(',')[1].startswith(VAL_TAGS)]
        self.assertEqual(rows(self.runs['T_only']), rows(self.runs['T_norm']))
        self.assertGreater(len(rows(self.runs['T_only'])), 10)

    def test_pick_checkpoint(self):
        """best -> best_val.json's checkpoints/ copy; no best -> latest with a note; last; step."""
        from dycon.render import pick_checkpoint
        norm, only = self.runs['T_norm'], self.runs['T_only']
        best_step = json.loads((norm / 'best_val.json').read_text())['step']
        path, step, label, note = pick_checkpoint(norm, 'best')
        self.assertEqual((path, step, label, note), (norm / 'checkpoints' / ('step_%09d' % best_step), best_step,
                                                     'best', None))
        path, step, label, note = pick_checkpoint(only, 'best')
        self.assertEqual((path.name, step, label), ('step_000000096', 96, 'last'))
        self.assertIn('train-only', note)
        self.assertEqual(pick_checkpoint(only, 'last')[1:3], (96, 'last'))
        self.assertEqual(pick_checkpoint(only, '48')[1:3], (48, 'step48'))
        with self.assertRaises(SystemExit):
            pick_checkpoint(only, '7')
        with tempfile.TemporaryDirectory() as tmp:
            # Mid-training: best_val/ being replaced (missing) -> the checkpoints/ copy named by best_val.json.
            mid = Path(tmp) / 'mid'
            shutil.copytree(norm, mid)
            shutil.rmtree(mid / 'best_val')
            self.assertEqual(pick_checkpoint(mid, 'best')[1:3], (best_step, 'best'))
            # Before the first Val result: latest checkpoint, note says why.
            (mid / 'best_val.json').unlink()
            path, step, label, note = pick_checkpoint(mid, 'best')
            self.assertEqual((step, label), (96, 'last'))
            self.assertIn('no Val result yet', note)
            # A checkpoint still being written (no effective_config.yaml yet) is skipped.
            (mid / 'checkpoints' / 'step_000000096' / 'effective_config.yaml').unlink()
            self.assertEqual(pick_checkpoint(mid, 'last')[1], 48)
            empty = Path(tmp) / 'empty'
            empty.mkdir()
            with self.assertRaises(SystemExit):
                pick_checkpoint(empty, 'best')

    def test_render_run(self):
        """policy GIFs land next to the dashboard GIFs of each run, named after checkpoint and scenario."""
        from dycon.render import render_run
        files = render_run('T_only', 'best', None, None, 1, 'gif', None, results=self.results)
        self.assertEqual([f.name for f in files], ['policy_last_step000000096_S5_0.gif'])
        self.assertEqual(files[0].parent, self.results / 'T_only' / 'dashboard' / 'dycon_seed1003')
        self.assertGreater(files[0].stat().st_size, 1000)
        report = json.loads((files[0].parent / 'render.json').read_text())
        self.assertEqual(report['set'], 'S5')
        best_step = json.loads((self.runs['T_norm'] / 'best_val.json').read_text())['step']
        files = render_run('T_norm/dycon/seed1003', 'best', 'D5->3', 0, 1, 'gif', None, results=self.results)
        self.assertTrue(files[0].name.startswith('policy_best_step%09d_D5to3_' % best_step))


@unittest.skipUnless(HAS_PSUTIL, 'psutil not installed; run inside the container')
class TestCpuDisplay(unittest.TestCase):
    """CPU column and machine line of the launcher (train-only launches only)."""

    def test_busy_child(self):
        """A busy child shows clearly > 0 % of a core; the machine value is in [0, 100]."""
        from dycon.jobs import CpuMonitor, Job
        proc = subprocess.Popen([sys.executable, '-c', 'import time\nt = time.time()\nwhile time.time() - t < 3: pass'])
        try:
            job = Job(name='busy', cmd=[], out=Path('/nonexistent'), log=Path('/nonexistent.log'))
            job.state, job.pid = 'running', proc.pid
            mon = CpuMonitor(min_interval=0.2)
            mon.sample([job])
            time.sleep(1.0)
            per_job, machine = mon.sample([job])
            self.assertGreater(per_job['busy'], 30.0)
            self.assertTrue(0.0 <= machine <= 100.0)
            self.assertIn('this launch', mon.line(6))
        finally:
            proc.kill()
            proc.wait()

    def test_status_block(self):
        """With a monitor: a cpu column and a CPU line; without: the block is unchanged."""
        from dycon.jobs import CpuMonitor, Job, status_lines
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [Job(name='a/seed%d' % i, cmd=[], out=Path(tmp) / str(i), log=Path(tmp) / ('%d.log' % i),
                        total_steps=1000) for i in range(2)]
            plain = status_lines(jobs)
            self.assertEqual(len(plain), 3)
            self.assertNotIn('cpu', '\n'.join(plain))
            lines = status_lines(jobs, cpu=CpuMonitor())
            self.assertEqual(len(lines), 4)
            self.assertIn('cpu', lines[0])
            self.assertTrue(lines[2].startswith('CPU'))
            self.assertTrue(lines[3].startswith('TOTAL'))

    def test_run_jobs_launch_json(self):
        """run_jobs(cpu=True, launch_extra=...) records train_only and prints the CPU line."""
        from dycon.jobs import run_jobs
        from test_dycon_jobs import dummy_job
        out = []
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [dummy_job(tmp, 'j0', 0.8)]
            code = run_jobs(jobs, poll=0.2, launch_file=Path(tmp) / 'launch.json', printer=out.append, cpu=True,
                            launch_extra=dict(train_only=True))
            self.assertEqual(code, 0)
            self.assertTrue(json.loads((Path(tmp) / 'launch.json').read_text())['train_only'])
        self.assertTrue(any('CPU' in o and 'cores' in o for o in out))


@unittest.skipUnless(HAS_TORCH, 'container only (same environment as the other DyCon tests)')
class TestDashboard(unittest.TestCase):
    """Train-only launches on the dashboard."""

    def setUp(self):
        """results/ with an old normal launch, a newer train-only one and an older finished train-only one."""
        from test_dycon_dashboard import make_launch, make_run
        self.tmp = tempfile.TemporaryDirectory()
        self.results = Path(self.tmp.name)
        make_launch(self.results, 'norm', 100.0)
        make_run(self.results, 'norm/dycon/seed1', 1, [1.0, 2.0])
        for tag, created, age in (('only_new', 300.0, 0.0), ('only_old', 200.0, 3600.0)):
            root = make_launch(self.results, tag, created)
            data = json.loads((root / 'launch.json').read_text())
            data['train_only'] = True
            (root / 'launch.json').write_text(json.dumps(data))
            make_run(self.results, tag + '/dycon/seed1', 1, [3.0, 4.0, 5.0], age=age, completed=age > 0)

    def tearDown(self):
        """Remove results/."""
        self.tmp.cleanup()

    def test_follow_and_list(self):
        """The main page follows the normal launch; /api/train_only lists only train-only launches, running first."""
        from dycon import dashboard as D
        self.assertEqual(D.latest_launch(self.results)[0], 'only_new')                  # final_eval: unchanged
        self.assertEqual(D.latest_launch(self.results, include_train_only=False)[0], 'norm')
        self.assertEqual(D.Target(None, self.results).current()[0], 'norm')
        self.assertEqual([t for t, _, _ in D.train_only_launches(self.results)], ['only_new', 'only_old'])
        self.assertTrue(D.launch_is_train_only(self.results / 'only_old'))
        self.assertFalse(D.launch_is_train_only(self.results / 'norm'))
        data = D.api_train_only(self.results, D.MetricsCache(), 600)
        self.assertEqual([L['tag'] for L in data['launches']], ['only_new', 'only_old'])
        first = data['launches'][0]
        self.assertEqual(first['series'][0]['label'], 'dycon/seed1')
        self.assertEqual([p[1] for p in first['series'][0]['points']], [3.0, 4.0, 5.0])
        self.assertEqual(first['runs'][0]['id'], 'dycon/seed1')
        self.assertEqual(first['methods'], ['dycon'])

    def test_routes(self):
        """/train_only page, /api/train_only, and the main page's link + count."""
        import threading
        import urllib.request
        from http.server import HTTPServer
        from dycon import dashboard as D
        from dycon.config import load
        D.Handler.target = D.Target(None, self.results)
        D.Handler.cfg, D.Handler.cache, D.Handler.scheduler = load(), D.MetricsCache(), None
        httpd = HTTPServer(('127.0.0.1', 0), D.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            base = 'http://127.0.0.1:%d' % httpd.server_address[1]
            page = urllib.request.urlopen(base + '/train_only').read().decode()
            self.assertIn('/api/train_only', page)
            self.assertIn('Train-only runs', page)
            api = json.loads(urllib.request.urlopen(base + '/api/train_only').read())
            self.assertEqual(len(api['launches']), 2)
            runs = json.loads(urllib.request.urlopen(base + '/api/runs').read())
            self.assertEqual((runs['tag'], runs['train_only_launches']), ('norm', 2))
            self.assertIn('train-only-link', urllib.request.urlopen(base + '/').read().decode())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_script_serves_page(self):
        """python -m dycon.dashboard (run as a script) serves /train_only (the page is defined before main runs)."""
        import socket
        import urllib.request
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.Popen([sys.executable, '-B', '-m', 'dycon.dashboard', '--port', str(port), '--no_gifs'],
                                cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            page = None
            for _ in range(60):
                try:
                    page = urllib.request.urlopen('http://127.0.0.1:%d/train_only' % port, timeout=2).read().decode()
                    break
                except OSError:
                    time.sleep(0.5)
            self.assertIsNotNone(page)
            self.assertIn('/api/train_only', page)
        finally:
            proc.terminate()
            proc.wait(10)

    def test_no_gifs(self):
        """The GIF scheduler submits nothing for a train-only launch (even when shown with --tag)."""
        from dycon import dashboard as D
        from dycon.config import load
        cfg = load()
        cfg.dashboard.render_workers = 1
        sched = D.RenderScheduler(D.Target('only_new', self.results), cfg)
        try:
            (self.results / 'only_new' / 'dycon' / 'seed1' / 'checkpoints' / 'step_000000048').mkdir(parents=True)
            (self.results / 'only_new' / 'dycon' / 'seed1' / 'checkpoints' / 'step_000000048'
             / 'effective_config.yaml').write_text('{}')
            sched.tick()
            self.assertEqual(sched.inflight, {})
        finally:
            sched.pool.terminate()

    def test_launcher(self):
        """dashboard.sh --train-only: /train_only URL, no TensorBoard, state file without it."""
        from dycon import launch_dashboards as L
        from test_dycon_launcher import dummy_dash, dummy_tb
        la = L.Launcher(self.results, port=21100, tb_port=21100, dash_cmd=dummy_dash, tb_cmd=dummy_tb,
                        train_only=True)
        self.assertEqual(la.urls(), ('http://localhost:%d/train_only' % la.port, None))
        la.start()
        try:
            state = json.loads((self.results / L.STATE_FILE).read_text())
            self.assertTrue(state['dashboard'].endswith('/train_only'))
            self.assertNotIn('tensorboard', state)
            self.assertIsNone(la.tb)
            self.assertFalse(la.sync_tensorboard())
        finally:
            la.close()


class TestEvalPageColour(unittest.TestCase):
    """Final eval page: main colour #0098FF (inverse of #FF6700)."""

    def test_colour(self):
        """The accent token and the first series colour are #0098FF; the old sky blue is gone."""
        if not HAS_TORCH:
            self.skipTest('container only')
        from dycon import eval_dashboard
        self.assertIn('--accent:#0098FF', eval_dashboard.PAGE)
        self.assertIn("const COLORS = ['#0098FF'", eval_dashboard.PAGE)
        self.assertNotIn('38bdf8', eval_dashboard.PAGE.lower())


if __name__ == '__main__':
    unittest.main()
