"""Tests of the DyCon live dashboard (dycon/dashboard.py) on a synthetic results tree.

* only the CURRENT launch is shown: the newest ``results/*/launch.json`` with
  ``dycon: true`` (or a fixed ``--tag``); older launches and toolkit folders are ignored;
* run discovery inside a launch (logs / GIFs / checkpoints / live ignored) and
  status rows from progress.json (completed / running / stale, steps, ETA, best Val);
* incremental metrics.csv reading, downsampling, mean +- std aggregation;
* the /media path-traversal guard; the HTTP routes;
* the frame renderer and one real GIF render (worker function) from live weights,
  including the 8-slot "large team" view.
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    import yaml
    from dycon_test_utils import cpu_config


def make_run(root, rel, seed, rewards, total=10000, completed=False, val=None, age=0.0, progress=True):
    """Create a fake run directory (config, metrics.csv, progress.json and optional extras)."""
    path = Path(root) / rel
    path.mkdir(parents=True)
    cfg = dict(method='dycon', tag='t', seed=seed, training=dict(total_steps=total),
               obs=dict(mode='A'), consensus=dict(K=3))
    (path / 'effective_config.yaml').write_text(yaml.safe_dump(cfg))
    lines = ['env_steps,tag,value'] + ['%d,reward,%s' % (1000 * (i + 1), r) for i, r in enumerate(rewards)]
    lines += ['%d,q_loss,0.5' % (1000 * (i + 1)) for i in range(len(rewards))]
    (path / 'metrics.csv').write_text('\n'.join(lines) + '\n')
    now = time.time() - age
    if progress:
        (path / 'progress.json').write_text(json.dumps(dict(
            step=1000 * len(rewards), total_steps=total, reward=float(rewards[-1]), phase='training',
            elapsed=10.0, updated_at=now, updates=7, best_val=None, last_val=None)))
    if val is not None:
        (path / 'val_history.csv').write_text('env_steps,val_M1_mean,val_M1_std,val_M5_disagreement,n_scenarios\n'
                                              + ''.join('%d,%s,1,0,200\n' % (s, v) for s, v in val))
        best = max(val, key=lambda x: x[1])
        (path / 'best_val.json').write_text(json.dumps(dict(score=best[1], step=best[0])))
    if completed:
        (path / 'completed.json').write_text(json.dumps(dict(env_steps=1000 * len(rewards), seconds=100)))
    if age:
        for f in path.iterdir():
            os.utime(f, (now, now))
    return path


def make_launch(results, tag, created, dycon=True, jobs=()):
    """A launch folder results/<tag>/ with its launch.json."""
    root = Path(results) / tag
    root.mkdir(parents=True, exist_ok=True)
    (root / 'launch.json').write_text(json.dumps(dict(dycon=dycon, tag=tag, created_epoch=created, jobs=list(jobs))))
    return root


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestCurrentLaunch(unittest.TestCase):
    """Only the current launch is visible."""

    def test_follows_newest_dycon_launch(self):
        """The newest launch.json with dycon: true wins; toolkit folders and older launches are ignored."""
        from dycon.dashboard import Target, latest_launch
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(latest_launch(tmp), (None, None))
            make_launch(tmp, 'old', 100.0)
            make_launch(tmp, 'toolkit_exp', 999.0, dycon=False)       # not a DyCon launch
            (Path(tmp) / 'run3').mkdir()                               # toolkit experiment without launch.json
            self.assertEqual(latest_launch(tmp)[0], 'old')
            make_launch(tmp, 'new', 200.0)
            tag, root = latest_launch(tmp)
            self.assertEqual((tag, root.name), ('new', 'new'))
            self.assertEqual(Target('old', tmp).current()[0], 'old')   # fixed tag
            self.assertEqual(Target(None, tmp).current()[0], 'new')    # follow mode

    def test_api_runs_lists_only_current_launch(self):
        """Runs of the previous launch never appear."""
        from dycon.dashboard import MetricsCache, Target, api_runs
        with tempfile.TemporaryDirectory() as tmp:
            make_run(make_launch(tmp, 'first', 100.0), 'dycon/seed1001', 1001, [1, 2])
            second = make_launch(tmp, 'second', 200.0)
            make_run(second, 'dycon/seed1003', 1003, [3])
            tag, root = Target(None, tmp).current()
            data = api_runs(tag, root, MetricsCache())
            self.assertEqual(data['tag'], 'second')
            self.assertEqual([r['id'] for r in data['runs']], ['dycon/seed1003'])


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestDashboardData(unittest.TestCase):
    """Data side of the dashboard inside one launch."""

    def setUp(self):
        """One launch with a completed, a running and a stale run, plus folders that must be ignored."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_launch(self.tmp.name, 't', 100.0)
        make_run(self.root, 'dycon/seed1001', 1001, [1, 2, 3, 4], completed=True, val=[(2000, -5.0), (4000, -2.0)])
        make_run(self.root, 'dycon/seed1003', 1003, [3, 4, 5, 6])
        make_run(self.root, 'dycon/seed1005', 1005, [0, 0], age=3600)
        for ignored in ('dycon/seed1003/checkpoints/step_000001000', 'dycon/seed1003/live', 'logs/x', 'dashboard/x'):
            make_run(self.root, ignored, 1, [1])

    def tearDown(self):
        """Remove the tree."""
        self.tmp.cleanup()

    def test_find_runs_and_status(self):
        """Runs are found (ignored dirs skipped) and classified from progress.json."""
        from dycon.dashboard import MetricsCache, api_runs
        rows = {r['id']: r for r in api_runs('t', self.root, MetricsCache())['runs']}
        self.assertEqual(sorted(rows), ['dycon/seed1001', 'dycon/seed1003', 'dycon/seed1005'])
        self.assertEqual(rows['dycon/seed1001']['state'], 'completed')
        self.assertEqual((rows['dycon/seed1001']['best_val'], rows['dycon/seed1001']['best_val_step']), (-2.0, 4000))
        r = rows['dycon/seed1003']
        self.assertEqual((r['state'], r['phase'], r['steps'], r['reward'], r['updates']), ('running', 'training', 4000, 6.0, 7))
        self.assertAlmostEqual(r['progress'], 0.4)
        self.assertAlmostEqual(r['speed'], 400.0)
        self.assertAlmostEqual(r['eta_s'], 15.0)                          # 6000 steps left at 400 steps/s
        self.assertEqual(rows['dycon/seed1005']['state'], 'stale')
        self.assertIsNone(rows['dycon/seed1001']['eta_s'])

    def test_launch_json_state(self):
        """launch.json decides running / stale by PID."""
        from dycon.dashboard import MetricsCache, api_runs
        out = str((self.root / 'dycon/seed1005').resolve())
        make_launch(self.tmp.name, 't', 100.0, jobs=[dict(out=out, state='running', pid=os.getpid())])
        rows = {r['id']: r for r in api_runs('t', self.root, MetricsCache())['runs']}
        self.assertEqual(rows['dycon/seed1005']['state'], 'running')      # PID alive (this test process)

    def test_metrics_cache_incremental(self):
        """Appended rows are picked up; an unfinished last line waits for its newline."""
        from dycon.dashboard import MetricsCache
        cache = MetricsCache()
        f = self.root / 'dycon/seed1003/metrics.csv'
        self.assertEqual(len(cache.read(f)['reward']), 4)
        with f.open('a') as s:
            s.write('5000,reward,7\n6000,rew')
        self.assertEqual(cache.read(f)['reward'][-1], [5000, 7.0])
        with f.open('a') as s:
            s.write('ard,8\n')
        self.assertEqual(cache.read(f)['reward'][-1], [6000, 8.0])
        self.assertEqual(len(cache.read(f)['reward']), 6)

    def test_curves_and_aggregation(self):
        """Per-run curves, and mean +- std over the seeds of a method."""
        from dycon.dashboard import MetricsCache, aggregate, api_metrics, downsample
        data = api_metrics(self.root, MetricsCache(), 'reward', False, 600)
        self.assertEqual(len(data['series']), 3)
        self.assertIn('q_loss', data['tags'])
        mean, lo, hi = aggregate([[[1000, 1], [4000, 4]], [[1000, 3], [4000, 6]]], grid_points=4)
        self.assertEqual([p[1] for p in mean], [2.0, 3.0, 4.0, 5.0])
        self.assertEqual([round(p[1], 6) for p in hi], [3.0, 4.0, 5.0, 6.0])
        self.assertEqual(aggregate([[[0, 1], [10, 1]], [[20, 1], [30, 1]]]), ([], [], []))   # no overlap
        agg = api_metrics(self.root, MetricsCache(), 'reward', True, 600)
        self.assertEqual(len(agg['series']), 1)
        self.assertIn('n=3', agg['series'][0]['label'])
        small = downsample([[i, i] for i in range(1000)], 100)
        self.assertLessEqual(len(small), 101)
        self.assertEqual(small[-1], [999, 999])

    def test_media_guard(self):
        """Only GIFs directly inside <launch>/dashboard/<run>/ are served."""
        from dycon.dashboard import media_target
        (self.root / 'dashboard' / 'x' / 'scenario_train.gif').write_bytes(b'GIF89a')
        self.assertIsNotNone(media_target(self.root, '/media/x/scenario_train.gif'))
        for bad in ('/media/../dycon/seed1001/metrics.csv', '/media/x/../../secret.gif',
                    '/media/%2e%2e/x/scenario_train.gif', '/media/x/status.json', '/media/x'):
            self.assertIsNone(media_target(self.root, bad), bad)

    def test_http_routes(self):
        """The server answers the page and every JSON route for the current launch."""
        from http.server import HTTPServer
        from dycon import dashboard
        cfg = cpu_config()
        dashboard.Handler.target = dashboard.Target(None, self.tmp.name)
        dashboard.Handler.cfg, dashboard.Handler.cache, dashboard.Handler.scheduler = cfg, dashboard.MetricsCache(), None
        httpd = HTTPServer(('127.0.0.1', 0), dashboard.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            base = 'http://127.0.0.1:%d' % httpd.server_address[1]
            page = urllib.request.urlopen(base + '/').read().decode()
            self.assertIn('DyCon Live Dashboard', page)
            self.assertIn('#f97316', page)                                   # orange theme
            self.assertIn('"name": "large"', page)                           # views injected
            for marker in ('id="periodic-card"', 'function boxStats', 'function drawPeriodic'):   # periodic box plots
                self.assertIn(marker, page)
            self.assertNotIn('/*__BOX_JS__*/', page)
            runs = json.loads(urllib.request.urlopen(base + '/api/runs').read())
            self.assertEqual(runs['tag'], 't')
            self.assertIn('sensing', runs['runs'][0])                        # radius / cone label of each run
            for route in ('/api/metrics?tag=reward&agg=1', '/api/val', '/api/status?run=dycon/seed1001',
                          '/api/periodic_index'):
                json.loads(urllib.request.urlopen(base + route).read())
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(base + '/api/periodic?run=nope')
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(base + '/media/../x.gif')
        finally:
            httpd.shutdown()
            httpd.server_close()


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestRendering(unittest.TestCase):
    """Frame renderer and GIF rendering of the three views."""

    def test_render_frame(self):
        """A 700x700 arena + 40 px legend; radio links are drawn in their colour."""
        from dycon.dashboard import LINK_COLOR, render_frame
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        env = DynamicResourceEnv(cpu_config())
        sc = load_set('val35')[0]
        sc['channel']['p_loss'] = 0.0
        obs = env.reset(sc)
        img = render_frame(env, obs, roles=np.zeros(env.n, dtype=int), step=0, ret=0.0)
        self.assertEqual(img.size, (700, 740))                              # arena + legend strip
        pixels = np.asarray(img).reshape(-1, 3).astype(int)
        self.assertTrue(bool(obs['links'].any()))
        self.assertTrue((np.abs(pixels - np.array(LINK_COLOR)).sum(-1) < 40).any())
        # Baselines (links=False): no link line and no "radio link" legend swatch anywhere.
        bare = np.asarray(render_frame(env, obs, step=0, ret=0.0, links=False)).reshape(-1, 3).astype(int)
        self.assertFalse((np.abs(bare - np.array(LINK_COLOR)).sum(-1) < 40).any())

    def test_baseline_gifs_have_no_radio_links(self):
        """rollout_frames draws links for DyCon only (COPA / A-QMIX / A-QMIX-full GIFs: none)."""
        import torch
        from dycon.dashboard import LINK_COLOR, rollout_frames
        from dycon.env.scenario import load_set
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        sc = load_set('val35')[0]
        sc['channel']['p_loss'] = 0.0
        sc['max_steps'] = 3
        for method_name, expect in (('dycon', True), ('aqmix', False), ('copa', False)):
            cfg = cpu_config(method=method_name, env={'max_steps': 3})
            torch.manual_seed(0)
            with tempfile.TemporaryDirectory() as d:
                venv = VecEnv(cfg, 1, 0, in_process=True)
                method = build(cfg, dims_from_obs(venv.reset(), cfg), train=True)
                venv.close()
                method.save(d)
                frames, _ = rollout_frames(cfg, d, sc)
            px = np.concatenate([np.asarray(f).reshape(-1, 3) for f in frames]).astype(int)
            self.assertEqual(bool((np.abs(px - np.array(LINK_COLOR)).sum(-1) < 40).any()), expect, method_name)

    def test_render_task_all_views_from_live_weights(self):
        """The worker renders each view from a live/ snapshot; the large view really has 6-8 agents."""
        from dycon.config import dump
        from dycon.dashboard import render_task
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        cfg = cpu_config(env={'max_steps': 6}, tag='unit')
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / 'live'
            dump(cfg, live)
            venv = VecEnv(cfg, 1, 0, in_process=True)
            build(cfg, dims_from_obs(venv.reset(), cfg)).save_eval(live)
            self.assertTrue((live / 'agent.th').exists())
            for index, (name, spec) in enumerate(cfg.dashboard.views.items()):
                out = Path(tmp) / ('scenario_%s.gif' % name)
                res = render_task(str(live), name, spec.to_dict(), 7, index, 1, str(out), 12)
                self.assertNotIn('error', res, res.get('error'))
                self.assertTrue(spec.start_n[0] <= res['n_start'] <= spec.start_n[-1])
                self.assertEqual(res['n_slots'], spec.n_slots)
                from PIL import Image
                with Image.open(out) as gif:
                    self.assertEqual(gif.n_frames, 7)                      # reset + 6 steps
            # A new counter gives a new random episode.
            a = render_task(str(live), 'large', cfg.dashboard.views.large.to_dict(), 7, 1, 1, str(Path(tmp) / 'a.gif'), 12)
            b = render_task(str(live), 'large', cfg.dashboard.views.large.to_dict(), 7, 1, 2, str(Path(tmp) / 'b.gif'), 12)
            self.assertNotEqual((Path(tmp) / 'a.gif').read_bytes(), (Path(tmp) / 'b.gif').read_bytes())
            self.assertGreaterEqual(min(a['n_start'], b['n_start']), 6)


if __name__ == '__main__':
    unittest.main()
