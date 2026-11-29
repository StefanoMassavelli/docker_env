"""Tests of the manual final evaluation (dycon.final_eval) and the task metrics (dycon.eval_metrics).

* task counts on a hand-built event log where the answer is known; NaN success rate without invaders;
  pooled success rate;
* describe(): mean / std / variance / median / min / max, reproducible bootstrap CI containing the mean;
* run selection (TAG -> every seed, TAG/method/seedN -> one), --list-runs, checkpoint best / last / STEP;
* set names (D3->5 alias) and refusal of non-test sets, refusal of a different observation mode;
* end to end on a tiny CPU run: every seed of a launch evaluated in parallel processes, every file
  written (eval.json, episodes.csv, both figures as PNG and PDF), summary line in the run log,
  launch summary, aggregate over seeds;
* the legacy ``--checkpoint`` CLI still dispatches to the old evaluator;
* failed-defence split (unseen / sensed but not chased / sensed and chased) on hand-built steps;
* periodic evaluation (--eval-every): points written during training (eval.json, CSV, TensorBoard tags),
  post-hoc evaluation of the checkpoints of a run, the training dashboard's /api/periodic data.
"""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np


def hand_episode():
    """Event log with 2 catches, 1 breach, 3 collects, 2 deliveries and 2 composition events."""
    return [dict(step=3, event='collect', agent_id=0, color='red', c=0.5, reward=5.0),
            dict(step=9, event='catch', agent_id=1, reward=4.0),
            dict(step=12, event='join', agent_id=4, chars=[0.1, 0.3]),
            dict(step=20, event='deliver', agent_id=0, color='red', reward=1.0),
            dict(step=33, event='breach', agent_id=None, reward=-4.0),
            dict(step=40, event='collect', agent_id=2, color='blue', c=0.9, reward=9.0),
            dict(step=41, event='collect', agent_id=0, color='green', c=0.1, reward=1.0),
            dict(step=60, event='catch', agent_id=3, reward=4.0),
            dict(step=70, event='leave', agent_id=4),
            dict(step=80, event='deliver', agent_id=2, color='blue', reward=1.0)]


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestTaskMetrics(unittest.TestCase):
    """dycon.eval_metrics on hand-built episodes."""

    def test_counts(self):
        """Known episode -> known counts and success rate 2/3."""
        from dycon.eval_metrics import episode_counts
        c = episode_counts(hand_episode())
        self.assertEqual((c['defenses_succeeded'], c['defenses_failed'], c['resources_collected'], c['deliveries']),
                         (2, 1, 3, 2))
        self.assertAlmostEqual(c['defense_success_rate'], 2 / 3)

    def test_no_invader(self):
        """No catch and no breach -> success rate NaN (left out of the statistics)."""
        from dycon.eval_metrics import episode_counts
        c = episode_counts([dict(step=1, event='collect', agent_id=0, color='red', c=1.0, reward=10.0)])
        self.assertTrue(math.isnan(c['defense_success_rate']))
        self.assertEqual(c['resources_collected'], 1)

    def test_pooled(self):
        """Pooled rate = sum caught / sum resolved over the set."""
        from dycon.eval_metrics import pooled_success_rate
        rows = [dict(defenses_succeeded=2, defenses_failed=1), dict(defenses_succeeded=0, defenses_failed=0),
                dict(defenses_succeeded=1, defenses_failed=3)]
        self.assertEqual(pooled_success_rate(rows), dict(caught=3, failed=4, rate=3 / 7))
        self.assertIsNone(pooled_success_rate(rows[1:2])['rate'])


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestDescribe(unittest.TestCase):
    """describe(): summary statistics and bootstrap CI."""

    def test_values(self):
        """Exact statistics on a small sample; NaN dropped; CI reproducible and around the mean."""
        from dycon.final_eval import describe
        v = [1.0, 2.0, 3.0, 4.0, 10.0, float('nan')]
        d = describe(v, 2000, 0)
        self.assertEqual(d['n'], 5)
        self.assertAlmostEqual(d['mean'], 4.0)
        self.assertAlmostEqual(d['var'], np.var([1, 2, 3, 4, 10], ddof=1))
        self.assertAlmostEqual(d['std'], math.sqrt(d['var']))
        self.assertEqual((d['median'], d['min'], d['max']), (3.0, 1.0, 10.0))
        self.assertLess(d['ci95'][0], d['mean'])
        self.assertGreater(d['ci95'][1], d['mean'])
        self.assertEqual(describe(v, 2000, 0)['ci95'], d['ci95'])
        self.assertEqual(describe([], 10, 0)['mean'], None)

    def test_ci_width(self):
        """For a large normal sample the bootstrap CI is close to mean +/- 1.96 std / sqrt(n)."""
        from dycon.final_eval import describe
        v = np.random.default_rng(1).normal(5.0, 2.0, 1000)
        d = describe(v, 4000, 0)
        half = 1.96 * v.std(ddof=1) / math.sqrt(v.size)
        self.assertAlmostEqual((d['ci95'][1] - d['ci95'][0]) / 2, half, delta=0.15 * half)


def tiny_launch(root, seeds=(1001, 1003)):
    """Train tiny CPU runs results/<root>/T_test/dycon/seed<N> and return the results folder."""
    from dycon import train
    results = Path(root) / 'results'
    cfg_file = Path(root) / 'small.yaml'
    cfg_file.write_text('env:\n  max_steps: 24\ntraining:\n  batch_size: 4\n  checkpoint_every: 48\n'
                        'evaluation:\n  n_envs: 2\ninherited_from_copa:\n  update_every: 16\n')
    for seed in seeds:
        out = results / 'T_test' / 'dycon' / ('seed%d' % seed)
        code = train.main(['--tag', 'T_test', '--output', str(out), '--device', 'cpu', '--total_steps', '96',
                           '--n_envs', '2', '--seed', str(seed), '--config', str(cfg_file)])
        assert code == 0
    return results


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestRunsAndEval(unittest.TestCase):
    """Run selection, checkpoints, end-to-end evaluation of a launch."""

    @classmethod
    def setUpClass(cls):
        """One tiny two-seed launch shared by the tests of this class."""
        cls.tmp = tempfile.TemporaryDirectory()
        cls.results = tiny_launch(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        """Remove the launch."""
        cls.tmp.cleanup()

    def test_selection(self):
        """TAG -> both seeds; TAG/method/seedN -> one; unknown -> refused."""
        from dycon.final_eval import seed_runs
        self.assertEqual([r for r, _ in seed_runs('T_test', self.results)],
                         ['T_test/dycon/seed1001', 'T_test/dycon/seed1003'])
        self.assertEqual([r for r, _ in seed_runs('T_test/dycon/seed1003', self.results)], ['T_test/dycon/seed1003'])
        with self.assertRaises(SystemExit):
            seed_runs('nope', self.results)

    def test_list_runs(self):
        """--list-runs rows: id, method, seed, mode, steps, status, best Val."""
        from dycon.final_eval import list_runs
        rows = list_runs(self.results)
        self.assertEqual([r['id'] for r in rows], ['T_test/dycon/seed1001', 'T_test/dycon/seed1003'])
        self.assertEqual((rows[0]['method'], rows[0]['seed'], rows[0]['obs_mode']), ('dycon', 1001, 'A'))
        self.assertEqual(rows[0]['steps'], 96)
        self.assertEqual(rows[0]['status'], 'completed')
        self.assertIsNotNone(rows[0]['best_val'])

    def test_checkpoints(self):
        """best = best_val/, last = newest step, STEP = that step; missing step refused."""
        from dycon.final_eval import checkpoint_dir
        run = self.results / 'T_test' / 'dycon' / 'seed1001'
        path, step, label = checkpoint_dir(run, 'best')
        self.assertEqual((path.name, label), ('best_val', 'best'))
        self.assertEqual(step, json.loads((run / 'best_val.json').read_text())['step'])
        path, step, label = checkpoint_dir(run, 'last')
        self.assertEqual((step, label), (96, 'last'))
        path, step, label = checkpoint_dir(run, '48')
        self.assertEqual((path.name, label), ('step_000000048', 'step48'))
        with self.assertRaises(SystemExit):
            checkpoint_dir(run, '7')
        base = self.results / 'T_base' / 'copa' / 'seed1001'          # baselines save mac.th, not agent.th
        (base / 'best_val').mkdir(parents=True)
        with self.assertRaises(SystemExit):
            checkpoint_dir(base, 'best')                                # empty best_val/ still refused
        (base / 'best_val' / 'mac.th').write_bytes(b'')
        (base / 'best_val.json').write_text(json.dumps(dict(score=1.0, step=4600560)))
        self.assertEqual(checkpoint_dir(base, 'best')[1:], (4600560, 'best'))

    def test_eps_knockout(self):
        """evaluate --eps 0 (user, 2026-11-25): messages kept (K unchanged, bytes > 0), averaging off; written to summary."""
        from dycon import evaluate
        ckpt = self.results / 'T_test' / 'dycon' / 'seed1001' / 'best_val'
        out = {}
        for name, extra in (('eps0', ['--eps', '0']), ('K0', ['--K', '0'])):
            out[name] = Path(self.tmp.name) / name
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(['--checkpoint', str(ckpt), '--scenario_set', 'S5', '--episodes', '1',
                                                '--n_envs', '1', '--device', 'cpu', '--output', str(out[name])] + extra), 0)
        eps0 = json.loads((out['eps0'] / 'summary.json').read_text())
        k0 = json.loads((out['K0'] / 'summary.json').read_text())
        self.assertEqual((eps0['eps'], eps0['K']), (0.0, 3))
        self.assertEqual((k0['eps'], k0['K']), (0.5, 0))
        self.assertGreater(eps0['sets']['S5']['M7_bytes_per_step']['mean'], 0.0)   # messages still sent
        self.assertEqual(k0['sets']['S5']['M7_bytes_per_step']['mean'], 0.0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(ValueError):
            evaluate.main(['--checkpoint', str(ckpt), '--scenario_set', 'S5', '--episodes', '1', '--eps', '1.5',
                           '--output', str(Path(self.tmp.name) / 'bad')])

    def test_tables_png(self):
        """The metric-table PNG is written from a summary, also with an undefined metric."""
        from PIL import Image
        from dycon.eval_metrics import METRICS
        from dycon.final_eval import save_tables_png
        seeds = [dict(run='T_x/dycon/seed%d' % s, seed=s, method='dycon', checkpoint_step=100 * s,
                      means={m: 1.0 + k for m in METRICS}, stds={m: 0.5 for m in METRICS}) for k, s in enumerate((1, 2, 3))]
        seeds[1]['means']['defense_success_rate'] = None
        over = {m: dict(mean=2.0, std=1.0, n_seeds=3) for m in METRICS}
        summary = dict(set='S5', checkpoint='best', obs_mode='A', episodes=10, evaluated_local='now', seeds=seeds,
                       over_seeds=over, eval_dirs=[])
        results = [dict(run=s['run'], metrics={m: dict(ci95=[0.5, 1.5]) for m in METRICS},
                        defense_success_rate_pooled=dict(rate=0.5)) for s in seeds]
        with tempfile.TemporaryDirectory() as tmp:
            out = save_tables_png(summary, results, Path(tmp) / 'd' / 't.png', 'T_x')
            with Image.open(out) as im:
                self.assertEqual(im.format, 'PNG')

    def test_sets_and_mode(self):
        """D3->5 alias accepted, Val refused; a different observation mode refused."""
        from dycon.final_eval import evaluate_launch, set_name
        self.assertEqual(set_name('D3->5'), 'D3to5')
        self.assertEqual(set_name('S5'), 'S5')
        with self.assertRaises(SystemExit):
            set_name('val')
        with self.assertRaises(SystemExit):
            evaluate_launch('T_test', 'best', 'S5', 2, obs_mode='B', device='cpu', results=self.results, mps=False)

    def test_launch_end_to_end(self):
        """All seeds evaluated in parallel processes; every output written; aggregate over seeds."""
        from dycon.aggregate_final_eval import aggregate, collect
        from dycon.eval_metrics import METRICS
        from dycon.final_eval import evaluate_launch
        lines = []
        code, summary = evaluate_launch('T_test', 'best', 'S5', 3, device='cpu', results=self.results, mps=False,
                                        printer=lines.append, poll=0.2)
        self.assertEqual(code, 0)
        self.assertEqual([s['run'] for s in summary['seeds']], ['T_test/dycon/seed1001', 'T_test/dycon/seed1003'])
        for d in summary['eval_dirs']:
            d = Path(d)
            for name in ('eval.json', 'episodes.csv', 'final_eval_hist.png', 'final_eval_hist.pdf',
                         'final_eval_metrics.png', 'final_eval_metrics.pdf'):
                self.assertTrue((d / name).exists(), name)
            ev = json.loads((d / 'eval.json').read_text())
            self.assertEqual((ev['set'], ev['episodes'], ev['obs_mode'], ev['checkpoint']), ('S5', 3, 'A', 'best'))
            self.assertEqual(len(ev['episode_rewards']), 3)
            for m in METRICS:
                for k in ('mean', 'std', 'var', 'median', 'min', 'max', 'ci95'):
                    self.assertIn(k, ev['metrics'][m])
            self.assertAlmostEqual(ev['metrics']['reward']['mean'], float(np.mean(ev['episode_rewards'])))
            self.assertRegex(ev['evaluated_local'], r'[+-]\d\d:\d\d$')        # ISO local time with offset
            log = self.results / 'T_test' / 'logs' / ('dycon-seed%d.log' % ev['seed'])
            if log.exists():
                self.assertIn('[final-eval]', log.read_text())
        self.assertTrue(list((self.results / 'T_test' / 'evals').glob('S5_best_*.json')))
        # final_eval only: best-policy GIF per seed (fixed S5 #0 episode) and one PNG with the metric tables
        from PIL import Image
        for seed in (1001, 1003):
            gif = self.results / 'T_test' / 'dashboard' / ('dycon_seed%d' % seed) / 'best_policy.gif'
            self.assertTrue(gif.exists(), gif)
            ev = json.loads((Path([d for d in summary['eval_dirs'] if 'seed%d' % seed in d][0]) / 'eval.json')
                            .read_text())
            self.assertEqual(ev['policy_gif'], str(gif))
            self.assertIn('S5 #0', ev['policy_gif_scenario'])
            with Image.open(gif) as im:
                self.assertEqual(im.n_frames, ev['episode_steps'] + 1)
        pngs = list((self.results / 'T_test' / 'dashboard').glob('final_eval_S5_best_*.png'))
        self.assertEqual(len(pngs), 1)
        with Image.open(pngs[0]) as im:
            self.assertEqual(im.format, 'PNG')
        rows = aggregate(collect(self.results, 'S5', 'best'))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['n_seeds'], 2)
        means = [s['means']['reward'] for s in summary['seeds']]
        self.assertAlmostEqual(rows[0]['reward_mean'], float(np.mean(means)))
        self.assertAlmostEqual(rows[0]['reward_std'], float(np.std(means, ddof=1)))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestDefenceSplit(unittest.TestCase):
    """dycon.eval_metrics.defence_split."""

    def test_split(self):
        """Breach 1 (life 10..33) sensed and chased; breach 2 (life 61..90) never sensed."""
        from dycon.eval_metrics import defence_split
        events = [dict(step=9, event='catch'), dict(step=12, event='join'), dict(step=33, event='breach'),
                  dict(step=60, event='catch'), dict(step=90, event='breach')]
        seen = [20 <= t <= 25 or t < 9 or 40 <= t <= 60 for t in range(100)]
        chased = [t == 22 for t in range(100)]
        out = defence_split(seen, chased, events)
        self.assertEqual((out['def_fail_unseen'], out['def_fail_seen_unchased'], out['def_fail_seen_chased']), (1, 0, 1))
        self.assertAlmostEqual(out['defense_success_rate_seen'], 2 / 3)
        out = defence_split(seen, [False] * 100, events)
        self.assertEqual((out['def_fail_unseen'], out['def_fail_seen_unchased'], out['def_fail_seen_chased']), (1, 1, 0))
        out = defence_split([False] * 100, [False] * 100, [dict(step=5, event='collect')])
        self.assertEqual(out['def_fail_unseen'], 0)
        self.assertTrue(math.isnan(out['defense_success_rate_seen']))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestPeriodic(unittest.TestCase):
    """--eval-every during training, post-hoc dycon.periodic_eval, dashboard data."""

    @classmethod
    def setUpClass(cls):
        """One tiny run with a periodic evaluation every 48 steps (3 scenarios) and frozen schedules."""
        from dycon import train
        cls.tmp = tempfile.TemporaryDirectory()
        cls.results = Path(cls.tmp.name) / 'results'
        cfg_file = Path(cls.tmp.name) / 'small.yaml'
        cfg_file.write_text('env:\n  max_steps: 24\ntraining:\n  batch_size: 4\n  checkpoint_every: 48\n'
                            'evaluation:\n  n_envs: 2\ninherited_from_copa:\n  update_every: 16\n')
        cls.run_dir = cls.results / 'T_per' / 'dycon' / 'seed1003'
        code = train.main(['--tag', 'T_per', '--output', str(cls.run_dir), '--device', 'cpu', '--total-steps', '96',
                           '--n_envs', '2', '--seed', '1003', '--config', str(cfg_file), '--eval-every', '48',
                           '--eval-n', '3', '--freeze-schedules-at', '48'])
        assert code == 0

    @classmethod
    def tearDownClass(cls):
        """Remove the run."""
        cls.tmp.cleanup()

    def test_points_during_training(self):
        """Two points (48, 96): eval.json with mean / se / per-scenario values, CSV, TensorBoard tags."""
        from dycon.eval_metrics import METRICS, SPLIT_METRICS
        from dycon.periodic_eval import read_points
        points = read_points(self.run_dir)
        self.assertEqual([p['step'] for p in points], [48, 96])
        for p in points:
            self.assertEqual((p['set'], p['episodes'], p['freeze_schedules_at']), ('S5', 3, 48))
            for m in METRICS + SPLIT_METRICS:
                for k in ('mean', 'std', 'se', 'ci95', 'n'):
                    self.assertIn(k, p['metrics'][m])
            self.assertEqual(len(p['episode_rewards']), 3)
            self.assertTrue((self.run_dir / 'periodic_eval' / ('step_%09d' % p['step']) / 'weights' / 'agent.th').exists())
        csv_text = (self.run_dir / 'periodic_eval.csv').read_text()
        self.assertEqual(len(csv_text.strip().splitlines()), 1 + 2 * len(METRICS + SPLIT_METRICS))
        tags = {line.split(',')[1] for line in (self.run_dir / 'metrics.csv').read_text().splitlines()[1:]}
        self.assertTrue({'periodic_reward', 'periodic_reward_se', 'periodic_defenses_failed', 'div_loss',
                         'same_role_frac'} <= tags)

    def test_post_hoc_and_dashboard(self):
        """periodic_eval on the saved checkpoints; the dashboard serves the points and ignores the folder as a run."""
        from dycon.dashboard import api_periodic, api_periodic_index, find_runs
        from dycon.periodic_eval import checkpoint_steps, evaluate_spec, read_points
        self.assertEqual(checkpoint_steps(self.run_dir, 48), [48, 96])
        code = evaluate_spec('T_per/dycon/seed1003', every=96, episodes=2, device='cpu', redo=True, mps=False,
                             results=self.results)
        self.assertEqual(code, 0)
        self.assertEqual({p['step']: p['episodes'] for p in read_points(self.run_dir)}, {48: 3, 96: 2})
        root = self.results / 'T_per'
        self.assertEqual([r for r, _ in find_runs(root)], ['dycon/seed1003'])
        self.assertEqual(api_periodic_index(root)['runs'], [dict(id='dycon/seed1003', n=2, last=96)])
        data = api_periodic(root, 'dycon/seed1003')
        self.assertEqual((data['steps'], data['freeze_at']), ([48, 96], 48))
        self.assertEqual([len(v) for v in data['values']['reward']], [3, 2])
        self.assertIsNone(api_periodic(root, 'nope'))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestLegacyCli(unittest.TestCase):
    """dycon.evaluate keeps its --checkpoint interface."""

    def test_dispatch(self):
        """--checkpoint -> old evaluator (argparse error on a missing set), else final evaluation."""
        from unittest import mock
        from dycon import evaluate, final_eval
        with mock.patch.object(final_eval, 'main', return_value=7) as fe:
            self.assertEqual(evaluate.main(['--list-runs']), 7)
            fe.assert_called_once()
        with mock.patch.object(final_eval, 'main', return_value=7) as fe:
            with self.assertRaises(SystemExit):
                evaluate.main(['--checkpoint', '/nonexistent'])      # --scenario_set missing
            fe.assert_not_called()


if __name__ == '__main__':
    unittest.main()
