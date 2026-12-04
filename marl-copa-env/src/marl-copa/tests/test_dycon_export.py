"""Save buttons (user, 2026-11-22): training-dashboard export and eval-board export (dycon/export.py)."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    import torch
    from dycon_test_utils import cpu_config

SEEDS = (1001, 1003)
STEPS = (100, 200)


def fake_launch(root):
    """A 2-seed DyCon launch: metrics.csv, one strategy recording per step, a first checkpoint and best_val."""
    from dycon.config import dump
    from dycon.env.vec_env import VecEnv
    from dycon.methods import build, dims_from_obs
    cfg = cpu_config(env={'max_steps': 3})
    venv = VecEnv(cfg, 1, 0, in_process=True)
    dims = dims_from_obs(venv.reset(), cfg)
    venv.close()
    rng = np.random.default_rng(0)
    for k, seed in enumerate(SEEDS):
        run = root / 'dycon' / ('seed%d' % seed)
        run.mkdir(parents=True)
        dump(cfg, run)
        with open(run / 'metrics.csv', 'w') as f:
            f.write('env_steps,tag,value\n')
            for s in range(0, 1001, 100):
                f.write('%d,reward,%f\n' % (s, s / 100 + k))
        torch.manual_seed(seed)
        method = build(cfg, dims, train=True)
        for d in (run / 'checkpoints' / 'step_000000100', run / 'best_val'):
            d.mkdir(parents=True)
            method.save(d)
            dump(cfg, d)
        (run / 'best_val.json').write_text(json.dumps(dict(score=1.0, step=200)))
        (run / 'strategy').mkdir()
        for step in STEPS:
            T, N, m = 4, 3, 3
            P = rng.dirichlet(np.ones(m), size=(T, N, N))
            P[:, 2, 0] = np.nan                                    # agent 2 does not hold row 0
            np.savez_compressed(run / 'strategy' / ('step_%09d.npz' % step), P_own=P, D=rng.random(T),
                                alive=np.ones((T, N)), role_names=np.array(['collect', 'defend', 'deliver']),
                                events=np.zeros((0, 3)), step=step, scenario_id=0)
    return cfg


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestTrainingExport(unittest.TestCase):

    def test_options_and_selected_files(self):
        """Options list seeds / steps / checkpoints; only the selected seeds and steps are written."""
        from dycon.export import export_options, run_training_export
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'T'
            fake_launch(root)
            opts = export_options(root)['runs']
            self.assertEqual([r['id'] for r in opts], ['dycon/seed1001', 'dycon/seed1003'])
            self.assertEqual(opts[0]['strategy_steps'], list(STEPS))
            self.assertEqual((opts[0]['first_step'], opts[0]['end_label'], opts[0]['end_step']), (100, 'best', 200))
            out = root / 'exports' / 'x'
            man = run_training_export(root, ['dycon/seed1003'], [200, 999], out)
            files = set(man['files'])
            self.assertEqual(files, {'reward_mean_std.csv', 'reward_mean_std.png',
                                     'strategy_dycon_seed1003_step000000200.csv', 'strategy_dycon_seed1003_step000000200.png',
                                     'policy_first_dycon_seed1003_step000000100.gif',
                                     'policy_best_dycon_seed1003_step000000200.gif'})
            for f in files:
                self.assertTrue((out / f).stat().st_size > 0, f)
            self.assertEqual([s['step'] for s in man['skipped']], [999])          # not recorded: listed, not fatal
            rows = list(csv.DictReader((out / 'reward_mean_std.csv').read_text().splitlines()))
            # Seeds 1001 / 1003 have reward s/100 + 0 and + 1: mean s/100 + 0.5, std 0.5 (over BOTH seeds).
            last = rows[-1]
            self.assertAlmostEqual(float(last['reward_mean']), int(last['env_steps']) / 100 + 0.5, places=4)
            self.assertAlmostEqual(float(last['reward_std']), 0.5, places=4)
            srows = list(csv.DictReader((out / 'strategy_dycon_seed1003_step000000200.csv').read_text().splitlines()))
            self.assertEqual(len(srows), 4 * (9 - 1))                              # T x held entries (one NaN row)
            self.assertTrue(json.loads((out / 'manifest.json').read_text())['files'])

    def test_exports_folder_is_not_a_run(self):
        """results/<TAG>/exports/ never shows up as a run of the launch."""
        from dycon.dashboard import find_runs
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'T'
            (root / 'dycon' / 'seed1').mkdir(parents=True)
            (root / 'dycon' / 'seed1' / 'effective_config.yaml').write_text('{}')
            (root / 'exports' / 'x' / 'y').mkdir(parents=True)
            (root / 'exports' / 'x' / 'y' / 'effective_config.yaml').write_text('{}')
            self.assertEqual([r for r, _ in find_runs(root)], ['dycon/seed1'])

    def test_baseline_checkpoints_count(self):
        """COPA / A-QMIX checkpoints hold mac.th (not agent.th): still found for the GIFs."""
        from dycon.export import best_policy, checkpoints
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            for sub in ('checkpoints/step_000000100', 'checkpoints/step_000000300', 'best_val'):
                (run / sub).mkdir(parents=True)
                (run / sub / 'mac.th').write_bytes(b'x')
                (run / sub / 'effective_config.yaml').write_text('{}')
            (run / 'checkpoints' / 'step_000000200').mkdir()                    # incomplete: ignored
            self.assertEqual([s for s, _ in checkpoints(run)], [100, 300])
            self.assertEqual(best_policy(run)[0], 'best')
            (run / 'best_val' / 'mac.th').unlink()
            self.assertEqual(best_policy(run)[:2], ('last', 300))

    def test_status_guard(self):
        """export_status refuses path tricks and unknown ids."""
        from dycon.export import export_status
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(export_status(d, '../x'))
            self.assertIsNone(export_status(d, 'nope'))


def fake_evals(logdir):
    """Two seeds of one launch with per-episode values."""
    from dycon.eval_metrics import METRICS
    ids = []
    for k, seed in enumerate((1001, 1003)):
        folder = logdir / 'T' / 'dycon' / ('seed%d' % seed) / 'evals' / 'S5_best_20261122-000000'
        folder.mkdir(parents=True)
        vals = {m: [float(k + i) for i in range(5)] for m in METRICS}
        data = dict(run='T/dycon/seed%d' % seed, method='dycon', seed=seed, set='S5', checkpoint='best',
                    checkpoint_step=1000, obs_mode='A', episodes=5, evaluated_utc='2026-11-22T00:00:0%dZ' % k,
                    metrics={m: dict(mean=k + 2.0, std=1.4, ci95=[k + 1.0, k + 3.0], n=5, median=k + 2.0, min=k, max=k + 4.0)
                             for m in METRICS},
                    episode_rewards=vals['reward'], per_episode={m: v for m, v in vals.items() if m != 'reward'})
        (folder / 'eval.json').write_text(json.dumps(data))
        ids.append(folder.relative_to(logdir).as_posix())
    return ids


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestEvalExport(unittest.TestCase):

    def test_training_curves(self):
        """With val_history.csv / best_val.json the Save also writes training_curves.png / .csv (best row marked)."""
        from dycon.export import export_evals
        with tempfile.TemporaryDirectory() as d:
            logdir = Path(d)
            ids = fake_evals(logdir)
            for k, i in enumerate(ids):
                run = (logdir / i).parent.parent
                (run / 'val_history.csv').write_text('env_steps,val_M1_mean,val_M1_std,val_M5_disagreement,n_scenarios\n'
                                                     '100,1.0,0,,200\n200,%d.0,0,,200\n' % (5 + k))
                (run / 'best_val.json').write_text(json.dumps(dict(score=5.0 + k, step=200)))
            man = export_evals(logdir, ids, 'boxrun', logdir / 'exports' / 'tc')
            self.assertIn('training_curves.png', man['files'])
            rows = list(csv.DictReader((logdir / 'exports' / 'tc' / 'training_curves.csv').read_text().splitlines()))
            curve = [r for r in rows if r['row'] == 'curve']
            best = [r for r in rows if r['row'] == 'mean_best']
            self.assertEqual(len(curve), 2)                                        # one run, 2 checkpoints: mean +- std
            self.assertEqual([float(r['mean']) for r in curve], [1.0, 5.5])        # seeds 5 and 6 at step 200
            self.assertAlmostEqual(float(curve[1]['std']), 0.7071, places=3)
            self.assertEqual(len(best), 1)                                         # one marker per run
            self.assertEqual((int(best[0]['env_steps']), float(best[0]['mean'])), (200, 5.5))
            self.assertTrue((logdir / 'exports' / 'tc' / 'training_curves.png').stat().st_size > 1000)

    def test_boxplots_and_table(self):
        """Every metric gets a box plot; the table has the run row (mean +- std over seeds) and the seed rows."""
        from dycon.eval_metrics import METRICS
        from dycon.export import export_evals
        with tempfile.TemporaryDirectory() as d:
            logdir = Path(d)
            ids = fake_evals(logdir)
            for mode in ('boxrun', 'boxseed'):
                out = logdir / 'exports' / mode
                man = export_evals(logdir, ids, mode, out)
                for m in METRICS:
                    self.assertTrue((out / ('boxplot_%s.png' % m)).exists(), m)
                self.assertTrue((out / 'table.png').exists())
                self.assertNotIn('training_curves.png', man['files'])          # the fake runs have no history
            rows = list(csv.DictReader((logdir / 'exports' / 'boxrun' / 'table.csv').read_text().splitlines()))
            self.assertEqual([r['row'] for r in rows], ['run', 'seed', 'seed'])
            self.assertAlmostEqual(float(rows[0]['reward_mean']), 2.5)            # seed means 2 and 3
            self.assertAlmostEqual(float(rows[0]['reward_std']), 0.70710678, places=6)
            self.assertEqual(rows[1]['reward_ci95_lo'], '1.0')
            self.assertEqual(len(man['evals']), 2)
            with self.assertRaises(ValueError):
                export_evals(logdir, ['nope'], 'boxrun', logdir / 'exports' / 'none')

    def test_run_order(self):
        """order= (dycon4.eval_groups --order input, 2026-12-02): boxes / table rows follow the given tags; default alphabetical."""
        from dycon.export import export_evals
        with tempfile.TemporaryDirectory() as d:
            logdir = Path(d)
            ids = fake_evals(logdir)
            for k, seed in enumerate((1001, 1003)):                     # a second launch 'A' (sorts before 'T')
                src = logdir / 'T' / 'dycon' / ('seed%d' % seed) / 'evals' / 'S5_best_20261122-000000' / 'eval.json'
                dst = logdir / 'A' / 'dycon' / ('seed%d' % seed) / 'evals' / 'S5_best_20261122-000000'
                dst.mkdir(parents=True)
                (dst / 'eval.json').write_text(src.read_text().replace('"T/dycon', '"A/dycon'))
                ids.append(dst.relative_to(logdir).as_posix())

            def runs(out):
                rows = csv.DictReader((out / 'table.csv').read_text().splitlines())
                return [r['run / seed'].split(' / ')[0] for r in rows if r['row'] == 'run']
            export_evals(logdir, ids, 'boxrun', logdir / 'e1')
            export_evals(logdir, ids, 'boxrun', logdir / 'e2', order=['T', 'A'])
            self.assertEqual(runs(logdir / 'e1'), ['A', 'T'])
            self.assertEqual(runs(logdir / 'e2'), ['T', 'A'])

    def test_page_has_save(self):
        """Both pages carry their Save button and route."""
        from dycon import dashboard, eval_dashboard
        self.assertIn('/api/export?runs=', dashboard.PAGE)
        self.assertIn('id="save-panel"', dashboard.PAGE)
        self.assertIn("/api/export?ids=", eval_dashboard.PAGE)
        self.assertIn('id="save"', eval_dashboard.PAGE)


if __name__ == '__main__':
    unittest.main()
