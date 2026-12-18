"""Report figures (dycon4/report_figures.py, user 2026-12-04): every file written with the date prefix, table order and
values, trend-curve means, refusal of an existing folder.

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon4/tests -t .
"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import matplotlib  # noqa: F401
    HAS_MPL = True
except ImportError:      # pragma: no cover
    HAS_MPL = False

SETS = ('S5', 'S4', 'S3', 'S5_inv2', 'S5_inv3')


def fake_run(logdir, tag, base, seeds=(1001, 1005)):
    """Two seeds of ``tag``: final evaluations on every set (reward = base + seed offset) and a Val history."""
    from dycon.eval_metrics import METRICS
    for k, seed in enumerate(seeds):
        run = logdir / tag / 'dycon' / ('seed%d' % seed)
        for set_ in SETS:
            folder = run / 'evals' / ('%s_best_20261204-000000' % set_)
            folder.mkdir(parents=True)
            r = base + 2.0 * k
            data = dict(run='%s/dycon/seed%d' % (tag, seed), method='dycon', seed=seed, set=set_, checkpoint='best',
                        checkpoint_step=200, obs_mode='A', episodes=3, evaluated_utc='2026-12-04T00:00:00Z',
                        metrics={m: dict(mean=(r if m == 'reward' else 0.5), std=0.1, ci95=[0, 1], n=3, median=r,
                                         min=r, max=r) for m in METRICS},
                        episode_rewards=[r - 1, r, r + 1], per_episode={m: [0.5] * 3 for m in METRICS if m != 'reward'})
            (folder / 'eval.json').write_text(json.dumps(data))
        (run / 'best_val').mkdir()
        (run / 'val_history.csv').write_text('env_steps,val_M1_mean\n100,1.0\n200,%.1f\n' % (base / 10 + k))
        (run / 'best_val.json').write_text(json.dumps(dict(step=200, score=base / 10 + k)))


@unittest.skipUnless(HAS_MPL, 'matplotlib not installed; run inside the container')
class TestReportFigures(unittest.TestCase):

    def test_all_figures_table_and_trend(self):
        from dycon4 import report_figures as rf
        with tempfile.TemporaryDirectory() as d:
            logdir, out = Path(d) / 'res', Path(d) / 'results' / 'figs'
            out.parent.mkdir()
            tags = [t for t, _, _ in rf.METHODS] + [t for t, _ in rf.OBS_A + rf.OBS_B_ANGLE + rf.OBS_B_RANGE] + \
                ['tr_Bego_v4_c120r325']
            base = {t: 100.0 + 10 * k for k, t in enumerate(dict.fromkeys(tags))}
            for t, b in base.items():
                fake_run(logdir, t, b)
            with mock.patch('dycon4.compare.excluded', lambda tag: {}), \
                    mock.patch('dycon4.curves.find_run', lambda tag: logdir / tag), \
                    mock.patch('dycon4.curves.excluded', lambda tag: {}):
                files = rf.make(logdir, out)
                date = rf.Out.date
                for name in ('methods_box_S5', 'methods_box_S4', 'methods_box_S3', 'methods_box_S5_S4_S3',
                             'methods_training_curves', 'methods_tasks_S5', 'methods_box_S5_inv2',
                             'methods_box_S5_inv3', 'obsA_box_S5', 'obsB_angle_box_S5', 'obsB_range_box_S5',
                             'modes_box_S5', 'modes_box_S5_inv3'):
                    self.assertIn('%s_%s.png' % (date, name), files)
                    self.assertTrue((out / ('%s_%s.png' % (date, name))).stat().st_size > 1000, name)
                    self.assertTrue((out / ('%s_%s.pdf' % (date, name))).exists(), name)
                # table: tier list by reward (the methods got growing bases: A-QMIX lowest, DyCon v4 highest)
                rows = list(csv.DictReader((out / ('%s_methods_tasks_S5.csv' % date)).read_text().splitlines()))
                self.assertEqual([r['method'] for r in rows], [lbl for _, lbl, _ in reversed(rf.METHODS)])
                self.assertAlmostEqual(float(rows[0]['reward_mean']), base['tr_A_v4'] + 1.0)      # seeds base, base+2
                self.assertAlmostEqual(float(rows[0]['reward_std']), 1.41421356, places=6)
                # trend: the README lists the mean of the seed means per radius
                readme = (out / ('%s_README.txt' % date)).read_text()
                self.assertIn('0.2 L %.1f' % (base['tr_A_v4_obs02'] + 1.0), readme)
                with self.assertRaises(SystemExit):                              # never overwritten
                    rf.make(logdir, out)


if __name__ == '__main__':
    unittest.main()
