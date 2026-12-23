"""Saved comparisons (dycon4/eval_groups.py, user 2026-12-02): selection, order, most similar seeds, output folder.

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon4/tests -t .
"""
import csv
import json
import sys
import tempfile
import unittest
from datetime import date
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


def fake_eval(logdir, tag, seed, set_='S5', stamp='20261201-000000', reward=1.0, ckpt='best'):
    """One ``<tag>/dycon/seed<N>/evals/<set>_<ckpt>_<stamp>/eval.json`` (+ per-episode values)."""
    from dycon.eval_metrics import METRICS
    folder = logdir / tag / 'dycon' / ('seed%d' % seed) / 'evals' / ('%s_%s_%s' % (set_, ckpt, stamp))
    folder.mkdir(parents=True)
    data = dict(run='%s/dycon/seed%d' % (tag, seed), method='dycon', seed=seed, set=set_, checkpoint=ckpt,
                checkpoint_step=100, obs_mode='A', episodes=3, evaluated_utc='2026-12-01T00:00:%sZ' % stamp[-2:],
                metrics={m: dict(mean=reward, std=0.1, ci95=[reward - 0.1, reward + 0.1], n=3, median=reward,
                                 min=reward, max=reward) for m in METRICS},
                episode_rewards=[reward] * 3, per_episode={m: [reward] * 3 for m in METRICS if m != 'reward'})
    (folder / 'eval.json').write_text(json.dumps(data))
    return folder.relative_to(logdir).as_posix()


class TestSelection(unittest.TestCase):

    def test_newest_per_seed_folder_set_ckpt_and_excluded(self):
        """Newest evaluation per seed folder, only the asked set and best_val; excluded / unlisted seeds left out."""
        from dycon4 import eval_groups
        with tempfile.TemporaryDirectory() as d:
            logdir = Path(d)
            old = fake_eval(logdir, 'A', 1001, stamp='20261201-000001')
            new = fake_eval(logdir, 'A', 1001, stamp='20261201-000009')
            other = fake_eval(logdir, 'A', 1005)
            fake_eval(logdir, 'A', 1005, set_='S4')
            fake_eval(logdir, 'A', 1005, ckpt='last', stamp='20261201-000005')
            gone = fake_eval(logdir, 'A', 1003)
            fake_eval(logdir, 'B', 1001)
            with mock.patch('dycon4.compare.excluded', lambda tag: {1003: 'collapsed'} if tag == 'A' else {}):
                ids = eval_groups.select(logdir, ['A'], 'S5')
                self.assertEqual(sorted(ids), sorted([new, other]))
                self.assertNotIn(old, ids)
                self.assertNotIn(gone, ids)
                self.assertEqual(eval_groups.select(logdir, ['A'], 'S5', seeds={1005}), [other])
                self.assertEqual(len(eval_groups.select(logdir, ['A', 'B'], 'S5')), 3)

    def test_most_similar_keeps_the_mean(self):
        """The k seeds closest to the mean of all seeds (tr_AQMIX1's real S5 rewards -> 1003 1007 1013 1015 1017)."""
        from dycon4 import eval_groups
        rewards = {1001: 129.4, 1003: 117.6, 1005: 99.2, 1007: 106.1, 1009: 104.2, 1011: 98.8, 1013: 119.2,
                   1015: 110.7, 1017: 109.2, 1019: 143.2}
        means = {'aqmix': {s: {'reward': r} for s, r in rewards.items()}}
        with mock.patch('dycon4.compare.seed_means', lambda tag, set_='S5': means):
            got = eval_groups.most_similar('tr_AQMIX1', 5)
        self.assertEqual([s for _, s in got], [1003, 1007, 1013, 1015, 1017])
        self.assertEqual({m for m, _ in got}, {'aqmix'})


@unittest.skipUnless(HAS_MPL, 'matplotlib not installed; run inside the container')
class TestSave(unittest.TestCase):

    def test_writes_everything_in_input_order_and_refuses_existing(self):
        """Box plots / table / tier list / README in <root>/<date>_<name>/media; --order input keeps the --tags order."""
        from dycon4 import eval_groups
        with tempfile.TemporaryDirectory() as d:
            logdir, root = Path(d) / 'res', Path(d) / 'results'
            for tag, r in (('tr_A_v4', 2.0), ('tr_A_v4_obs02', 3.0), ('tr_A_v4_obsinf', 1.0)):
                for s in (1001, 1005):
                    fake_eval(logdir, tag, s, reward=r + (s - 1001) / 100)
            tags = ['tr_A_v4', 'tr_A_v4_obs02', 'tr_A_v4_obsinf']
            with mock.patch('dycon4.compare.excluded', lambda tag: {}), \
                    mock.patch('dycon4.compare.table', lambda *a, **k: ['rank run', '   1 tr_A_v4_obs02']):
                out = eval_groups.save('3_obs', 'S5', tags + ['tr_missing'], 'tr_A_v4', logdir, root, order='input')
                self.assertEqual(out, root / ('%s_3_obs' % date.today().isoformat()) / 'media')
                for f in ('boxplot_reward.png', 'table.png', 'table.csv', 'tier_list.txt', 'README.txt'):
                    self.assertTrue((out / f).exists(), f)
                rows = csv.DictReader((out / 'table.csv').read_text().splitlines())
                self.assertEqual([r['run / seed'].split(' / ')[0] for r in rows if r['row'] == 'run'], tags)
                self.assertIn('tr_missing', (out / 'README.txt').read_text())          # listed as not evaluated
                self.assertIn('tr_A_v4_obs02', (out / 'tier_list.txt').read_text())
                with self.assertRaises(SystemExit):                                     # never overwritten
                    eval_groups.save('3_obs', 'S5', tags, 'tr_A_v4', logdir, root)
                with self.assertRaises(SystemExit):                                     # nothing to compare
                    eval_groups.save('none', 'S3', tags, 'tr_A_v4', logdir, root)


if __name__ == '__main__':
    unittest.main()
