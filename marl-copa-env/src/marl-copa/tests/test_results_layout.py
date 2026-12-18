"""Results layout of 2026-12-17: run lookup, results root, moved paths (dycon/paths.py). No torch needed."""
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dycon import paths   # noqa: E402


class TestLayout(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        patcher = mock.patch.object(paths, 'ROOT', self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def run_dir(self, rel):
        (self.root / rel).mkdir(parents=True)
        return self.root / rel

    def test_find_run_order(self):
        """results/*/data first, then ablations/*/*/data, then archive/*/data; sorted inside a group; None if none."""
        self.run_dir('archive/v5/data/T')
        abl = self.run_dir('ablations/v4.2/noGRU/data/T')
        self.assertEqual(paths.find_run('T'), abl)
        self.run_dir('results/2026-12-12_v42/data/T')
        first = self.run_dir('results/2026-12-07_v4/data/T')
        self.assertEqual(paths.find_run('T'), first)
        self.assertEqual(paths.find_run('+v4A_std'), None)
        self.run_dir('archive/v5/data/+v5A_fl')
        self.assertEqual(paths.find_run('+v5A_fl'), self.root / 'archive/v5/data/+v5A_fl')
        self.assertEqual(paths.run_roots()[0], self.root / 'results/2026-12-07_v4/data')

    def test_results_root(self):
        """$DYCON_RESULTS_ROOT (relative to ROOT or absolute), else results/<today>_<label>/data."""
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(paths.results_root('v4'), self.root / 'results' / ('%s_v4' % date.today()) / 'data')
        with mock.patch.dict(os.environ, {paths.RESULTS_ENV: 'ablations/v4.2/noGRU/data'}):
            self.assertEqual(paths.results_root('v4'), self.root / 'ablations/v4.2/noGRU/data')
        with mock.patch.dict(os.environ, {paths.RESULTS_ENV: '/elsewhere/data'}):
            self.assertEqual(paths.results_root('v4'), Path('/elsewhere/data'))
        self.assertEqual(paths.media_dir('figs'), self.root / 'results' / ('%s_figs' % date.today()) / 'media')

    def test_moved(self):
        """archive/MOVES.tsv (old, new|DELETED, bytes): moved runs, files, and folders split into media/ + data/."""
        (self.root / 'archive').mkdir()
        (self.root / 'archive' / 'MOVES.tsv').write_text(
            'old\tnew\tbytes\n'
            'results_v4/+v4A_std\tresults/2026-12-06_seeds12/data/+v4A_std\t9\n'
            'r_evals/seeds12/12seeds_S5/box.png\tresults/2026-12-06_seeds12/media/12seeds_S5/box.png\t1\n'
            'r_evals/seeds12/12seeds_S5/table.csv\tresults/2026-12-06_seeds12/data/12seeds_S5/table.csv\t1\n'
            'r_evals/ram_20261214/x.log\tDELETED\t1\n')
        new = self.root / 'results/2026-12-06_seeds12'
        self.assertEqual(paths.moved('results_v4/+v4A_std/dycon'), [new / 'data/+v4A_std/dycon'])      # below a run
        self.assertEqual(paths.moved('r_evals/seeds12/12seeds_S5/table.csv'), [new / 'data/12seeds_S5/table.csv'])
        self.assertEqual(paths.moved('r_evals/seeds12/12seeds_S5'),                                      # split folder
                         [new / 'data/12seeds_S5', new / 'media/12seeds_S5'])
        self.assertEqual(paths.moved('r_evals/seeds1'), [self.root / 'r_evals/seeds1'])                # not a prefix
        self.assertEqual(paths.moved('r_evals/ram_20261214'), [self.root / 'r_evals/ram_20261214'])     # deleted

    def test_final_eval_launch_root(self):
        """dycon.final_eval: a tag missing from the default root is taken from find_run."""
        try:
            from dycon.final_eval import launch_root
        except ImportError:                                 # pragma: no cover - host without numpy
            self.skipTest('numpy not installed; run inside the container')
        run = self.run_dir('ablations/v4/noplan/data/T')
        today = self.run_dir('results/today/data/U')
        self.assertEqual(launch_root('T/dycon/seed1001', today.parent), run.parent)
        self.assertEqual(launch_root('U', today.parent), today.parent)
        self.assertEqual(launch_root('missing', today.parent), today.parent)


if __name__ == '__main__':
    unittest.main()
