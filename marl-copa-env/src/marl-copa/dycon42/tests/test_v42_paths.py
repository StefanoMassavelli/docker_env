"""DyCon v4.2 in the results layout of 2026-12-17: results root and the homogeneity run lookup (user 2026-12-18).

Run inside the container, from /root/marl-copa:  python3 -B -m unittest dycon42.tests.test_v42_paths
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dycon import paths   # noqa: E402
from dycon42 import homogeneity   # noqa: E402
from dycon42.install import v42_root   # noqa: E402


class TestV42Paths(unittest.TestCase):

    def test_v42_root(self):
        """New v4.2 runs go to $DYCON_RESULTS_ROOT (nested ablation folders too), as every package's runs."""
        with mock.patch.dict(os.environ, {paths.RESULTS_ENV: 'ablations/v4.2/noGRU/data'}):
            self.assertEqual(v42_root(), paths.ROOT / 'ablations/v4.2/noGRU/data')

    def test_homogeneity_root(self):
        """--root DATA reads DATA/<TAG> (nested or absolute); without it the run is looked up with find_run."""
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp, 'ablations/v4.2/noGRU/data')
            (data / 'T' / 'dycon').mkdir(parents=True)
            for argv in (['--root', str(data), '--tag', 'T'], ['--tag', 'T']):
                out = io.StringIO()
                with mock.patch.object(paths, 'find_run', lambda tag: data / tag), contextlib.redirect_stdout(out):
                    self.assertEqual(homogeneity.main(argv), 2)          # no best_val checkpoint
                self.assertIn('under %s' % (data / 'T' / 'dycon'), out.getvalue())
            with mock.patch.object(paths, 'find_run', lambda tag: None), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(homogeneity.main(['--tag', 'missing']), 2)


if __name__ == '__main__':
    unittest.main()
