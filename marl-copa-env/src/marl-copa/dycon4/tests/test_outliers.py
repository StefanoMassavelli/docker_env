"""Outlier rule of the 12-seed campaign (dycon4/outliers.py) and the "+" run names (dycon/config.py, user 2026-12-02).

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon4/tests -t .
"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import yaml
    HAS_YAML = True
except ImportError:      # pragma: no cover
    HAS_YAML = False


class TestFarthest(unittest.TestCase):

    def test_two_high_two_low_one_each(self):
        """The 2 seeds with the largest |reward - median|: 2 high, 2 low or 1 + 1, as they come."""
        from dycon4.outliers import farthest
        base = {s: 100.0 for s in range(1001, 1021, 2)}           # 10 seeds at 100
        high = {**base, 1001: 150.0, 1003: 140.0}
        low = {**base, 1005: 50.0, 1007: 60.0}
        both = {**base, 1009: 150.0, 1011: 45.0, 1013: 110.0}
        self.assertEqual(farthest(high)[1], [1001, 1003])
        self.assertEqual(farthest(low)[1], [1005, 1007])
        self.assertEqual(farthest(both)[1], [1009, 1011])
        self.assertEqual(farthest({1: 1.0, 2: 2.0})[1], [])         # too few seeds: nothing removed

    def test_real_aqmix_and_ties(self):
        """tr_AQMIX1's S5 rewards -> 1001 and 1019 (median 109.95); a tie goes to the lower seed."""
        from dycon4.outliers import farthest
        r = {1001: 129.4, 1003: 117.6, 1005: 99.2, 1007: 106.1, 1009: 104.2, 1011: 98.8, 1013: 119.2,
             1015: 110.7, 1017: 109.2, 1019: 143.2}
        med, out = farthest(r)
        self.assertAlmostEqual(med, 109.95)
        self.assertEqual(out, [1001, 1019])
        self.assertEqual(farthest({1: 0.0, 2: 10.0, 3: 5.0, 4: 5.0}, k=1)[1], [1])   # |0-5| = |10-5|: lower seed


@unittest.skipUnless(HAS_YAML, 'PyYAML not installed')
class TestAppend(unittest.TestCase):

    def test_appends_keeps_existing_and_is_idempotent(self):
        """New sections are appended as text (comments kept); listed seeds are skipped; never rewritten."""
        from dycon4.outliers import append_excluded
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'excluded.yaml'
            path.write_text('# comment kept\ntr_AQF_mem:\n  1003: "collapsed run"\n')
            added = append_excluded({'+v4A_std': {1001: 'rule', 1019: 'rule'}}, path)
            self.assertEqual(added, {'+v4A_std': [1001, 1019]})
            data = yaml.safe_load(path.read_text())
            self.assertEqual(data['tr_AQF_mem'], {1003: 'collapsed run'})
            self.assertEqual(sorted(data['+v4A_std']), [1001, 1019])
            self.assertIn('# comment kept', path.read_text())
            self.assertEqual(append_excluded({'+v4A_std': {1001: 'rule'}}, path), {})    # already listed
            with self.assertRaises(SystemExit):                                            # new seed, existing section
                append_excluded({'tr_AQF_mem': {1005: 'rule'}}, path)
            self.assertEqual(yaml.safe_load(path.read_text())['tr_AQF_mem'], {1003: 'collapsed run'})


class TestPlusTags(unittest.TestCase):

    def test_check_tag(self):
        """One leading "+" marks a confirmed run; everything else as before."""
        from dycon.config import check_tag
        for ok in ('+v4A_std', '+AQMIX_memComm', 'tr_A_v4', 'run.1-a'):
            self.assertEqual(check_tag(ok), ok)
        for bad in ('+', '++v4', '+_x', 'a+b', 'a/b', '', '-x', '+v4 A'):
            with self.assertRaises(ValueError, msg=bad):
                check_tag(bad)


if __name__ == '__main__':
    unittest.main()
