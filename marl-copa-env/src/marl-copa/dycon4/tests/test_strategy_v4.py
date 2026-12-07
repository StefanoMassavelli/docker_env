"""Strategy matrix for v4 (user, 2026-12-07): 5 named jobs R / G / B / I / S, each cell = argmax letter + its probability,
colour = role temperature (blended toward grey by 1 - p); v1 / v2 (3 latent roles) unchanged.

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon4/tests -t .
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:      # pragma: no cover
    HAS_TORCH = False

if HAS_TORCH:
    from dycon4.install import install
    install()                                   # the v4 config keys must exist before dycon.config loads them


class TestNamesAndColours(unittest.TestCase):

    def test_letters(self):
        from dycon.strategy import V4_JOB_NAMES, is_job_plan, role_letters
        self.assertEqual(role_letters(list(V4_JOB_NAMES)), list('RGBIS'))
        self.assertTrue(is_job_plan(list('RGBIS')))
        self.assertEqual(role_letters(['collect', 'role 1 (~deliver)', 'defend']), ['c', 'r', 'D'])   # v2 unchanged
        self.assertFalse(is_job_plan(['c', 'r', 'D']))

    def test_temperature_and_ink(self):
        from dycon.strategy import LETTER_RGB, ink, temperature_rgb
        self.assertEqual(temperature_rgb(LETTER_RGB['R'], 1.0), LETTER_RGB['R'])          # sure: the pure colour
        self.assertEqual(temperature_rgb(LETTER_RGB['I'], 0.0), (128, 128, 128))          # unsure: grey
        self.assertEqual(temperature_rgb((0, 0, 0), 0.5), (64, 64, 64))
        self.assertEqual(ink(LETTER_RGB['I']), (255, 255, 255))                           # white text on black
        self.assertEqual(ink(LETTER_RGB['S']), (0, 0, 0))                                 # black text on white


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestRecording(unittest.TestCase):

    def test_job_names_from_config(self):
        from dycon.config import load
        from dycon.strategy import V4_JOB_NAMES, job_names
        from dycon4.install import V4_CONFIG
        self.assertEqual(job_names(load(V4_CONFIG, {'device': 'cpu'})), list(V4_JOB_NAMES))
        self.assertIsNone(job_names(load(None, {'device': 'cpu'})))                     # v2 config: latent roles

    def test_v4_record_export_and_gif(self):
        """A fresh v4 agent: the recording names the 5 jobs; the export draws letter + probability; the GIF renders."""
        from dycon.config import load
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.vec_env import stack
        from dycon.export import strategy_export
        from dycon.methods import build, dims_from_obs
        from dycon.strategy import V4_JOB_NAMES, export_gif, load_json, record_checkpoint
        from dycon4.install import V4_CONFIG
        cfg = load(V4_CONFIG, {'device': 'cpu'})
        env = DynamicResourceEnv(cfg)
        method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            record_checkpoint(method, cfg, run, 100, role_names=['collect', 'deliver', 'role 2', 'role 3', 'defend'])
            data = load_json(run, 100)
            self.assertEqual(data['role_names'], list(V4_JOB_NAMES))                     # job names, not the rough match
            self.assertEqual(data['role_letters'], list('RGBIS'))
            files = strategy_export(run, 100, run, 'v4')
            self.assertIn('v4.png', files)
            self.assertTrue((run / 'v4.png').stat().st_size > 5000)
            rows = list(csv.DictReader((run / 'v4.csv').read_text().splitlines()))
            self.assertTrue(rows and {r['role_letter'] for r in rows} <= set('RGBIS'))
            gif = export_gif(run / 'strategy' / 'step_000000100.npz', run / 'v4.gif')
            self.assertTrue(gif.stat().st_size > 5000)


class TestPage(unittest.TestCase):

    def test_page_draws_jobs(self):
        from dycon import dashboard
        page = dashboard.STRATEGY_PAGE if hasattr(dashboard, 'STRATEGY_PAGE') else Path(dashboard.__file__).read_text()
        for needle in ("I: '#000000'", "S: '#ffffff'", 'function temperature(', 'function jobPlan(', 'toFixed(2)'):
            self.assertIn(needle, page)


if __name__ == '__main__':
    unittest.main()
