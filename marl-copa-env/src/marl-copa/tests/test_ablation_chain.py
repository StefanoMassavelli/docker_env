"""Ablation chain 2026-12-17: the progress one-liner (no torch needed; dycon42's results root: dycon42/tests/test_v42_paths)."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def progress_module():
    spec = importlib.util.spec_from_file_location('progress_abl', ROOT / 'scripts' / 'progress_ablations_20261217.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestProgress(unittest.TestCase):

    def test_line(self):
        """Training steps done over all 8 arms; the current arm is the first unfinished one."""
        mod = progress_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(mod.line(root), 'Ablations 0 % · now v4.3, 0 %')
            v43 = root / mod.BLOCKS[0][1] / 'dycon'
            for s in mod.S6:
                (v43 / ('seed%d' % s)).mkdir(parents=True)
                (v43 / ('seed%d' % s) / 'completed.json').write_text('{}')
            run = root / mod.BLOCKS[1][1] / 'dycon' / 'seed1001'
            run.mkdir(parents=True)
            (run / 'progress.json').write_text(json.dumps({'step': mod.STEPS * 3}))   # 3 seeds' worth: capped at 1
            self.assertEqual(mod.line(root), 'Ablations 15 % · now v4.2 noGRU, 17 %')
            (root / 'results').mkdir()
            (root / 'results' / 'chain_ablations_20261217.log').write_text('=== all done chain_ablations_20261217\n')
            self.assertEqual(mod.line(root), 'Ablations 15 % · finished')


if __name__ == '__main__':
    unittest.main()
