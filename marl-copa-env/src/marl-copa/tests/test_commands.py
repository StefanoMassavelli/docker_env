"""The "How to run" list (dycon/commands.py, docs/COMMANDS.md) stays true.

* every entry point prints it at the end of --help;
* every scripts/*.sh and every python module it names exists; COMMANDS.md names the same wrappers;
* the documented training forms parse (flags exist; run_seeds --dry_run resolves them).
"""
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINTS = ('dycon.train', 'dycon.run_seeds', 'dycon.evaluate', 'dycon.final_eval', 'dycon.eval_dashboard',
                'dycon.aggregate_final_eval', 'dycon.launch_dashboards', 'dycon.dashboard')


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestCommands(unittest.TestCase):
    """Help epilogs, referenced files, documented flags."""

    def test_help_epilog(self):
        """Each entry point's --help ends with the How-to-run list."""
        for module in ENTRY_POINTS:
            out = subprocess.run([sys.executable, '-B', '-m', module, '--help'], cwd=ROOT, capture_output=True,
                                 text=True, timeout=120)
            self.assertEqual(out.returncode, 0, module + out.stderr[-500:])
            self.assertIn('How to run', out.stdout, module)
            self.assertIn('scripts/final_eval.sh --run', out.stdout, module)

    def test_referenced_files_exist(self):
        """Every wrapper / module named in the list and in COMMANDS.md exists."""
        from dycon.commands import HOW_TO_RUN
        doc = (ROOT / 'docs' / 'COMMANDS.md').read_text()
        # lines kept as the record of removed scripts are tagged "(historical" and are not checked (user rule:
        # documents are extended, never shortened)
        doc = '\n'.join(line for line in doc.splitlines() if '(historical' not in line)
        # with the package prefix (dycon4/scripts/...): package chains are checked too (user 2026-12-18)
        scripts = set(re.findall(r'(?:(?:dycon\w*|archive)/)?scripts/[\w.]+\.sh', HOW_TO_RUN + doc))
        self.assertGreaterEqual(len(scripts), 5)
        for s in scripts:
            self.assertTrue((ROOT / s).exists(), s)
        for m in set(re.findall(r'-m (dycon\.[\w.]+)', doc)):
            self.assertTrue((ROOT / (m.replace('.', '/') + '.py')).exists(), m)
        for s in re.findall(r'scripts/[\w.]+\.sh', HOW_TO_RUN):
            self.assertIn(s, doc)

    def test_documented_training_flags(self):
        """The documented mode A / B / B+ego forms parse into the expected configuration."""
        from dycon.config import from_cli
        cfg = from_cli(['--obs-mode', 'B', '--ego', '--fov-deg', '120', '--fov-range-m', '1.5', '--seed', '1001',
                        '--total_steps', '1000000', '--strategy_matrix'])[0]
        self.assertEqual((cfg.obs.mode, cfg.obs.ego, cfg.obs.fov_deg, cfg.obs.fov_range_m), ('B', True, 120, 1.5))
        self.assertEqual((cfg.seed, cfg.training.total_steps, cfg.strategy_matrix), (1001, 1000000, True))
        out = subprocess.run([sys.executable, '-B', '-m', 'dycon.run_seeds', '--tag', 'zz_never_created',
                              '--seeds', '1001', '1003', '--obs-mode', 'B', '--fov-deg', '360', '--fov-range-m', '0.65',
                              '--dry_run'], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        self.assertEqual(out.stdout.count('-m dycon.train'), 2)
        self.assertFalse((ROOT / 'results' / 'zz_never_created').exists())


if __name__ == '__main__':
    unittest.main()
