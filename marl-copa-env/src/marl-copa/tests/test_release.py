"""Release isolation, integrity checks under -O, and common log validation."""
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from support.common import ROOT, digest, verify_files
from support.config import load_config
from support.plotting import plot_evaluation
from support.summarization import load_episodes

spec = importlib.util.spec_from_file_location('prepare_release', ROOT / 'scripts/prepare_release.py')
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseTests(unittest.TestCase):
    """Release packaging and provenance guarantees."""
    def test_allowlist_preserves_runtime_inputs_and_omits_generated_or_local_files(self):
        """A release contains exactly the allowlisted runtime files and no generated or local data."""
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'release'
            report = release.prepare(output)
            metadata = json.loads((output / 'copa/UPSTREAM.json').read_text())
            verify_files(output / 'copa', metadata['source_sha256'])
            self.assertEqual(report['runtime_source_files'], 46)
            self.assertEqual(report['omitted_upstream_generated_files'], 30)
            self.assertEqual(len(metadata['upstream_source_sha256']), 76)
            self.assertEqual(digest(output / 'copa/test.npy'), digest(ROOT / 'copa/test.npy'))
            self.assertFalse((output / 'main.py').exists())
            self.assertFalse((output / 'tests/test_training.py').exists())
            for path in output.rglob('*'):
                relative = path.relative_to(output)
                self.assertFalse(set(relative.parts) & {'src-2', 'results', 'logs', '__pycache__', '.git'})
                self.assertFalse(any(part.endswith('.egg-info') for part in relative.parts))
            self.assertNotIn('RAW_UPSTREAM_ONLY', (output / '.gitignore').read_text())
            with self.assertRaises(FileExistsError):
                release.prepare(output)

    def test_credential_match_refuses_export_before_creating_output(self):
        """A credential-like string aborts the release before any output directory exists."""
        with tempfile.TemporaryDirectory() as temp:
            clean = Path(temp) / 'clean'
            release.prepare(clean)
            (clean / 'scripts/unsafe.py').write_text("wandb.login(key='" + 'a' * 40 + "')\n")
            destination = Path(temp) / 'refused'
            with self.assertRaisesRegex(ValueError, 'Possible embedded credential'):
                release.prepare(destination, clean)
            self.assertFalse(destination.exists())

    def test_unlisted_files_do_not_enter_training_snapshot(self):
        """Files not pinned in UPSTREAM.json are never copied into an experiment's source/."""
        from support.training import prepare
        with tempfile.TemporaryDirectory() as temp:
            clean = Path(temp) / 'clean'
            release.prepare(clean)
            (clean / 'copa/unlisted.py').write_text("raise RuntimeError('must not execute')\n")
            config = load_config(ROOT / 'configs/smoke.yaml', {'experiment': {'methods': ['copa']}})
            output = Path(temp) / 'experiment'
            with patch('support.training.ROOT', clean), patch('support.training.preflight'):
                prepare(config, output)
            self.assertFalse((output / 'source/unlisted.py').exists())
            manifest = json.loads((output / 'manifest.json').read_text())
            verify_files(output / 'source', manifest['source_sha256'])

    def test_integrity_checks_survive_python_optimization(self):
        """Integrity checks still fail under ``python -O`` (they do not rely on assert)."""
        program = """
from types import SimpleNamespace
from support.event_metrics import EventMetrics, NativeGif
agent = SimpleNamespace(i=0, alive=True, hold=1)
world = SimpleNamespace(agents=[agent], landmarks=[None]*7 + [SimpleNamespace(alive=True)])
tracker = EventMetrics(SimpleNamespace(world=world, reward_callback=lambda a,w: 0))
try:
    tracker.finish(0)
except RuntimeError:
    pass
else:
    raise SystemExit('Inventory check disappeared under -O')
try:
    NativeGif('unused.gif',12).close()
except RuntimeError:
    pass
else:
    raise SystemExit('Frame check disappeared under -O')
"""
        result = subprocess.run([sys.executable, '-O', '-B', '-c', program], cwd=str(ROOT),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_plot_rejects_duplicate_episodes_using_same_validation_as_summary(self):
        """Plotting rejects duplicate episodes with the same validation as the summary."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = dict(condition='copa', environment='five_agents', training_seed=0, episode=0,
                       undiscounted_team_return=1, resource_pickups=1, resource_deliveries=0,
                       defense_successes=0, defense_failures=0)
            with (root / 'task_metrics.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
                writer.writerows([row, row])
            with self.assertRaisesRegex(ValueError, 'Duplicate episode'):
                plot_evaluation(root, root, ['copa'])
            self.assertFalse((root / 'evaluation_comparison.pdf').exists())

    def test_malformed_csv_headers_and_extra_fields_are_rejected(self):
        """Episode logs with duplicate headers or extra fields are rejected."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'task_metrics.csv'
            path.write_text('condition,condition\ncopa,copa\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate episode log columns'):
                load_episodes(path)
            path.write_text('condition,environment,training_seed,episode,undiscounted_team_return,'
                            'resource_pickups,resource_deliveries,defense_successes,defense_failures\n'
                            'copa,five_agents,0,0,0,0,0,0,0,EXTRA\n')
            with self.assertRaisesRegex(ValueError, 'Too many CSV fields'):
                load_episodes(path)


if __name__ == '__main__':
    unittest.main()
