"""Tests of the parallel job runner (dycon/jobs.py) and the run_seeds CLI.

Dummy ``python -c`` jobs stand in for training runs: they record their start /
end times and their CUDA_VISIBLE_DEVICES, then write ``completed.json``
(or exit with an error).
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

from dycon.jobs import Job, eta_seconds, parse_progress, run_jobs   # noqa: E402

DUMMY = '''
import json, os, sys, time
out, seconds, code = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
start = time.time(); time.sleep(seconds)
os.makedirs(out, exist_ok=True)
json.dump(dict(start=start, end=time.time(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
               omp=os.environ.get("OMP_NUM_THREADS")), open(os.path.join(out, "times.json"), "w"))
if code == 0:
    open(os.path.join(out, "completed.json"), "w").write("{}")
print("it     10  step     12760  eps 0.172  reward(100)   -6.000  22s")
sys.exit(code)
'''


def dummy_job(tmp, name, seconds=0.3, code=0):
    """A job that sleeps, records its environment and ends with exit ``code``."""
    out = Path(tmp) / name
    return Job(name=name, cmd=[sys.executable, '-c', DUMMY, str(out), str(seconds), str(code)],
               out=out, log=Path(tmp) / 'logs' / (name + '.log'), total_steps=100000)


def quiet():
    """Printer that swallows the status output."""
    return lambda s: None


class TestRunJobs(unittest.TestCase):
    """Concurrency limit, skipping, failures, GPU assignment, launch.json."""

    def test_parallel_limit_and_gpu_round_robin(self):
        """At most max_parallel jobs overlap; GPUs alternate; one BLAS thread per child."""
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [dummy_job(tmp, 'j%d' % i, 0.6) for i in range(4)]
            t0 = time.time()
            code = run_jobs(jobs, max_parallel=2, gpus=['0', '1'], poll=0.2,
                            launch_file=Path(tmp) / 'launch.json', printer=quiet())
            self.assertEqual(code, 0)
            self.assertGreaterEqual(time.time() - t0, 1.2)                # two waves of 0.6 s
            spans = [json.loads((j.out / 'times.json').read_text()) for j in jobs]
            for s in spans:                                                # overlap count at each start
                overlap = sum(o['start'] <= s['start'] < o['end'] for o in spans)
                self.assertLessEqual(overlap, 2)
            self.assertEqual([s['gpu'] for s in spans], ['0', '1', '0', '1'])
            self.assertTrue(all(s['omp'] == '1' for s in spans))
            launch = json.loads((Path(tmp) / 'launch.json').read_text())
            self.assertEqual([j['state'] for j in launch['jobs']], ['completed'] * 4)

    def test_all_at_once_by_default(self):
        """Without max_parallel every job starts immediately."""
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [dummy_job(tmp, 'j%d' % i, 0.8) for i in range(3)]
            t0 = time.time()
            self.assertEqual(run_jobs(jobs, poll=0.2, printer=quiet()), 0)
            self.assertLess(time.time() - t0, 2.3)

    def test_completed_jobs_are_skipped(self):
        """A job whose output holds completed.json is not started again."""
        with tempfile.TemporaryDirectory() as tmp:
            job = dummy_job(tmp, 'done')
            job.out.mkdir()
            (job.out / 'completed.json').write_text('{}')
            self.assertEqual(run_jobs([job], poll=0.2, printer=quiet()), 0)
            self.assertEqual(job.state, 'skipped')
            self.assertFalse((job.out / 'times.json').exists())

    def test_failure_is_reported(self):
        """A failing job makes run_jobs return 1; the others still complete."""
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [dummy_job(tmp, 'ok'), dummy_job(tmp, 'bad', code=3)]
            self.assertEqual(run_jobs(jobs, poll=0.2, printer=quiet()), 1)
            self.assertEqual([j.state for j in jobs], ['completed', 'failed'])
            self.assertEqual(jobs[1].exit_code, 3)

    def test_incomplete_output_refused(self):
        """An existing output without completed.json is refused before anything starts."""
        with tempfile.TemporaryDirectory() as tmp:
            job = dummy_job(tmp, 'half')
            job.out.mkdir()
            with self.assertRaises(RuntimeError):
                run_jobs([job, dummy_job(tmp, 'other')], poll=0.2, printer=quiet())
            self.assertFalse((Path(tmp) / 'other').exists())

    def test_progress_parsing_and_eta(self):
        """Training log lines are parsed; the ETA follows the average step rate."""
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'run.log'
            log.write_text('noise\nit     10  step     12760  eps 0.172  reward(100)   -6.159  22s\n'
                           '[checkpoint] step 19720  Val M1 -8.275  best -8.000 @ 9000\n')
            p = parse_progress(log)
            self.assertEqual((p['step'], p['reward'], p['elapsed'], p['val'], p['best']),
                             (12760, -6.159, 22.0, -8.275, -8.0))
            self.assertAlmostEqual(eta_seconds(p, 25520), 22.0)


class TestMPS(unittest.TestCase):
    """NVIDIA MPS daemon lifecycle (skipped where the control binary is missing or no GPU is visible)."""

    @unittest.skipUnless(__import__('shutil').which('nvidia-cuda-mps-control'), 'MPS not available')
    @unittest.skipIf(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'no GPU visible (CPU-only test run)')
    def test_start_reuse_stop(self):
        """A stale control socket is not mistaken for a daemon; reuse never stops a foreign daemon."""
        from dycon.jobs import MPS
        with tempfile.TemporaryDirectory() as tmp:
            first = MPS(Path(tmp) / 'pipe', Path(tmp) / 'log')
            (Path(tmp) / 'pipe').mkdir()
            (Path(tmp) / 'pipe' / 'control').write_text('')          # leftover of a dead daemon
            self.assertFalse(first.running())
            self.assertIn('started', first.start())
            try:
                self.assertTrue(first.running())
                second = MPS(Path(tmp) / 'pipe', Path(tmp) / 'log')
                self.assertIn('reused', second.start())
                second.stop()                                           # did not start it: no-op
                self.assertTrue(first.running())
            finally:
                first.stop()
            self.assertFalse(first.running())


class TestProgress(unittest.TestCase):
    """progress.json and the loading bars."""

    def test_bar_format(self):
        """Steps done over total steps, with a percentage."""
        from dycon.progress import BAR_EMPTY, BAR_FULL, bar
        text = bar(1234560, 5000000, width=20)
        self.assertIn('1,234,560 / 5,000,000', text)
        self.assertIn('24.7%', text)
        self.assertEqual(text.count(BAR_FULL), 5)
        self.assertEqual(text.count(BAR_EMPTY), 15)
        self.assertIn('100.0%', bar(10, 10))
        self.assertIn('0 / 1', bar(0, 0))                                 # no division by zero

    def test_progress_writer_and_status_block(self):
        """The writer produces progress.json; the launcher block shows one bar per job plus TOTAL."""
        from dycon.jobs import status_lines
        from dycon.progress import ProgressWriter, read_progress
        with tempfile.TemporaryDirectory() as tmp:
            job = dummy_job(tmp, 'run')
            job.out.mkdir()
            w = ProgressWriter(job.out, 40000, tty=False)
            w.update(step=10000, reward=-3.5, epsilon=0.5, T_r=0.8, updates=12)
            p = read_progress(job.out)
            self.assertEqual((p['step'], p['total_steps'], p['phase'], p['updates']), (10000, 40000, 'training', 12))
            w.update(phase='validating')
            self.assertEqual(read_progress(job.out)['phase'], 'validating')
            job.state = 'running'
            lines = status_lines([job])
            self.assertEqual(len(lines), 2)
            self.assertIn('10,000 / 40,000', lines[0])
            self.assertIn('validating', lines[0])
            self.assertTrue(lines[1].startswith('TOTAL'))


class TestRunSeedsCli(unittest.TestCase):
    """dycon.run_seeds: tag required, <results root>/<TAG>/ layout, validated commands."""

    @unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
    def test_dry_run_commands(self):
        """Default seeds come from the config; flags are forwarded; outputs go to $DYCON_RESULTS_ROOT/<TAG>/ (nested)."""
        from dycon.paths import RESULTS_ENV
        from dycon.run_seeds import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), mock.patch.dict(os.environ, {RESULTS_ENV: 'ablations/v4.2/noGRU/data'}):
            self.assertEqual(main(['--tag', 'unit_dry', '--dry_run', '--methods', 'dycon', 'aqmix', '--K', '2']), 0)
        cmds = [l for l in buf.getvalue().splitlines() if '-m dycon.train' in l]
        self.assertEqual(len(cmds), 10)                                   # 5 default seeds x 2 methods (2026-11-25)
        self.assertIn('at most 5 at a time', buf.getvalue())           # assumptions.max_parallel_runs
        for seed in (1001, 1003, 1005, 1007, 1009):
            self.assertTrue(any('--seed %d' % seed in c and '--method dycon' in c for c in cmds))
        self.assertTrue(all('--K 2' in c and '--tag unit_dry' in c and '--output' in c for c in cmds))
        self.assertTrue(any(c.endswith('ablations/v4.2/noGRU/data/unit_dry/aqmix/seed1005') for c in cmds))
        self.assertTrue(any(c.endswith('ablations/v4.2/noGRU/data/unit_dry/dycon/seed1001') for c in cmds))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(['--tag', 'unit_dry', '--dry_run', '--seeds', '1001', '1003', '--max_parallel', '1'])
        self.assertIn('seeds 1001 1003, at most 1 at a time', buf.getvalue())

    @unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
    def test_tag_required_and_existing_tag_refused(self):
        """No --tag -> usage error; an existing <results root>/<TAG> -> refused before anything starts."""
        from dycon.config import results_dir
        from dycon.paths import RESULTS_ENV
        from dycon.run_seeds import main
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(['--dry_run'])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {RESULTS_ENV: tmp}):
            root = results_dir('unit_existing_tag')
            self.assertEqual(root, Path(tmp) / 'unit_existing_tag')            # an absolute root is used as is
            root.mkdir()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--tag', 'unit_existing_tag', '--total_steps', '1160']), 2)
            self.assertEqual(list(root.iterdir()), [])                     # nothing was started
        with self.assertRaises(ValueError):
            results_dir('../escape')

    @unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
    def test_train_requires_tag(self):
        """dycon.train refuses to run without --tag."""
        from dycon.train import main
        with self.assertRaises(SystemExit):
            main(['--total_steps', '1160'])

    @unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
    def test_invalid_forwarded_flag_fails_early(self):
        """Mode B with A-QMIX-full is rejected before any job starts."""
        from dycon.run_seeds import main
        with self.assertRaises(ValueError):
            main(['--tag', 'unit_dry', '--dry_run', '--methods', 'aqmix_full', '--obs_mode', 'B'])


if __name__ == '__main__':
    unittest.main()
