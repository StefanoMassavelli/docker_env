"""Tests of run start / end metadata (task 6, dycon/runmeta.py + train.main + dashboard).

* start record: ISO 8601 with seconds and offset in the display zone (Asia/Tokyo by default), UTC, pid;
* end record: finished / stopped (Ctrl+C, SIGTERM) / crashed (exception), elapsed fixed afterwards;
* a run killed without writing (dead pid, old heartbeat) shows "crashed (no heartbeat)";
* train.main writes the right final status;
* the dashboard row carries start, end, elapsed and the status.
"""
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

from dycon import runmeta   # noqa: E402


class TestRunMeta(unittest.TestCase):
    """runmeta.py on its own."""

    def test_start_and_end(self):
        """Tokyo time with seconds and +09:00, UTC with Z; elapsed fixed once ended."""
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'TZ': ''}):
            start = 1794000000.0
            m = runmeta.write_start(tmp, None, now=start)
            self.assertEqual(m['timezone'], 'Asia/Tokyo')
            self.assertRegex(m['start_local'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+09:00$')
            self.assertTrue(m['start_utc'].endswith('Z'))
            self.assertEqual(runmeta.effective_status(runmeta.read(tmp), start + 30, now=start + 60), ('running', 60))
            runmeta.write_end(tmp, 'stopped', now=start + 125)
            for later in (start + 200, start + 99999):
                self.assertEqual(runmeta.effective_status(runmeta.read(tmp), None, now=later), ('stopped', 125))
            self.assertRegex(runmeta.read(tmp)['end_local'], r'\+09:00$')

    def test_tz_override(self):
        """$TZ wins over the configured zone."""
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'TZ': 'UTC'}):
            self.assertRegex(runmeta.write_start(tmp)['start_local'], r'\+00:00$')

    def test_no_heartbeat(self):
        """Still 'running' on disk, process gone, heartbeat old -> crashed (no heartbeat), elapsed frozen."""
        start = time.time() - 1000
        meta = dict(status='running', start_epoch=start, pid=2 ** 22 + 12345)
        status, elapsed = runmeta.effective_status(meta, heartbeat=start + 100)
        self.assertEqual(status, 'crashed (no heartbeat)')
        self.assertAlmostEqual(elapsed, 100)
        meta['pid'] = os.getpid()                                   # process alive: still running
        self.assertEqual(runmeta.effective_status(meta, heartbeat=start + 100)[0], 'running')


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestTrainStatus(unittest.TestCase):
    """train.main records the final status."""

    def run_main(self, side_effect):
        """train.main with the training body replaced by ``side_effect``; returns run_meta.json."""
        from dycon import train
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            with mock.patch.object(train, '_train', side_effect=side_effect):
                try:
                    train.main(['--tag', 'unit', '--output', str(out)])
                except (KeyboardInterrupt, RuntimeError):
                    pass
            return json.loads((out / 'run_meta.json').read_text())

    def test_statuses(self):
        """finished / stopped / crashed with end times."""
        self.assertEqual(self.run_main(lambda cfg, out: 0)['status'], 'finished')
        self.assertEqual(self.run_main(KeyboardInterrupt())['status'], 'stopped')
        meta = self.run_main(RuntimeError('boom'))
        self.assertEqual(meta['status'], 'crashed')
        self.assertIn('boom', meta['error'])
        self.assertIsNotNone(meta['end_local'])
        self.assertGreaterEqual(meta['elapsed_s'], 0)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestDashboardRow(unittest.TestCase):
    """The table row shows the metadata."""

    def test_row(self):
        """Ended run: status from run_meta, fixed elapsed; dead running run: crashed (no heartbeat)."""
        from dycon.config import dump
        from dycon.dashboard import run_status
        from dycon_test_utils import cpu_config
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'dycon' / 'seed1001'
            dump(cpu_config(), run)
            now = time.time()
            runmeta.write_start(run, now=now - 500)
            runmeta.write_end(run, 'finished', now=now - 100)
            row = run_status('dycon/seed1001', run, {}, {}, now)
            self.assertEqual((row['state'], round(row['elapsed_s'])), ('finished', 400))
            self.assertTrue(row['start_local'] and row['end_local'])
            data = runmeta.read(run)
            data.update(status='running', pid=2 ** 22 + 12345)
            for k in ('end_local', 'end_utc', 'end_epoch', 'elapsed_s'):
                data.pop(k)
            (run / 'run_meta.json').write_text(json.dumps(data))
            (run / 'progress.json').write_text(json.dumps(dict(step=10, updated_at=now - 400)))
            self.assertEqual(run_status('dycon/seed1001', run, {}, {}, now)['state'], 'crashed (no heartbeat)')


if __name__ == '__main__':
    unittest.main()
