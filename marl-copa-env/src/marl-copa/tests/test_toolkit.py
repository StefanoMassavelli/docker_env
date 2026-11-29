"""Boundary-based checks for configuration, logging, queues, aggregation and provenance."""
import copy
import csv
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest.mock import Mock, patch
import numpy as np
import torch
import yaml
from support.common import METHODS, atomic_json, digest, read_experiment, select_jobs, verify_files
from support.config import DEFAULTS, effective_batch, load_config, merge, validate
from support.logging import ExperimentLogger
from support.plotting import aligned, smooth, plot_evaluation
from support.training import run_queue
from support.evaluation import summarize_tasks
from support.event_metrics import EventMetrics, NativeGif
from support.progress import ProgressDisplay, ProgressTracker, duration, queue_eta
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor


class ConfigurationTests(unittest.TestCase):
    """User configuration loading, overrides and validation (support/config.py)."""
    def test_public_defaults_and_method_specific_batch(self):
        """Defaults are valid and coach methods get the enlarged effective batch."""
        config = validate(copy.deepcopy(DEFAULTS))
        self.assertEqual([effective_batch(config, m) for m in METHODS], [512, 512, 256, 256, 256])
        config['training']['centralized_every'] = 8
        self.assertEqual(effective_batch(config, 'copa'), 256)

    def test_yaml_then_cli_precedence_and_seed_zero(self):
        """Command-line overrides win over the YAML file, and seed 0 is accepted."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'experiment.yaml'
            path.write_text('experiment:\n  seeds: [0]\nlogging:\n  backend: wandb\n')
            c = load_config(path, {'logging': {'backend': 'both', 'wandb': {'mode': 'offline'}}})
            self.assertEqual(c['logging']['backend'], 'both')
            self.assertEqual(c['logging']['wandb']['mode'], 'offline')
            self.assertEqual(c['experiment']['seeds'], [0])
            self.assertEqual(DEFAULTS['logging']['backend'], 'tensorboard')

    def test_unknown_keys_are_rejected_at_every_level(self):
        """Unknown keys are rejected at every nesting level."""
        for value in [{'unknown': 1}, {'training': {'rollouts': 8}},
                      {'logging': {'wandb': {'api_key': 'never-store'}}},
                      {'training': {'parameters': {'has_coach': True}}}]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                merge(DEFAULTS, value)

    def test_invalid_types_ranges_duplicates_and_cross_field_values(self):
        """Wrong types, out-of-range values, duplicates and inconsistent combinations are rejected."""
        cases = [('experiment', 'methods', ['unknown']), ('experiment', 'seeds', [1, 1]),
            ('experiment', 'seeds', [True]), ('experiment', 'name', '../escape'),
            ('training', 'total_steps', 1), ('training', 'max_parallel', 0),
            ('training', 'centralized_every', 145), ('training', 'device', 'cuda:0'),
            ('logging', 'backend', 'typo'), ('logging', 'flush_secs', float('nan')),
            ('evaluation', 'episodes', 0), ('evaluation', 'seed', 2**32),
            ('evaluation', 'environments', ['five_agents', 'five_agents'])]
        for section, key, value in cases:
            c = copy.deepcopy(DEFAULTS)
            c[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                validate(c)
        for params in [{'n_heads': 3}, {'gamma': 2}, {'buffer_size': 100}]:
            c = copy.deepcopy(DEFAULTS)
            c['training']['parameters'] = params
            with self.subTest(params=params), self.assertRaises(ValueError):
                validate(c)
        c = copy.deepcopy(DEFAULTS)
        c['evaluation']['gif']['episodes_per_run'] = c['evaluation']['episodes'] + 1
        with self.assertRaises(ValueError):
            validate(c)


class LoggerTests(unittest.TestCase):
    """ExperimentLogger behaviour with mocked TensorBoard and W&B modules."""
    def setUp(self):
        """Temporary run directory plus mock SummaryWriter / wandb modules."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.tb, self.wb = Mock(), Mock()
        self.tbmodule = Mock(SummaryWriter=Mock(return_value=self.tb))
        self.wbmodule = Mock(init=Mock(return_value=self.wb))

    def logger(self, backend):
        """Create a logger for ``backend`` writing into the temporary directory."""
        settings = copy.deepcopy(DEFAULTS['logging'])
        settings['backend'] = backend
        return ExperimentLogger(settings, self.path, {'condition': 'copa', 'seed': 0}, 'group', 'copa-seed0')

    def rows(self):
        """Return the rows written to metrics.csv."""
        with (self.path / 'metrics.csv').open() as stream:
            return list(csv.DictReader(stream))

    def test_each_backend_local_values_and_shared_step_final_flush(self):
        """Every backend gets the same values as metrics.csv; W&B gets one row per step, flushed at close."""
        for backend in ('tensorboard', 'wandb', 'both'):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temp:
                self.path = Path(temp)
                self.tb.reset_mock(); self.wb.reset_mock()
                with patch.dict(sys.modules, {'tensorboardX': self.tbmodule if backend != 'wandb' else None,
                                              'wandb': self.wbmodule if backend != 'tensorboard' else None}):
                    logger = self.logger(backend)
                    logger.add_scalar('vi', 1.25, 104)
                    logger.add_scalar('q_loss', .5, 104)
                    logger.flush()
                    logger.add_scalar('grad_norm', 2, 104)
                    logger.add_scalar('reward', 7, 1160)
                    logger.add_scalar('q_loss', .2, 1248)
                    logger.close(); logger.close()
                rows = self.rows()
                self.assertEqual(len(rows), 5)
                local = {(r['tag'], int(r['env_steps'])): float(r['value']) for r in rows}
                if backend != 'wandb':
                    tb = {(c.args[0], c.args[2]): c.args[1] for c in self.tb.add_scalar.call_args_list}
                    self.assertEqual(local, tb)
                    self.tb.close.assert_called_once()
                else:
                    self.assertFalse((self.path / 'tensorboard').exists())
                if backend != 'tensorboard':
                    wb = {}
                    for call in self.wb.log.call_args_list:
                        payload = call.args[0]
                        wb.update({(k, payload['env_steps']): v for k, v in payload.items() if k != 'env_steps'})
                    self.assertEqual(local, wb)
                    self.wb.finish.assert_called_once_with(exit_code=0)
                    self.wb.define_metric.assert_any_call('*', step_metric='env_steps')

    def test_sdk_initialization_preserves_parent_rng(self):
        """SDK start-up that draws random numbers leaves Python, numpy and torch RNG states unchanged."""
        random.seed(123); np.random.seed(123); torch.manual_seed(123)
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        def consume(**kwargs):
            """Fake wandb.init that consumes random numbers from every generator."""
            random.random(); np.random.random(8); torch.rand(8)
            return self.wb
        self.wbmodule.init.side_effect = consume
        with patch.dict(sys.modules, {'wandb': self.wbmodule}):
            logger = self.logger('wandb')
            logger.close()
        self.assertEqual(before[0], random.getstate())
        self.assertEqual(before[1][0], np.random.get_state()[0])
        np.testing.assert_array_equal(before[1][1], np.random.get_state()[1])
        self.assertEqual(before[1][2:], np.random.get_state()[2:])
        self.assertTrue(torch.equal(before[2], torch.get_rng_state()))

    def test_sdk_initialization_preserves_initialized_cuda_rng(self):
        """Same as above for the CUDA generators (skipped without CUDA)."""
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        torch.cuda.init()
        before = torch.cuda.get_rng_state_all()
        def consume(**kwargs):
            """Fake wandb.init that consumes CUDA random numbers."""
            torch.rand(8, device='cuda')
            return self.wb
        self.wbmodule.init.side_effect = consume
        with patch.dict(sys.modules, {'wandb': self.wbmodule}):
            logger = self.logger('wandb')
            logger.close()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, torch.cuda.get_rng_state_all())))

    def test_invalid_numbers_steps_and_closed_writer_fail_explicitly(self):
        """Non-finite values, bad steps and logging after close raise errors."""
        with patch.dict(sys.modules, {'tensorboardX': self.tbmodule}):
            logger = self.logger('tensorboard')
            for value, step in [(float('nan'), 1), (float('inf'), 1), (2, -1), (2, 1.2)]:
                with self.assertRaises(ValueError):
                    logger.add_scalar('q_loss', value, step)
            logger.add_scalar('q_loss', .5, 104)
            for tag, step in [('q_loss', 104), ('reward', 103)]:
                with self.assertRaises(ValueError):
                    logger.add_scalar(tag, 2, step)
            logger.close()
            with self.assertRaises(RuntimeError):
                logger.add_scalar('q_loss', 1, 208)

    def test_partial_initialization_closes_existing_sink(self):
        """If the second sink fails to start, the already opened one is closed."""
        with patch.dict(sys.modules, {'tensorboardX': self.tbmodule, 'wandb': None}):
            with self.assertRaises(ImportError):
                self.logger('both')
        self.tb.close.assert_called_once()

    def test_flush_failure_closes_all_resources_and_marks_wandb_failed(self):
        """A failing flush still closes every sink and finishes W&B with exit code 1."""
        with patch.dict(sys.modules, {'wandb': self.wbmodule, 'tensorboardX': self.tbmodule}):
            logger = self.logger('both')
            logger.add_scalar('q_loss', .5, 104)
            self.wb.log.side_effect = RuntimeError('write failed')
            with self.assertRaisesRegex(RuntimeError, 'write failed'):
                logger.close()
            self.assertTrue(logger.stream.closed)
            self.tb.close.assert_called_once()
            self.wb.finish.assert_called_once_with(exit_code=1)
            logger.close()

    def test_failed_training_flushes_pending_values_and_marks_wandb_failed(self):
        """Closing after a failed run flushes pending values and marks the W&B run failed."""
        with patch.dict(sys.modules, {'wandb': self.wbmodule}):
            logger = self.logger('wandb')
            logger.add_scalar('q_loss', .5, 104)
            logger.close(exit_code=1)
        self.wb.finish.assert_called_once_with(exit_code=1)
        self.assertEqual(len(self.rows()), 1)


class ProvenanceAndSelectionTests(unittest.TestCase):
    """Source hash verification and experiment/job selection (support/common.py)."""
    def test_corruption_and_path_escape_fail(self):
        """Modified files and paths escaping the directory fail verification."""
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); (p / 'a.py').write_text('original')
            hashes = {'a.py': digest(p / 'a.py')}
            verify_files(p, hashes)
            (p / 'a.py').write_text('modified')
            with self.assertRaises(RuntimeError):
                verify_files(p, hashes)
            with self.assertRaises(RuntimeError):
                verify_files(p, {'../escape': '0'})

    def test_legacy_normalization_and_arbitrary_selection(self):
        """Legacy manifests are normalised and any method/seed subset can be selected."""
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            jobs = [dict(condition='without_vi', method='aqmix+coach', seed=1000, status='completed', directory=str(p / 'run'))]
            atomic_json(p / 'manifest.json', {'reference_runs': jobs, 'jobs': []})
            _, read = read_experiment(p)
            self.assertEqual(read[0]['condition'], 'copa_without_vi')
            self.assertEqual(len(select_jobs(read)), 1)
            for kwargs in [{'seeds': [1]}, {'methods': ['aqmix']}, {'seeds': [1000, 1001]}]:
                with self.assertRaises(ValueError):
                    select_jobs(read, **kwargs)
            read[0]['status'] = 'running'
            with self.assertRaises(ValueError):
                select_jobs(read, seeds=[1000])


class EventObserverTests(unittest.TestCase):
    """EventMetrics classification of reward callbacks."""
    def test_pickup_delivery_capture_breach_inactive_and_callback_count(self):
        """Each event type is recognised, and the original callback runs exactly once per agent."""
        cases = [('pickup', 0, 1, 1, 6.0), ('delivery', 1, 0, 0, 1.0),
                 ('defense_success', 0, 0, 4, 4.0), ('defense_failure', 0, 0, -1, -4.0),
                 ('inactive', 0, 0, -1, 0.0)]
        for event, before, after, at, reward in cases:
            with self.subTest(event=event):
                agent = SimpleNamespace(i=0, alive=event != 'inactive', hold=before, at=at,
                                        attribute=[.6, .7, .8, .5])
                invader = SimpleNamespace(alive=True)
                world = SimpleNamespace(agents=[agent], landmarks=[None] * 7 + [invader])
                calls = []
                def callback(a, w):
                    """Fake reward callback that applies the event's state change and returns its reward."""
                    calls.append(a)
                    a.hold = after
                    if event.startswith('defense'):
                        invader.alive = False
                    return reward
                env = SimpleNamespace(world=world, reward_callback=callback)
                tracker = EventMetrics(env)
                self.assertEqual(env.reward_callback(agent, world), reward)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(tracker.events), 0 if event == 'inactive' else 1)
                if tracker.events:
                    self.assertEqual(tracker.events[0]['event'], event)
                if event == 'defense_failure':
                    self.assertIsNone(tracker.events[0]['agent_id'])
                if event not in ('delivery',):
                    self.assertTrue(tracker.finish(reward)['reward_reconstruction_verified'])
        for fps in (0, 101, -1):
            with self.assertRaises(ValueError):
                NativeGif('unused.gif', fps)

    def test_unrecognized_reward_is_an_error(self):
        """A reward not explained by any observed event raises an error."""
        agent = SimpleNamespace(i=0, alive=True, hold=0, at=-1, attribute=[.5] * 4)
        world = SimpleNamespace(agents=[agent], landmarks=[None] * 7 + [SimpleNamespace(alive=True)])
        env = SimpleNamespace(world=world, reward_callback=lambda a, w: 9)
        tracker = EventMetrics(env)
        with self.assertRaises(AssertionError):
            env.reward_callback(agent, world)


class LiveRenderTests(unittest.TestCase):
    """Live dashboard renderer helpers (support/live_render.py, support/dashboard.py)."""
    def test_archive_buckets_keep_one_render_per_interval(self):
        """The first render of each archive interval is kept; archive_every = 0 disables archiving."""
        from support.live_render import archive_bucket
        kept, last = [], None
        for step in (50000, 120000, 130000, 250000):
            bucket = archive_bucket(step, 100000)
            if last is None or bucket > last:
                kept.append(step)
                last = bucket
        self.assertEqual(kept, [50000, 120000, 250000])
        self.assertIsNone(archive_bucket(123, 0))

    def test_live_gif_plays_once_and_archive_loops(self):
        """The live GIF has no loop flag, the archived copy loops, and the duration is reported."""
        from PIL import Image
        from support.dashboard import _save_gif
        frames = [Image.new('RGB', (8, 8), (i * 40, 0, 0)) for i in range(5)]
        with tempfile.TemporaryDirectory() as temp:
            live, copy = Path(temp) / 'live.gif', Path(temp) / 'history' / 'copy.gif'
            duration = _save_gif(frames, live, 12, loop=False, archive=copy)
            self.assertEqual(duration, sum(round((i + 1) * 100 / 12) * 10 - round(i * 100 / 12) * 10
                                           for i in range(5)))
            with Image.open(live) as image:
                self.assertNotIn('loop', image.info)
                self.assertEqual(image.n_frames, 5)
            with Image.open(copy) as image:
                self.assertEqual(image.info.get('loop'), 0)
            self.assertFalse(list(Path(temp).rglob('*.tmp')))


class NativeGifTests(unittest.TestCase):
    """GIF recording of the author's native renderer (support/event_metrics.NativeGif)."""
    def test_environment_only_pixels_and_duration_with_identical_frames(self):
        """Identical frames may be merged by Pillow, but pixels and total duration are preserved."""
        from PIL import Image
        frame = np.zeros((12, 24, 3), dtype=np.uint8)
        frame[:, :12] = [255, 0, 0]
        frame[:, 12:] = [0, 0, 255]
        # A renderer alone is sufficient: writing a GIF must not inspect metrics
        # or agent state, or add a panel, title, counter, or padding.
        environment = SimpleNamespace(render=Mock(return_value=[frame]))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'stationary.gif'
            video = NativeGif(path, 12)
            for _ in range(146):
                video.write(environment)
            metadata = video.close()
            with Image.open(path) as animation:
                self.assertEqual(animation.size, (24, 12))
                self.assertEqual(animation.n_frames, 1)
                self.assertEqual(animation.info['duration'], 12170)
                self.assertEqual(animation.info['loop'], 0)
                np.testing.assert_array_equal(np.asarray(animation.convert('RGB')), frame)
        self.assertEqual(metadata['rendered_frames'], 146)
        self.assertEqual(metadata['frames'], 1)
        self.assertEqual(metadata['duration_seconds'], 12.17)
        self.assertEqual(environment.render.call_count, 146)
        environment.render.assert_called_with(mode='rgb_array')
        self.assertEqual(video.images, [])

    def test_moving_frames_keep_native_pixels_order_and_playback_time(self):
        """Changing frames keep their pixels, their order and the requested playback time."""
        from PIL import Image
        frames = []
        for step in range(146):
            frame = np.zeros((12, 24, 3), dtype=np.uint8)
            frame[step % 12, (step // 12) % 24] = [0, 255, 0]
            frames.append(frame)
        environment = SimpleNamespace(render=Mock(side_effect=[[frame] for frame in frames]))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'moving.gif'
            video = NativeGif(path, 12)
            for _ in frames:
                video.write(environment)
            metadata = video.close()
            with Image.open(path) as animation:
                self.assertEqual(animation.n_frames, 146)
                elapsed = 0
                for index, expected in enumerate(frames):
                    animation.seek(index)
                    np.testing.assert_array_equal(np.asarray(animation.convert('RGB')), expected)
                    elapsed += animation.info['duration']
                self.assertEqual(elapsed, 12170)
            self.assertEqual(metadata['frames'], 146)
            self.assertEqual(metadata['rendered_frames'], 146)


class AtomicOutputTests(unittest.TestCase):
    """atomic_json under nested paths and concurrent writers."""
    def test_external_nested_output_and_concurrent_pointer_updates(self):
        """Nested output directories are created and concurrent updates never leave a corrupt file."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'not-created' / 'latest.json'
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda n: atomic_json(path, {'value': n}), range(20)))
            self.assertIn(json.loads(path.read_text())['value'], range(20))
            self.assertFalse(list(path.parent.glob('*.tmp')))


class QueueTests(unittest.TestCase):
    """The training job scheduler (support/training.run_queue) with tiny fake jobs."""
    def fixture(self, p, fail=False):
        """Create a fake experiment with three short jobs (the first one fails if ``fail``)."""
        (p / 'source').mkdir(); (p / 'support').mkdir(); (p / 'console').mkdir()
        jobs = []
        for seed in range(3):
            run = p / ('run' + str(seed))
            code = "import pathlib,time; p=pathlib.Path({!r}); p.mkdir(); time.sleep(.1); ".format(str(run))
            code += 'raise SystemExit(7)' if fail and seed == 0 else "(p/'completed.json').write_text('{}')"
            jobs.append(dict(condition='aqmix', method='aqmix', seed=seed, status='queued', run_dir=str(run),
                directory=str(run / 'checkpoints'), log=str(p / 'console' / str(seed)),
                command=[sys.executable, '-c', code]))
        manifest = dict(schema_version=1, source_sha256={}, support_sha256={}, jobs=jobs,
                        config=copy.deepcopy(DEFAULTS))
        atomic_json(p / 'manifest.json', manifest)

    def test_parallel_limit_completed_skip_and_failure_preservation(self):
        """At most max_parallel jobs run at once; a failure stops new launches and is preserved."""
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as temp:
                p = Path(temp); self.fixture(p, fail)
                real_popen = subprocess.Popen
                children, counts = [], []
                def launch(*args, **kwargs):
                    """Popen wrapper that records how many children run at each launch."""
                    counts.append(1 + sum(c.poll() is None for c in children))
                    process = real_popen(*args, **kwargs); children.append(process)
                    return process
                with patch('support.training.subprocess.Popen', side_effect=launch):
                    self.assertEqual(run_queue(p, 2), 1 if fail else 0)
                self.assertLessEqual(max(counts), 2)
                self.assertEqual(max(counts), 2)
                with patch('support.training.subprocess.Popen') as popen:
                    self.assertEqual(run_queue(p, 2), 1 if fail else 0)
                    popen.assert_not_called()
                state = json.loads((p / 'processes.json').read_text())
                self.assertEqual(state['status'], 'failed' if fail else 'completed')
                if fail:
                    self.assertTrue((p / 'run0').exists())
                    self.assertFalse((p / 'run2').exists())

    def test_failed_process_launch_is_recorded_and_stops_queue(self):
        """A job that cannot be started is marked failed and stops the queue."""
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); self.fixture(p)
            with patch('support.training.subprocess.Popen', side_effect=OSError('launch failed')) as popen:
                self.assertEqual(run_queue(p, 2), 1)
                self.assertEqual(popen.call_count, 1)
            state = json.loads((p / 'processes.json').read_text())
            self.assertEqual(state['jobs'][0]['status'], 'failed')
            self.assertEqual(state['jobs'][1]['status'], 'queued')

    def test_adopted_process_counts_toward_limit_and_is_not_restarted(self):
        """A still-running job from an earlier scheduler counts toward the limit and is not restarted."""
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); self.fixture(p)
            manifest = json.loads((p / 'manifest.json').read_text())
            job = manifest['jobs'][0]
            process = subprocess.Popen(job['command'], start_new_session=True)
            job.update(status='running', pid=process.pid)
            atomic_json(p / 'processes.json', dict(status='running', jobs=manifest['jobs']))
            try:
                with patch('support.training.subprocess.Popen', wraps=subprocess.Popen) as popen:
                    self.assertEqual(run_queue(p, 1), 0)
                    self.assertEqual(popen.call_count, 2)
                self.assertEqual(process.wait(), 0)
            finally:
                if process.poll() is None:
                    process.terminate(); process.wait()

    def test_foreign_pid_and_missing_completed_marker_are_rejected(self):
        """A reused PID or a completed job without completed.json is rejected."""
        for status in ('running', 'completed'):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                p = Path(temp); self.fixture(p)
                manifest = json.loads((p / 'manifest.json').read_text())
                manifest['jobs'][0].update(status=status, pid=os.getpid())
                atomic_json(p / 'processes.json', {'jobs': manifest['jobs']})
                with self.assertRaises(RuntimeError):
                    run_queue(p, 1)


class ProgressTests(unittest.TestCase):
    """Progress tracking, queue ETA and terminal display (support/progress.py)."""
    def row(self, method='copa', status='running', steps=50, rate=10, total=100):
        """Build one job row for queue_eta."""
        return dict(condition=method, status=status, steps=steps, total_steps=total, steps_per_second=rate)

    def test_fifo_queue_eta_includes_waiting_jobs_and_method_specific_rates(self):
        """The ETA includes queued jobs and uses each method's measured speed."""
        rows = [self.row(steps=50, rate=10), self.row('aqmix', steps=20, rate=20),
                self.row(status='queued', steps=0, rate=None),
                self.row('aqmix', status='queued', steps=0, rate=None)]
        # Running lanes finish in 5/4 s. FIFO admits COPA at 4 s (finishes
        # at 14), then AQMIX at 5 s (finishes at 10). Summing durations is wrong.
        eta, provisional = queue_eta(rows, 2)
        self.assertEqual(eta, 14)
        self.assertFalse(provisional)
        self.assertEqual(queue_eta([rows[0], rows[2]], 1)[0], 15)

    def test_unknown_method_is_provisional_and_missing_measurements_stay_unknown(self):
        """A method without measurements makes the ETA provisional; no measurements means no ETA."""
        rows = [self.row(), self.row('aqmix', status='queued', steps=0, rate=None)]
        self.assertEqual(queue_eta(rows, 1), (15, True))
        self.assertEqual(queue_eta([self.row(rate=None)], 1), (None, False))
        self.assertEqual(queue_eta([self.row(status='completed', steps=100)], 1), (0, False))

    def test_lowering_parallel_limit_waits_for_existing_jobs_to_finish(self):
        """With a lower limit, queued jobs wait until enough running jobs finish."""
        rows = [self.row(steps=90), self.row(steps=50),
                self.row(status='queued', steps=0, rate=None)]
        self.assertEqual(queue_eta(rows, 1)[0], 15)

    def test_failed_or_interrupted_queue_has_no_finish_estimate(self):
        """A failed or interrupted queue reports no ETA."""
        for status in ('failed', 'interrupted'):
            self.assertEqual(queue_eta([self.row(), self.row(status=status)], 2), (None, False))

    def tracker_fixture(self, root):
        """Create a tracker for the default run length and one running job in ``root``."""
        config = copy.deepcopy(DEFAULTS)
        config['training'].update(total_steps=5000000, rollout_envs=8)
        tracker = ProgressTracker(config)
        job = dict(condition='copa', seed=0, status='running', run_dir=str(root),
                   started_at='2026-11-03T09:00:00+09:00')
        return tracker, job

    def test_true_rollout_total_and_observed_rate_are_independent_of_polling(self):
        """Total steps follow complete rollouts and the speed does not depend on how often it is polled."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); tracker, job = self.tracker_fixture(root)
            self.assertEqual(tracker.total, 4999600)
            state = dict(environment_steps=1160, elapsed_seconds=10, started_at=job['started_at'])
            atomic_json(root / 'runtime.json', state)
            one = tracker.snapshot([job], 1, 'running', now=1793664010)
            self.assertEqual(one['jobs'][0]['steps_per_second'], 116)
            self.assertEqual(tracker.snapshot([job], 1, 'running')['jobs'][0]['steps_per_second'], 116)
            state.update(environment_steps=2320, elapsed_seconds=30)
            atomic_json(root / 'runtime.json', state)
            two = tracker.snapshot([job], 1, 'running')
            self.assertAlmostEqual(two['jobs'][0]['steps_per_second'], 2320 / 30)
            self.assertAlmostEqual(two['eta_seconds'], (4999600 - 2320) / (2320 / 30))
            self.assertTrue(two['estimated_finish_at'].endswith('+09:00'))

    def test_rates_adapt_to_recent_rollouts(self):
        """The measured speed follows recent samples (sliding window)."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); tracker, job = self.tracker_fixture(root)
            for sample in range(1, 26):
                # Initial fast replay fill must age out of the rate window.
                atomic_json(root / 'runtime.json', dict(environment_steps=1160 * sample,
                    elapsed_seconds=1 if sample == 1 else 1 + (sample - 1) * 10))
                result = tracker.snapshot([job], 1, 'running')
            self.assertEqual(result['jobs'][0]['steps_per_second'], 116)

    def test_replay_warmup_is_not_extrapolated_as_learning_speed(self):
        """The fast warm-up before the first update is not used as training speed."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); tracker, job = self.tracker_fixture(root)
            atomic_json(root / 'runtime.json', dict(environment_steps=1160, elapsed_seconds=1, learner_updates=0))
            warmup = tracker.snapshot([job], 1, 'running')
            self.assertEqual(warmup['jobs'][0]['phase'], 'warming_up')
            self.assertIsNone(warmup['eta_seconds'])
            atomic_json(root / 'runtime.json', dict(environment_steps=2080, elapsed_seconds=10, learner_updates=1))
            self.assertIsNone(tracker.snapshot([job], 1, 'running')['eta_seconds'])
            atomic_json(root / 'runtime.json', dict(environment_steps=2184, elapsed_seconds=20, learner_updates=2))
            trained = tracker.snapshot([job], 1, 'running')
            self.assertAlmostEqual(trained['jobs'][0]['steps_per_second'], 10.4)
            self.assertAlmostEqual(trained['eta_seconds'], (4999600 - 2184) / 10.4)

    def test_missing_invalid_old_metadata_and_finalizing_are_distinct_from_completed(self):
        """Missing, invalid or old runtime files and the finalising phase are reported distinctly."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); tracker, job = self.tracker_fixture(root)
            for content in (None, '{bad', '[]', '{"environment_steps": "bad"}'):
                if content is not None:
                    (root / 'runtime.json').write_text(content)
                result = tracker.snapshot([job], 1, 'running')
                self.assertIsNone(result['eta_seconds'])
                self.assertEqual(result['jobs'][0]['phase'], 'starting')
            atomic_json(root / 'runtime.json', dict(environment_steps=1160,
                started_at=job['started_at'], updated_at='2026-11-03T09:00:10+09:00'))
            self.assertEqual(tracker.snapshot([job], 1, 'running')['jobs'][0]['steps_per_second'], 116)
            atomic_json(root / 'runtime.json', dict(environment_steps=tracker.total, elapsed_seconds=100))
            finalizing = tracker.snapshot([job], 1, 'running')
            self.assertEqual(finalizing['eta_state'], 'finalizing')
            self.assertEqual(finalizing['counts'], {'running': 1})
            job['status'] = 'completed'
            complete = tracker.snapshot([job], 1, 'completed')
            self.assertEqual(complete['percent'], 100)
            self.assertEqual(complete['eta_state'], 'completed')
            self.assertEqual(complete['eta_seconds'], 0)

    def test_plain_and_off_modes_do_not_emit_terminal_control_sequences(self):
        """Plain and off modes never write ANSI control sequences."""
        with tempfile.TemporaryDirectory() as temp:
            tracker, job = self.tracker_fixture(Path(temp))
            snapshot = tracker.snapshot([job], 1, 'running')
            for mode in ('auto', 'plain', 'off'):
                stream = io.StringIO()
                display = ProgressDisplay(mode, stream)
                display.event('START', 'copa', 0)
                display.render(snapshot, force=True)
                first = stream.getvalue()
                display.render(snapshot)
                self.assertEqual(stream.getvalue(), first)
                display.close()
                self.assertNotIn('\033', first)
                self.assertEqual('ALL [' in first, mode != 'off')

    def test_live_display_clears_before_events_and_fits_small_terminals(self):
        """The live display is cleared before event lines and is cut to small terminal sizes."""
        class Terminal(io.StringIO):
            """StringIO that claims to be a terminal."""
            def isatty(self):
                """Always report a TTY."""
                return True
        with tempfile.TemporaryDirectory() as temp:
            tracker, job = self.tracker_fixture(Path(temp))
            jobs = [dict(job, seed=seed) for seed in range(12)]
            snapshot = tracker.snapshot(jobs, 12, 'running')
            stream = Terminal()
            with patch.dict(os.environ, {'TERM': 'xterm'}), patch('support.progress.shutil.get_terminal_size', return_value=(80, 12)):
                display = ProgressDisplay('auto', stream)
                display.render(snapshot)
                first = stream.getvalue()
                self.assertTrue(all(len(line) < 80 for line in first.splitlines()))
                self.assertLessEqual(len(first.splitlines()), 11)
                self.assertIn('more running jobs', first)
                display.event('COMPLETED', 'copa', 0)
                self.assertIn('\033[', stream.getvalue())
                display.render(snapshot, force=True)
                display.close()
            self.assertEqual(duration(None), '--:--:--')
            self.assertEqual(duration(3600.1), '01:00:01')


class AggregationTests(unittest.TestCase):
    """Curve alignment and evaluation aggregation used by the plots."""
    def test_alignment_uses_shared_observations_without_interpolation(self):
        """Curves are aligned on shared steps only, without interpolation."""
        x, y = aligned([[(1, 3), (2, 4)], [(2, 6), (3, 9)]])
        np.testing.assert_array_equal(x, [2]); np.testing.assert_array_equal(y, [[4], [6]])
        with self.assertRaises(ValueError):
            aligned([[(1, 3)], [(2, 4)]])
        np.testing.assert_array_equal(smooth([1, 2], 101), [1, 2])

    def test_seed_means_are_equal_weight_and_no_resolved_defense_is_null(self):
        """Seed means have equal weight, and a seed without resolved defenses yields no success rate."""
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); rows = []
            for seed, values in [(0, [0, 0, 0]), (1, [10])]:
                for episode, value in enumerate(values):
                    rows.append(dict(episode=episode, condition='copa', environment='five_agents', training_seed=seed,
                        undiscounted_team_return=value, resource_pickups=0, resource_deliveries=0,
                        defense_successes=0, defense_failures=0, defense_success_rate=''))
            with (p / 'task_metrics.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            results = summarize_tasks(p)
            reward = next(r for r in results if r['metric'] == 'undiscounted_team_return')
            rate = next(r for r in results if r['metric'] == 'defense_success_rate')
            self.assertEqual(reward['mean'], 5); self.assertEqual(reward['std_across_seed_means_ddof0'], 5)
            self.assertEqual(rate['n_seeds'], 2); self.assertEqual(rate['n_valid_seeds'], 0)
            self.assertIsNone(rate['mean'])

    def test_partial_evaluation_and_unresolved_defense_plot_without_runtime_warning(self):
        """Plotting a partial evaluation with unresolved defenses works without numpy warnings."""
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            row = dict(condition='copa', environment='five_agents', training_seed=0, episode=0,
                       undiscounted_team_return=0, resource_pickups=0, resource_deliveries=0,
                       defense_successes=0, defense_failures=0)
            with (p / 'task_metrics.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                plot_evaluation(p, p, ['copa', 'aqmix'])
            self.assertTrue((p / 'evaluation_comparison.pdf').is_file())
            with (p / 'evaluation_comparison.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({r['condition'] for r in rows}, {'copa'})
            self.assertEqual(next(r for r in rows if r['metric'] == 'defense_success_rate')['mean'], '')


if __name__ == '__main__':
    unittest.main()
