"""Actual CPU training, offline SDK parity, inference, GIF and legacy compatibility.

Run explicitly; not part of fast unittest discovery. No W&B online requests.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from support.common import METHODS, atomic_json, digest, read_experiment, timestamp, verify_experiment


def run(*arguments):
    """Print and run a command from the project root; raise if it fails."""
    print('CHECK_COMMAND', ' '.join(map(str, arguments)), flush=True)
    subprocess.run(list(map(str, arguments)), cwd=str(ROOT), check=True)


def read_csv(path):
    """Read a CSV file into a list of row dicts."""
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def wandb_history(root):
    """Read the logged history of an offline W&B run.

    Args:
        root: Directory containing the run's ``.wandb`` file.

    Returns:
        Mapping ``(metric, env_steps) -> value``.
    """
    from wandb.sdk.internal.datastore import DataStore
    from wandb.proto import wandb_internal_pb2
    store = DataStore()
    store.open_for_scan(str(next(Path(root).rglob('*.wandb'))))
    result = {}
    try:
        while True:
            data = store.scan_data()
            if data is None:
                break
            record = wandb_internal_pb2.Record()
            record.ParseFromString(data)
            if record.WhichOneof('record_type') == 'history':
                payload = {(item.key or '.'.join(item.nested_key)): json.loads(item.value_json)
                           for item in record.history.item}
                if 'env_steps' in payload:
                    result.update({(key, int(payload['env_steps'])): value for key, value in payload.items()
                                   if key != 'env_steps' and not key.startswith('_')})
    finally:
        store.close()
    return result


def check_backend_parity(experiments):
    """Check that TensorBoard, W&B and both backends produce identical training.

    The same smoke configuration is trained with each backend; scalars, runtime
    state and checkpoints must match, and every sink must contain exactly the
    values of metrics.csv.

    Args:
        experiments: Mapping backend name -> experiment directory.

    Returns:
        Summary of the verified properties for verification.json.
    """
    import numpy as np
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    baseline = experiments['tensorboard'] / 'runs/copa/seed0'
    expected = read_csv(baseline / 'metrics.csv')
    reference_state = json.loads((baseline / 'runtime.json').read_text())
    for backend, experiment in experiments.items():
        root = experiment / 'runs/copa/seed0'
        rows = read_csv(root / 'metrics.csv')
        assert rows == expected, (backend, 'CSV differs')
        local = {(r['tag'], int(r['env_steps'])): float(r['value']) for r in rows}
        state = json.loads((root / 'runtime.json').read_text())
        assert state['initial_parameters_sha256'] == reference_state['initial_parameters_sha256']
        assert state['learner_updates'] == reference_state['learner_updates'] > 0
        for name in ('mac.th', 'mixer.th', 'coach.th', 'vi.th'):
            a = torch.load(baseline / 'checkpoints' / name, map_location='cpu')
            b = torch.load(root / 'checkpoints' / name, map_location='cpu')
            assert a.keys() == b.keys()
            assert all(torch.equal(a[k], b[k]) for k in a), (backend, name)
        final = torch.load(root / 'checkpoints/mac.th', map_location='cpu')
        fingerprint = hashlib.sha256()
        for key, tensor in final.items():
            fingerprint.update(key.encode())
            fingerprint.update(tensor.contiguous().numpy().tobytes())
        assert fingerprint.hexdigest() != state['initial_parameters_sha256']['mac'], 'No parameter update'
        if backend != 'wandb':
            events = EventAccumulator(str(root / 'tensorboard'), size_guidance={'scalars': 0})
            events.Reload()
            actual = {(tag, e.step): e.value for tag in events.Tags()['scalars'] for e in events.Scalars(tag)}
            assert actual.keys() == local.keys()
            for key in local:
                np.testing.assert_allclose(actual[key], local[key], rtol=1e-6, atol=1e-6)
        else:
            assert not (root / 'tensorboard').exists()
        if backend != 'tensorboard':
            assert wandb_history(root / 'wandb') == local
        else:
            assert not (root / 'wandb').exists()
        manifest, _ = read_experiment(experiment)
        verify_experiment(experiment, manifest, support=True)
    manifest, jobs = read_experiment(experiments['tensorboard'])
    checks = {}
    for job in jobs:
        runtime = json.loads((Path(job['run_dir']) / 'runtime.json').read_text())
        assert job['status'] == 'completed' and runtime['learner_updates'] > 0
        assert runtime['environment_steps'] == 2320
        assert runtime['effective_batch_size'] == (512 if 'coach' in job['method'] else 256)
        config = __import__('yaml').safe_load(Path(job['config_path']).read_text())
        assert [config[k] for k in ('observation_dim', 'attribute_dim', 'entity_dim', 'n_actions')] == [14, 4, 7, 5]
        checks[job['condition']] = dict(updates=runtime['learner_updates'],
            scalars=len(read_csv(Path(job['run_dir']) / 'metrics.csv')),
            effective_batch_size=runtime['effective_batch_size'])
    return dict(equal_initial_and_final_model_tensors=True, equal_csv_all_points=True,
                real_wandb_history_matches_csv=True, tensorboard_matches_csv_float32_tolerance=True,
                metrics_per_copa_run=len(expected), methods=checks)


def check_cuda_smoke(experiment):
    """Check a short CUDA COPA run logged to both backends (completed, 2320 steps, sinks equal)."""
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    root = Path(experiment) / 'runs/copa/seed0'
    state = json.loads((root / 'runtime.json').read_text())
    assert state['status'] == 'completed' and state['learner_updates'] > 0
    assert state['environment_steps'] == 2320
    config = __import__('yaml').safe_load((root / 'effective_config.yaml').read_text())
    assert config['device'] == 'cuda'
    local = {(r['tag'], int(r['env_steps'])): float(r['value']) for r in read_csv(root / 'metrics.csv')}
    assert wandb_history(root / 'wandb') == local
    events = EventAccumulator(str(root / 'tensorboard'), size_guidance={'scalars': 0})
    events.Reload()
    actual = {(tag, e.step): e.value for tag in events.Tags()['scalars'] for e in events.Scalars(tag)}
    assert actual.keys() == local.keys()
    for key in local:
        np.testing.assert_allclose(actual[key], local[key], rtol=1e-6, atol=1e-6)
    return dict(device='cuda', steps=2320, updates=state['learner_updates'], scalars=len(local),
                real_wandb_and_tensorboard_match_csv=True, pytorch=state['pytorch'], cuda=state['cuda'])


def check_interrupt(output):
    """Check that SIGINT stops the queue cleanly and that a stopped experiment cannot be silently resumed.

    Also checks that a second scheduler on the same experiment is refused.
    """
    experiment = Path(output) / 'interrupted'
    command = ['bash', 'scripts/train.sh', '--config', 'configs/smoke.yaml',
               '--max-parallel', '1', '--output', str(experiment)]
    scheduler = subprocess.Popen(command, cwd=str(ROOT), start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 45
        runtime = experiment / 'runs/copa/seed0/runtime.json'
        while time.monotonic() < deadline:
            if runtime.exists() and json.loads(runtime.read_text())['status'] == 'running':
                break
            if scheduler.poll() is not None:
                raise AssertionError('Scheduler exited before interrupt test')
            time.sleep(.1)
        else:
            raise AssertionError('No live learner for interrupt test')
        second = subprocess.run(['bash', 'scripts/train.sh', '--experiment', str(experiment)],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
        assert second.returncode == 1 and 'already has a scheduler' in second.stdout
        scheduler.send_signal(__import__('signal').SIGINT)
        assert scheduler.wait(timeout=25) == 130
        state = json.loads((experiment / 'processes.json').read_text())
        assert state['status'] == 'interrupted'
        assert state['jobs'][0]['status'] == 'interrupted'
        assert all(j['status'] == 'queued' for j in state['jobs'][1:])
        assert not (experiment / 'runs/copa/seed0/completed.json').exists()
        assert len(list((experiment / 'console').glob('*.log'))) == 1
        original = digest(runtime)
        retry = subprocess.run(['bash', 'scripts/train.sh', '--experiment', str(experiment)],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=15)
        assert retry.returncode == 1 and digest(runtime) == original
        return dict(second_scheduler_rejected=True, interrupted_exit_code=130,
                    queued_jobs_not_started=True, incomplete_run_preserved=True)
    finally:
        if scheduler.poll() is None:
            scheduler.terminate()
            try:
                scheduler.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(scheduler.pid, __import__('signal').SIGKILL)
                scheduler.wait()


def main():
    """Run all integration checks and write ``<output-root>/verification.json``.

    Options: ``--output-root`` (new directory), ``--legacy-experiment`` (also check
    an old experiment), ``--cuda`` (add the CUDA smoke run).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--legacy-experiment', type=Path)
    parser.add_argument('--cuda', action='store_true', help='Also perform a CUDA COPA/both smoke run')
    options = parser.parse_args()
    output = options.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(started_at=timestamp(), status='running', output=str(output), checks={})
    path = output / 'verification.json'
    atomic_json(path, report)
    try:
        experiments = {b: output / b for b in ('tensorboard', 'wandb', 'both')}
        for backend, experiment in experiments.items():
            command = ['bash', 'scripts/train.sh', '--config', 'configs/smoke.yaml',
                       '--backend', backend, '--wandb-mode', 'offline', '--output', experiment]
            if backend != 'tensorboard':
                command.extend(['--methods', 'copa'])
            run(*command)
        report['checks']['training_and_logging'] = check_backend_parity(experiments)
        # Re-running a complete experiment must not modify model or scalar files.
        fingerprints = {str(p): digest(p) for p in experiments['tensorboard'].rglob('*')
                        if p.is_file() and (p.suffix == '.th' or p.name == 'metrics.csv')}
        run('bash', 'scripts/train.sh', '--experiment', experiments['tensorboard'])
        assert all(digest(p) == expected for p, expected in fingerprints.items())
        report['checks']['completed_runs_skipped_without_changes'] = True
        report['checks']['interrupt_and_lock'] = check_interrupt(output)
        nogif, gif = output / 'evaluation', output / 'gif'
        run('bash', 'scripts/evaluate.sh', '--experiment', experiments['tensorboard'],
            '--episodes', '2', '--gifs-per-run', '0', '--output', nogif)
        run('bash', 'scripts/evaluate.sh', '--experiment', experiments['tensorboard'],
            '--episodes', '1', '--environments', 'five_agents', '--gifs-per-run', '1', '--output', gif)
        episodes = read_csv(nogif / 'task_metrics.csv')
        recorded = read_csv(gif / 'task_metrics.csv')
        assert len(episodes) == 24 and len(recorded) == 4
        for row in recorded:
            expected = next(r for r in episodes if r['condition'] == row['condition']
                            and r['training_seed'] == row['training_seed'] and r['environment'] == row['environment']
                            and r['episode'] == row['episode'])
            assert row == expected, ('GIF affected inference', row['condition'])
        from PIL import Image
        for animation in gif.glob('*.gif'):
            with Image.open(animation) as image:
                assert 1 <= image.n_frames <= 146 and image.size == (700, 700) and image.info['loop'] == 0
                duration = 0
                for index in range(image.n_frames):
                    image.seek(index); image.load(); duration += image.info['duration']
                assert duration == 12170
        assert len(list(gif.glob('*.gif'))) == 4 and not list(gif.rglob('*.mp4'))
        assert all(r['reward_reconstruction_verified'] == 'True' and r['inventory_balance_verified'] == 'True' for r in episodes)
        report['checks']['evaluation'] = dict(episodes=24, methods=4, environments=3,
            gif_episodes=4, gif_rendered_frames_each=146, gif_size=[700, 700], all_frames_decoded=True,
            reward_and_inventory_verified=True, gif_and_no_gif_trajectories_and_metrics_identical=True)
        for backend, experiment in experiments.items():
            run('bash', 'scripts/plot.sh', '--experiment', experiment, '--evaluation', nogif,
                '--output', output / ('analysis-' + backend))
            for filename in ('training_curves.pdf', 'training_curves.png', 'training_curves.csv',
                             'training_curves_by_seed.pdf', 'optimization_diagnostics.pdf',
                             'evaluation_comparison.pdf'):
                assert (output / ('analysis-' + backend) / filename).stat().st_size > 0
        report['checks']['plots_from_all_backends'] = True
        legacy = options.legacy_experiment
        if legacy is None:
            candidate = ROOT / 'results/author_runs/author-baselines-20261102-120710'
            legacy = candidate if candidate.exists() else None
        if legacy is not None:
            legacy = legacy.resolve()
            run('bash', 'scripts/evaluate.sh', '--experiment', legacy, '--methods', 'copa', '--seeds', '1000',
                '--episodes', '1', '--environments', 'five_agents', '--gifs-per-run', '0',
                '--output', output / 'legacy-evaluation')
            old = legacy / 'evaluation/smoke-20261103-152938/task_metrics.csv'
            if old.exists():
                expected = next(r for r in read_csv(old) if r['condition'] == 'copa' and r['training_seed'] == '1000'
                                and r['environment'] == 'five_agents' and r['episode'] == '0')
                actual = read_csv(output / 'legacy-evaluation/task_metrics.csv')[0]
                assert actual == expected
            run('bash', 'scripts/plot.sh', '--experiment', legacy, '--seeds', '1000',
                '--evaluation', output / 'legacy-evaluation', '--output', output / 'legacy-analysis')
            report['checks']['legacy'] = dict(experiment=str(legacy), checkpoint_read=True,
                trajectory_and_events_equal_to_previous=old.exists(), tensorboard_plot_read=True)
        else:
            report['checks']['legacy'] = 'Skipped: legacy experiment not supplied/present'
        if options.cuda:
            import yaml
            config = yaml.safe_load((ROOT / 'configs/smoke.yaml').read_text())
            config['experiment']['methods'] = ['copa']
            config['training']['device'] = 'cuda'
            config['logging']['backend'] = 'both'
            config_path = output / 'cuda-config.yaml'
            config_path.write_text(yaml.safe_dump(config))
            run('bash', 'scripts/train.sh', '--config', config_path, '--output', output / 'cuda-both')
            report['checks']['cuda_smoke'] = check_cuda_smoke(output / 'cuda-both')
        report.update(status='passed', finished_at=timestamp())
    except BaseException as error:
        report.update(status='failed', finished_at=timestamp(), error=repr(error))
        raise
    finally:
        atomic_json(path, report)
    print('INTEGRATION_PASS', path, flush=True)


if __name__ == '__main__':
    main()
