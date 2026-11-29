"""Prepare immutable experiments and run a bounded, restart-aware job queue."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import yaml
from .common import ROOT, METHODS, atomic_json, digest, identifier, timestamp, verify_files, verify_experiment
from .config import load_config, effective_batch
from .progress import ProgressDisplay, ProgressTracker


def preflight(config):
    """Fail fast if the selected device or logging backend cannot work.

    Args:
        config: Validated user configuration.

    Raises:
        RuntimeError: For missing packages, unavailable CUDA or missing W&B login.
    """
    # Do not start a costly queue with a missing selected logging dependency.
    required = ['torch', 'numpy', 'yaml', 'cloudpickle', 'tensorboardX']
    if config['logging']['backend'] in ('wandb', 'both'):
        required.append('wandb')
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('Missing dependencies: ' + ', '.join(missing) + '; install requirements-training.txt')
    if config['training']['device'] == 'cuda':
        # Check in a child process so the scheduler never forks after initializing CUDA.
        result = subprocess.run([sys.executable, '-c', 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=config['training']['cuda_visible_devices']), check=False)
        if result.returncode:
            raise RuntimeError('CUDA is unavailable; select training.device: cpu')
    if config['logging']['backend'] in ('wandb', 'both') and config['logging']['wandb']['mode'] == 'online':
        import wandb
        from wandb.sdk.lib.apikey import api_key
        if not api_key(settings=wandb.Settings()):
            raise RuntimeError('W&B online requires authentication: run wandb login, or select offline')


def prepare(config, output=None):
    """Create a new, self-contained experiment directory and its manifest.

    The verified author source (``copa/``) and this ``support/`` package are
    copied into the experiment and hashed, so the experiment keeps running the
    exact code it was created with even if the project files change later.

    Args:
        config: Validated user configuration.
        output: Experiment directory; defaults to ``results/<name>-<timestamp>``.

    Returns:
        Path of the new experiment directory.
    """
    upstream = json.loads((ROOT / 'copa/UPSTREAM.json').read_text())
    verify_files(ROOT / 'copa', upstream['source_sha256'])
    preflight(config)
    experiment = Path(output).resolve() if output else ROOT / 'results' / identifier(config['experiment']['name'])
    experiment.mkdir(parents=True, exist_ok=False)
    (experiment / 'source').mkdir()
    # Copy only verified inputs; unlisted files must never change the executed program.
    for name in upstream['source_sha256']:
        target = experiment / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / 'copa' / name, target)
    shutil.copy2(ROOT / 'copa/UPSTREAM.json', experiment / 'source/UPSTREAM.json')
    (experiment / 'support').mkdir()
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source, experiment / 'support' / source.name)
    (experiment / 'console').mkdir()
    (experiment / 'requested_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    jobs = []
    # One queued job per (method, seed); each runs as its own `support runtime` process.
    for method in config['experiment']['methods']:
        for seed in config['experiment']['seeds']:
            run = experiment / 'runs' / method / ('seed' + str(seed))
            jobs.append(dict(condition=method, method=METHODS[method], seed=seed, status='queued',
                run_dir=str(run), directory=str(run / 'checkpoints'), config_path=str(run / 'effective_config.yaml'),
                log=str(experiment / 'console' / ('{}-seed{}.log'.format(method, seed))),
                command=[sys.executable, '-B', '-m', 'support', 'runtime', '--experiment', str(experiment),
                         '--method', method, '--seed', str(seed)]))
    manifest = dict(schema_version=1, created_at=timestamp(), source_commit=upstream['source_commit'],
        source_origin=upstream['source_origin'], source_sha256=upstream['source_sha256'],
        support_sha256={p.name: digest(p) for p in (experiment / 'support').glob('*.py')},
        config=config, jobs=jobs, effective_batch_sizes={m: effective_batch(config, m) for m in config['experiment']['methods']})
    atomic_json(experiment / 'manifest.json', manifest)
    print('EXPERIMENT', experiment, flush=True)
    return experiment


def alive(pid):
    """Return True if process ``pid`` exists and is not a zombie (Linux /proc)."""
    try:
        # The third field of /proc/<pid>/stat is the state letter; 'Z' = zombie.
        return (Path('/proc') / str(pid) / 'stat').read_text().split(') ', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def matches(job):
    """Return True if the process recorded in ``job`` still runs the job's command.

    Guards against acting on an unrelated process that reused the same PID.
    """
    try:
        command = (Path('/proc') / str(job['pid']) / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        return command == job['command']
    except FileNotFoundError:
        return False


def run_queue(experiment, max_parallel=None, progress='auto'):
    """Run all queued jobs of an experiment, at most ``max_parallel`` at a time.

    A file lock guarantees a single scheduler per experiment. Calling this again
    on an existing experiment adopts jobs that are still running and skips
    completed ones.

    Args:
        experiment: Experiment directory created by :func:`prepare`.
        max_parallel: Concurrent jobs; defaults to the experiment's setting.
        progress: Terminal progress mode: 'auto', 'plain' or 'off'.

    Returns:
        Exit code: 0 all completed, 1 a job failed, 130 interrupted.
    """
    experiment = Path(experiment).resolve()
    manifest = json.loads((experiment / 'manifest.json').read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('Legacy queues are managed by train_author.py; use --config for a new experiment')
    verify_experiment(experiment, manifest, support=True)
    max_parallel = manifest['config']['training']['max_parallel'] if max_parallel is None else max_parallel
    if max_parallel < 1:
        raise ValueError('max_parallel must be positive')
    lock = (experiment / 'scheduler.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('This experiment already has a scheduler')
    try:
        return _run_locked(experiment, manifest, max_parallel, progress)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _run_locked(experiment, manifest, max_parallel, progress='auto'):
    """Scheduler loop; requires the experiment lock to be held by the caller.

    Every 0.5 s it reaps finished children, launches queued jobs while slots
    are free, writes ``processes.json`` and refreshes the progress display.
    On SIGINT/SIGTERM it stops all children (SIGTERM, then SIGKILL after 15 s).

    Args:
        experiment: Experiment directory.
        manifest: Parsed experiment manifest.
        max_parallel: Maximum number of concurrently running jobs.
        progress: Terminal progress mode.

    Returns:
        Exit code as described in :func:`run_queue`.
    """
    path = experiment / 'processes.json'
    jobs = json.loads(path.read_text())['jobs'] if path.exists() else [dict(j) for j in manifest['jobs']]
    # Reconcile the saved job table with reality after a scheduler restart.
    for job in jobs:
        run = Path(job['run_dir'])
        if job['status'] == 'running' and alive(job['pid']):
            if not matches(job):
                raise RuntimeError('Saved PID belongs to a different process')
        elif job['status'] == 'completed' or (run / 'completed.json').exists():
            if not (run / 'completed.json').exists():
                raise RuntimeError('Completed marker missing: ' + str(run))
            job['status'] = 'completed'
        elif run.exists():
            job.update(status='failed', error='Incomplete run preserved; use a new experiment for a retry')
    tracker = ProgressTracker(manifest['config'])
    display = ProgressDisplay(progress)
    children, stopping = {}, False
    def stop(signum, frame):
        """Signal handler: request a graceful stop at the next loop iteration."""
        nonlocal stopping
        stopping = True
    old_handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=manifest['config']['training']['cuda_visible_devices'],
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
    # Always import the experiment's frozen support package in learner children.
    environment.pop('PYTHONPATH', None)
    try:
        while True:
            # 1) Reap jobs whose process has exited.
            for index, job in enumerate(jobs):
                if job['status'] != 'running':
                    continue
                process = children.get(index)
                code = process.poll() if process is not None else None
                running = code is None if process is not None else alive(job['pid'])
                if not running:
                    complete = (Path(job['run_dir']) / 'completed.json').exists()
                    job.update(status='completed' if complete and code in (None, 0) else 'failed',
                               exit_code=code, finished_at=timestamp())
                    display.event(job['status'].upper(), job['condition'], job['seed'])
            # 2) Graceful shutdown on Ctrl+C / SIGTERM.
            if stopping:
                for job in jobs:
                    if job['status'] == 'running' and matches(job):
                        try:
                            os.kill(job['pid'], signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                deadline = time.monotonic() + 15
                while any(j['status'] == 'running' and alive(j['pid']) for j in jobs) and time.monotonic() < deadline:
                    time.sleep(0.1)
                for index, job in enumerate(jobs):
                    if job['status'] == 'running':
                        if alive(job['pid']) and matches(job):
                            os.killpg(job['pid'], signal.SIGKILL)
                        if index in children:
                            children[index].wait()
                        job['status'] = 'completed' if (Path(job['run_dir']) / 'completed.json').exists() else 'interrupted'
                snapshot = tracker.snapshot(jobs, max_parallel, 'interrupted')
                atomic_json(path, dict(status='interrupted', updated_at=timestamp(), jobs=jobs, progress=snapshot))
                display.render(snapshot, force=True)
                return 130
            # 3) Launch queued jobs while there are free slots (never after a failure).
            running = sum(j['status'] == 'running' for j in jobs)
            if not any(j['status'] in ('failed', 'interrupted') for j in jobs):
                for index, job in enumerate(jobs):
                    if running >= max_parallel:
                        break
                    if job['status'] != 'queued':
                        continue
                    verify_experiment(experiment, manifest, support=True)
                    if Path(job['run_dir']).exists():
                        raise RuntimeError('Refusing to overwrite: ' + job['run_dir'])
                    try:
                        with Path(job['log']).open('xb') as stream:
                            process = subprocess.Popen(job['command'], cwd=str(experiment), env=environment,
                                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    except OSError as error:
                        job.update(status='failed', error=repr(error), finished_at=timestamp())
                        display.event('FAILED TO START', job['condition'], job['seed'], str(error))
                        break
                    children[index] = process
                    job.update(status='running', pid=process.pid, started_at=timestamp())
                    running += 1
                    display.event('START', job['condition'], job['seed'], 'pid', process.pid)
                    # Persist each launch so a scheduler restart can adopt it.
                    atomic_json(path, dict(status='running', updated_at=timestamp(), jobs=jobs))
            # 4) Publish the job table and progress snapshot.
            completed = all(j['status'] == 'completed' for j in jobs)
            failed = any(j['status'] in ('failed', 'interrupted') for j in jobs) and not running
            status = 'completed' if completed else 'failed' if failed else 'running'
            snapshot = tracker.snapshot(jobs, max_parallel, status)
            atomic_json(path, dict(status=status, updated_at=timestamp(), max_parallel=max_parallel, jobs=jobs, progress=snapshot))
            display.render(snapshot, force=completed or failed)
            if completed or failed:
                return 0 if completed else 1
            time.sleep(0.5)
    finally:
        display.close()
        for s, handler in old_handlers.items():
            signal.signal(s, handler)


def main(args=None):
    """Command-line entry point of ``python -m support train``.

    Either prepares a new experiment from ``--config`` (with optional
    overrides) and runs it, or resumes the queue of an existing ``--experiment``.

    Args:
        args: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Exit code of the job queue (0 for ``--dry-run``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--config', type=Path)
    source.add_argument('--experiment', type=Path, help='Adopt live jobs / skip completed; no mid-training restart')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--backend', choices=['tensorboard', 'wandb', 'both'])
    parser.add_argument('--wandb-mode', choices=['online', 'offline'])
    parser.add_argument('--methods', nargs='+', choices=list(METHODS))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--total-steps', type=int)
    parser.add_argument('--max-parallel', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--progress', choices=['auto', 'plain', 'off'], default='auto',
                        help='Live terminal bars, periodic plain output, or no progress output')
    options = parser.parse_args(args)
    if options.experiment:
        if any(v is not None for v in (options.output, options.backend, options.wandb_mode,
                                      options.methods, options.seeds, options.total_steps)) or options.dry_run:
            parser.error('Existing experiments keep their frozen settings; only --max-parallel and --progress may change')
        if options.max_parallel is not None and options.max_parallel < 1:
            parser.error('--max-parallel must be positive')
        return run_queue(options.experiment, options.max_parallel, options.progress)
    overrides = {}
    for section, key, value in [('logging', 'backend', options.backend),
        ('experiment', 'methods', options.methods), ('experiment', 'seeds', options.seeds),
        ('training', 'total_steps', options.total_steps), ('training', 'max_parallel', options.max_parallel)]:
        if value is not None:
            overrides.setdefault(section, {})[key] = value
    if options.wandb_mode:
        overrides.setdefault('logging', {})['wandb'] = {'mode': options.wandb_mode}
    config = load_config(options.config, overrides)
    print(yaml.safe_dump(config, sort_keys=False), flush=True)
    print('Effective batch sizes:', {m: effective_batch(config, m) for m in config['experiment']['methods']}, flush=True)
    if options.dry_run:
        return 0
    return run_queue(prepare(config, options.output), progress=options.progress)
