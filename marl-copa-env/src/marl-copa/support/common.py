"""Paths, provenance and legacy experiment readers; no model imports."""
import hashlib
import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Project root: the directory that contains support/, copa/, configs/ and results/.
ROOT = Path(__file__).resolve().parents[1]
# Public method name -> the author's internal ``--method`` string.
METHODS = {'copa': 'aqmix+coach+vi', 'copa_without_vi': 'aqmix+coach',
           'aqmix': 'aqmix', 'aqmix_full': 'aqmix+full',
           'consensus': 'consensus'}
# Human-readable method names used in plots, tables and the progress display.
LABELS = {'copa': 'COPA', 'copa_without_vi': 'COPA w/o VI',
          'aqmix': 'AQMIX', 'aqmix_full': 'AQMIXFULL',
          'consensus': 'Decentralized Consensus'}
# Evaluation scenarios: the training composition plus two zero-shot team sizes.
ENVIRONMENTS = ('training_distribution', 'five_agents', 'six_agents')


def require(condition, message):
    """Keep scientific integrity checks active even with PYTHONOPTIMIZE / python -O."""
    if not condition:
        raise RuntimeError(message)


def timestamp():
    """Return the current time in JST (UTC+9) as an ISO-8601 string, to the second."""
    return datetime.now(timezone(timedelta(hours=9))).isoformat(timespec='seconds')


def identifier(prefix):
    """Build a unique, sortable name such as ``prefix-20261106-142800-123456``.

    Args:
        prefix: Leading text, usually the experiment name.

    Returns:
        The prefix followed by the current JST time down to microseconds.
    """
    return prefix + '-' + datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d-%H%M%S-%f')


def digest(path):
    """Return the SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    """Write ``value`` as JSON so readers never see a partially written file.

    The data goes to a temporary sibling file first and is then renamed over
    the destination, which is atomic on POSIX file systems.

    Args:
        path: Destination JSON file; parent directories are created.
        value: JSON-serialisable object (NaN/inf are rejected).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    # Unique siblings allow simultaneous evaluators to update the latest pointer.
    with tempfile.NamedTemporaryFile(mode='w', dir=str(path.parent), prefix=path.name + '.',
                                     suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def verify_files(directory, hashes):
    """Check that every listed file exists inside ``directory`` with the expected hash.

    Args:
        directory: Root the relative names are resolved against.
        hashes: Mapping of relative file name -> expected SHA-256 digest.

    Raises:
        RuntimeError: If a file is missing, escapes the directory or differs.
    """
    directory = Path(directory).resolve()
    for name, expected in hashes.items():
        path = (directory / name).resolve()
        if directory not in path.parents or not path.is_file() or digest(path) != expected:
            raise RuntimeError('Source/provenance mismatch: ' + str(path))


def verify_experiment(experiment, manifest, support=False):
    """Verify an experiment's frozen copies of the author source (and support code).

    Args:
        experiment: Experiment directory containing ``source/`` and ``support/``.
        manifest: Parsed ``manifest.json`` of that experiment.
        support: Also verify ``support/``; only manifests of schema version 1
            record those hashes, older experiments are skipped.
    """
    verify_files(Path(experiment) / 'source', manifest['source_sha256'])
    if support and manifest.get('schema_version') == 1:
        verify_files(Path(experiment) / 'support', manifest['support_sha256'])


def read_experiment(experiment):
    """Normalize new runs and the existing author-run manifests without rewriting them."""
    experiment = Path(experiment).resolve()
    # Older experiments list their runs in different places: the author's
    # reference runs, the live process table, or the manifest job list.
    manifest = json.loads((experiment / 'manifest.json').read_text())
    state_path = experiment / 'processes.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    jobs = manifest.get('reference_runs', []) + state.get('jobs', manifest.get('jobs', []))
    normalized, seen = [], set()
    for item in jobs:
        job = dict(item)
        # Legacy alias used by early experiments.
        condition = job.get('condition')
        if condition == 'without_vi':
            condition = 'copa_without_vi'
        # Very old manifests only stored the internal method string.
        if condition is None:
            condition = next((k for k, v in METHODS.items() if v == job['method']), None)
        if condition not in METHODS:
            raise ValueError('Unsupported method in manifest: ' + str(condition))
        job['condition'] = condition
        job['directory'] = str(Path(job['directory']).resolve())
        job.setdefault('run_dir', job['directory'])
        job.setdefault('config_path', str(Path(job['directory']) / 'config.yaml'))
        key = condition, job['seed']
        if key in seen:
            raise ValueError('Duplicate method/seed: ' + str(key))
        seen.add(key)
        normalized.append(job)
    if not normalized:
        raise ValueError('No jobs in experiment: ' + str(experiment))
    return manifest, normalized


def select_jobs(jobs, methods=None, seeds=None):
    """Filter jobs by method and seed and keep only completed runs.

    Args:
        jobs: Normalised jobs from :func:`read_experiment`.
        methods: Public method names to keep, or None for all.
        seeds: Seeds to keep, or None for all.

    Returns:
        The completed jobs that match.

    Raises:
        ValueError: If nothing matches, a requested method/seed does not exist,
            or an explicitly requested run is not completed yet.
    """
    selected = [j for j in jobs if (methods is None or j['condition'] in methods)
                and (seeds is None or j['seed'] in seeds)]
    if not selected:
        raise ValueError('No matching runs')
    for name, values, field in [('methods', methods, 'condition'), ('seeds', seeds, 'seed')]:
        if values is not None and set(values) - {j[field] for j in selected}:
            raise ValueError('Unknown selected ' + name)
    if methods is not None or seeds is not None:
        if any(j.get('status') != 'completed' for j in selected):
            raise ValueError('Selected runs are not completed')
    selected = [j for j in selected if j.get('status') == 'completed']
    if not selected:
        raise ValueError('No completed runs')
    return selected
