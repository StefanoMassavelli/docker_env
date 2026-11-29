"""Strict user configuration; derive native values only inside the public Config."""
import copy
import math
import re
from pathlib import Path
import yaml
from .common import ROOT, METHODS, ENVIRONMENTS

# Complete user-facing schema with default values. A user YAML may only override
# keys that appear here (see merge); anything else is rejected as a typo.
#   experiment: what to run (methods x seeds).
#   training:   run length, batch size, rollout workers, device and native overrides.
#   logging:    TensorBoard and/or Weights & Biases settings.
#   evaluation: post-training evaluation episodes plus GIF settings; the GIF
#               ``archive_every_steps`` also sets how often the live dashboard
#               renderer keeps a copy in dashboard/<run>/history/ (0 = never).
DEFAULTS = {
    'experiment': {'name': 'resource_collection', 'methods': list(METHODS), 'seeds': [1000, 1001, 1003]},
    'training': {'total_steps': 5000000, 'centralized_every': 4, 'base_batch_size': 256,
                 'rollout_envs': 8, 'max_parallel': 2, 'device': 'cuda',
                 'cuda_visible_devices': '0', 'parameters': {}},
    'logging': {'backend': 'tensorboard', 'flush_secs': 10,
                'wandb': {'project': 'marl-copa', 'entity': None, 'mode': 'online'}},
    'evaluation': {'episodes': 500, 'seed': 9999, 'environments': list(ENVIRONMENTS),
                   'gif': {'episodes_per_run': 1, 'fps': 12, 'archive_every_steps': 100000}},
}
# Explicitly expose advanced native hyperparameters while protecting derived fields.
PARAMETERS = {'buffer_size', 'imaginary_lambda', 'n_heads', 'agent_hidden_dim',
              'coach_hidden_dim', 'mixer_embed_dim', 'mixer_hidden_dim', 'gamma', 'lr',
              'optim_alpha', 'optim_eps', 'grad_norm_clip', 'update_target_every',
              'update_every', 'vi_lambda', 'comm_range', 'consensus_rounds', 'consensus_hidden_dim'}


def merge(base, supplied, path=''):
    """Recursively overlay ``supplied`` onto ``base``, rejecting unknown keys.

    Args:
        base: Defaults (or an already merged configuration).
        supplied: User mapping with the same nesting as ``base``.
        path: Dotted prefix of the current level, used in error messages.

    Returns:
        A new merged dictionary; neither input is modified.

    Raises:
        ValueError: On unknown keys or a non-mapping where a mapping is expected.
    """
    if not isinstance(supplied, dict):
        raise ValueError(path + ' must be a mapping')
    result = copy.deepcopy(base)
    for key, value in supplied.items():
        full = path + key
        if key not in base:
            raise ValueError('Unknown config key: ' + full)
        # training.parameters is an open mapping restricted to the PARAMETERS whitelist.
        if full == 'training.parameters':
            if not isinstance(value, dict) or set(value) - PARAMETERS:
                raise ValueError('Unknown training.parameters; allowed: ' + ', '.join(sorted(PARAMETERS)))
            result[key] = copy.deepcopy(value)
        elif isinstance(base[key], dict):
            result[key] = merge(base[key], value, full + '.')
        else:
            result[key] = value
    return result


def positive(value, name, integer=False, zero=False):
    """Check that ``value`` is a finite number above zero (or at least zero).

    Args:
        value: The value to check; booleans are rejected even though they are ints.
        name: Configuration key used in the error message.
        integer: Also require an ``int``.
        zero: Allow exactly 0.

    Raises:
        ValueError: If the value does not satisfy the constraints.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + ' must be numeric')
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(name + ' must be finite and ' + ('nonnegative' if zero else 'positive'))
    if integer and not isinstance(value, int):
        raise ValueError(name + ' must be an integer')


def validate(config):
    """Validate a fully merged configuration and return it unchanged.

    Args:
        config: Output of :func:`merge` with all four top-level sections.

    Returns:
        The same ``config`` object.

    Raises:
        ValueError: Describing the first invalid setting found.
    """
    exp, tr, log, ev = (config[k] for k in ('experiment', 'training', 'logging', 'evaluation'))
    if not isinstance(exp['name'], str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', exp['name']):
        raise ValueError('experiment.name must contain only letters, digits, underscores or hyphens')
    for key, allowed in [('methods', METHODS), ('seeds', None)]:
        values = exp[key]
        if not isinstance(values, list) or not values:
            raise ValueError('experiment.' + key + ' must be a nonempty list')
        if key == 'methods':
            if any(not isinstance(v, str) or v not in allowed for v in values):
                raise ValueError('Unsupported experiment.methods')
        else:
            for seed in values:
                positive(seed, 'seed', integer=True, zero=True)
                if seed >= 2**32:
                    raise ValueError('seed must be below 2**32')
        if len(set(values)) != len(values):
            raise ValueError('Duplicate experiment.' + key)
    for key in ('total_steps', 'centralized_every', 'base_batch_size', 'rollout_envs', 'max_parallel'):
        positive(tr[key], 'training.' + key, integer=True)
    # 145 is the fixed episode length of the MPE84 task.
    if not 1 <= tr['centralized_every'] < 145:
        raise ValueError('centralized_every must be between 1 and 144')
    if tr['total_steps'] < 145 * tr['rollout_envs']:
        raise ValueError('total_steps must cover at least one complete rollout')
    # Each rollout worker i is seeded with seed + 1000 * i.
    if any(seed + 1000 * (tr['rollout_envs'] - 1) >= 2**32 for seed in exp['seeds']):
        raise ValueError('seed + rollout worker offset must be below 2**32')
    if tr['device'] not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda (native public code restriction)')
    if not isinstance(tr['cuda_visible_devices'], str):
        raise ValueError('cuda_visible_devices must be a quoted string')
    if log['backend'] not in ('tensorboard', 'wandb', 'both'):
        raise ValueError('logging.backend must be tensorboard, wandb or both')
    positive(log['flush_secs'], 'logging.flush_secs')
    wb = log['wandb']
    if wb['mode'] not in ('online', 'offline') or not isinstance(wb['project'], str) or not wb['project']:
        raise ValueError('Invalid wandb mode/project')
    if wb['entity'] is not None and (not isinstance(wb['entity'], str) or not wb['entity']):
        raise ValueError('wandb.entity must be null or a nonempty string')
    positive(ev['episodes'], 'evaluation.episodes', integer=True)
    positive(ev['seed'], 'evaluation.seed', integer=True, zero=True)
    if ev['seed'] >= 2**32:
        raise ValueError('evaluation.seed must be below 2**32')
    if (not isinstance(ev['environments'], list) or not ev['environments']
            or any(e not in ENVIRONMENTS for e in ev['environments'])
            or len(set(ev['environments'])) != len(ev['environments'])):
        raise ValueError('Invalid or duplicate evaluation.environments')
    positive(ev['gif']['episodes_per_run'], 'gif.episodes_per_run', integer=True, zero=True)
    positive(ev['gif']['fps'], 'gif.fps')
    positive(ev['gif']['archive_every_steps'], 'gif.archive_every_steps', integer=True, zero=True)
    if ev['gif']['episodes_per_run'] > ev['episodes'] or ev['gif']['fps'] > 100:
        raise ValueError('Require gifs <= episodes and fps <= 100')
    # Validate the advanced overrides on top of the author's defaults.
    native = native_settings(config)
    for key in PARAMETERS:
        if key not in native:
            continue
        positive(native[key], key, integer=key in {'buffer_size', 'n_heads', 'agent_hidden_dim',
                 'coach_hidden_dim', 'mixer_embed_dim', 'mixer_hidden_dim', 'update_target_every',
                 'update_every', 'consensus_rounds', 'consensus_hidden_dim'}, zero=key in {'vi_lambda', 'imaginary_lambda', 'gamma', 'optim_alpha'})
    if not 0 <= native['gamma'] <= 1 or not 0 <= native['optim_alpha'] <= 1:
        raise ValueError('gamma and optim_alpha must be in [0, 1]')
    if native['agent_hidden_dim'] % native['n_heads'] or native['coach_hidden_dim'] % native['n_heads']:
        raise ValueError('Hidden dimensions must be divisible by n_heads')
    # The coach methods enlarge the batch, which must still fit in the replay buffer.
    for method in exp['methods']:
        batch = effective_batch(config, method)
        if batch < 1 or batch > native['buffer_size']:
            raise ValueError('Effective batch size must be between 1 and buffer_size')
    return config


def load_config(path, overrides=None):
    """Load a user YAML file, apply optional overrides and validate the result.

    Args:
        path: YAML configuration file.
        overrides: Optional mapping (e.g. from command-line flags) applied last.

    Returns:
        The validated configuration dictionary.
    """
    supplied = yaml.safe_load(Path(path).read_text())
    config = merge(DEFAULTS, supplied)
    if overrides:
        config = merge(config, overrides)
    return validate(config)


def native_settings(config, source=None):
    """Translate the user configuration into the author's native config values.

    Args:
        config: Validated user configuration.
        source: Directory holding the author's ``config/default.yaml``
            (defaults to ``copa/`` in this project).

    Returns:
        Dictionary in the format of the author's ``default.yaml``.
    """
    source = Path(source or ROOT / 'copa')
    native = yaml.safe_load((source / 'config/default.yaml').read_text())
    tr = config['training']
    native.update(tr['parameters'])
    native.update(total_steps=tr['total_steps'], centralized_every=tr['centralized_every'],
                  batch_size=tr['base_batch_size'], n_rollout_threads=tr['rollout_envs'], device=tr['device'])
    native.setdefault('vi_lambda', 0.001)
    return native


def effective_batch(config, method):
    """Return the batch size a method really trains with.

    The author's Config multiplies the batch of coach methods by
    ``8 / centralized_every``; this mirrors that rule.

    Args:
        config: Validated user configuration.
        method: Public method name.

    Returns:
        Effective batch size as an integer.
    """
    tr = config['training']
    return int(tr['base_batch_size'] * 8 / tr['centralized_every']) if 'coach' in METHODS[method] else tr['base_batch_size']
