"""Uniform interface over DyCon and the COPA-family baselines.

Both expose ``policy`` (acting), ``push`` (store a replay window), ``update``
(one learner step), ``save`` and ``load_for_eval`` so that ``train.py`` and
``evaluate.py`` contain no method-specific branches beyond the metric hooks.
"""
import os
from pathlib import Path

import torch

from dycon.learner import DyConLearner
from dycon.rollout import DyConPolicy


def save_atomic(state_dict, path):
    """``torch.save`` to a temp file, then rename: readers never load a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(state_dict, tmp)
    os.replace(tmp, path)


META_FILE = 'checkpoint_meta.json'


def write_meta(path, cfg):
    """Store the observation mode (and method) with the weights: ``checkpoint_meta.json``."""
    import json
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / (META_FILE + '.tmp')
    from dycon.config import sensing_label
    tmp.write_text(json.dumps(dict(obs_config(cfg), method=cfg.method, sensing=sensing_label(cfg))) + '\n')
    os.replace(tmp, path / META_FILE)


OBS_FIELDS = ('obs_mode', 'ego', 'fov_deg', 'fov_range_m')


def obs_config(cfg):
    """Observation configuration the weights depend on: mode, ego, cone aperture and length (resolved, m)."""
    from dycon.config import cone_range_m
    return dict(obs_mode=cfg.obs.mode, ego=bool(cfg.obs.get('ego', False)), fov_deg=float(cfg.obs.fov_deg),
                fov_range_m=float(cone_range_m(cfg)))


def saved_obs_config(path):
    """Observation configuration stored with the weights in ``path`` (None if unknown).

    ``checkpoint_meta.json`` first; older checkpoints use the ``effective_config.yaml`` next to them
    or of their run, read with :func:`dycon.config.load_run_config` (missing keys = how they were trained).
    """
    import json
    from dycon.config import load_run_config
    path = Path(path)
    try:
        meta = json.loads((path / META_FILE).read_text())
    except (OSError, ValueError):
        meta = None
    if meta is not None and all(k in meta for k in OBS_FIELDS):
        return {k: meta[k] for k in OBS_FIELDS}
    for d in (path, path.parent, path.parent.parent):
        if (d / 'effective_config.yaml').exists():
            try:
                out = obs_config(load_run_config(d / 'effective_config.yaml'))
            except Exception:
                continue
            if meta is not None and 'obs_mode' in meta:
                out['obs_mode'] = meta['obs_mode']
            return out
    if meta is not None and 'obs_mode' in meta:
        return dict(obs_mode=meta['obs_mode'])
    return None


def saved_obs_mode(path):
    """Observation mode the weights in ``path`` were trained with, or None if unknown.

    Read from ``checkpoint_meta.json``; checkpoints written before it existed use the
    ``effective_config.yaml`` next to them or of their run (``checkpoints/step_*`` and
    ``best_val`` are inside the run folder).
    """
    import json
    import yaml
    path = Path(path)
    try:
        return json.loads((path / META_FILE).read_text())['obs_mode']
    except (OSError, ValueError, KeyError):
        pass
    for d in (path, path.parent, path.parent.parent):
        try:
            saved = yaml.safe_load((d / 'effective_config.yaml').read_text()) or {}
        except (OSError, ValueError):
            continue
        return (saved.get('obs') or {}).get('mode', 'A')
    return None


def check_obs_mode(path, cfg):
    """Refuse to load weights trained with another observation configuration (the input features differ).

    Compared: observation mode, ``ego``, and in mode B the cone aperture and length.
    """
    saved = saved_obs_config(path)
    if saved is None:
        return
    want = obs_config(cfg)
    if saved.get('obs_mode') != want['obs_mode']:
        raise RuntimeError('checkpoint %s was trained in observation mode %s but this run uses mode %s: the '
                           'encoder input features differ, so it cannot be loaded (use --obs-mode %s)'
                           % (path, saved['obs_mode'], want['obs_mode'], saved['obs_mode']))
    if want['obs_mode'] != 'B':
        return
    diff = ['%s: saved %s, requested %s' % (k, saved[k], want[k]) for k in OBS_FIELDS[1:]
            if k in saved and saved[k] != want[k]]
    if diff:
        raise RuntimeError('checkpoint %s was trained with a different observation configuration (%s); it cannot '
                           'be loaded with these settings' % (path, '; '.join(diff)))


check_obs_config = check_obs_mode


def dims_from_obs(obs, cfg):
    """Input sizes of the networks, read from one observation dict [B, ...]."""
    return dict(observation_dim=int(obs['o'].shape[-1]), attribute_dim=int(obs['c'].shape[-1]),
                entity_dim=int(obs['e'].shape[-1]), n_actions=int(cfg.env.n_actions))


class DyConMethod:
    """DyCon learner + stateful policy."""
    dycon = True

    def __init__(self, cfg, dims, train=True):
        """Build the learner (it owns the agent) and the rollout policy."""
        self.cfg = cfg
        self.learner = DyConLearner(cfg, dims)
        self.agent = self.learner.agent
        self.policy = DyConPolicy(self.agent, cfg.obs.mode, torch.device(cfg.device), cfg)
        self.has_target_head = True          # False after loading an older checkpoint without it

    def push(self, window):
        """Store a window in the DyCon replay buffer."""
        self.learner.buffer.push(window)

    def update(self, T_r, logger, step):
        """One DyCon learner update."""
        return self.learner.update(T_r, logger, step)

    def save(self, path):
        """Save all DyCon weights (+ ``checkpoint_meta.json`` with the observation mode)."""
        self.learner.save(str(path))
        write_meta(path, self.cfg)

    def save_eval(self, path):
        """Save only the execution weights (``agent.th``), atomically - the dashboard's live snapshot."""
        save_atomic(self.agent.state_dict(), Path(path) / 'agent.th')
        write_meta(path, self.cfg)

    def load_for_eval(self, path):
        """Load the agent weights (the only network used at execution).

        Strict, except for the diagnostic ``target_head.*`` weights: checkpoints
        written before the head existed load with an untrained head (a warning is
        printed; ``self.has_target_head`` is then False and head readouts are NaN).
        """
        check_obs_mode(path, self.cfg)
        state = torch.load(f'{path}/agent.th', map_location=torch.device(self.cfg.device))
        missing, unexpected = self.agent.load_state_dict(state, strict=False)
        real_missing = [k for k in missing if not k.startswith('target_head.')]
        if real_missing or unexpected:
            raise RuntimeError('agent.th does not match the DyCon agent: missing %s, unexpected %s'
                               % (real_missing, unexpected))
        self.has_target_head = not missing
        if missing:
            print('[load] %s has no target head (older checkpoint): colour readout disabled' % path, flush=True)
        self.agent.eval()


def build(cfg, dims, train=True):
    """Instantiate the method selected by ``cfg.method``."""
    if cfg.method == 'dycon':
        return DyConMethod(cfg, dims, train)
    from dycon.baselines import CopaMethod
    return CopaMethod(cfg, dims, train)
