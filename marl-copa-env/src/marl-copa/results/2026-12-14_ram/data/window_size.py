"""Bytes per replay window (and per full replay buffer) for a run's effective config (RAM incident 2026-12-14).
Usage (container): PYTHONPATH=/root/marl-copa python3 -B r_evals/ram_20261214/window_size.py INSTALL_MODULE CONFIG
"""
import importlib
import sys

import numpy as np

importlib.import_module(sys.argv[1]).install()
from dycon import paths  # noqa: E402
paths.setup()
from dycon.config import load_run_config  # noqa: E402
from dycon.env.vec_env import VecEnv  # noqa: E402
from dycon.methods import build, dims_from_obs  # noqa: E402
from dycon.rollout import WindowRecorder  # noqa: E402
from dycon.train import derived  # noqa: E402


def nbytes(x):
    if isinstance(x, np.ndarray):
        return x.nbytes
    if isinstance(x, dict):
        return sum(nbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(nbytes(v) for v in x)
    return 8


cfg = load_run_config(sys.argv[2])
cfg.device = 'cpu'
n = cfg.training.n_envs
venv = VecEnv(cfg, n, 1)
obs = venv.reset()
method = build(cfg, dims_from_obs(obs, cfg), train=True)
rec = WindowRecorder(n, derived(cfg).window, method.dycon, cfg.obs.mode, None)
method.policy.reset(obs)
rec.reset()
wins = []
for t in range(40):
    a, r = method.policy.act(obs, 1.0, 1.0)
    nobs, rew, _, _ = venv.step(a)
    rec.add(obs, a, rew, record=r)
    wins += rec.windows(t)
    obs = nobs
w = wins[-1]
per = nbytes(w)
top = sorted(((nbytes(v), k) for k, v in w.items()), reverse=True)[:8]
print('K =', cfg.consensus.K, ' window bytes = %.1f KB' % (per / 1e3),
      ' full buffer (%d windows) = %.1f GB' % (cfg.training.buffer_size, per * cfg.training.buffer_size / 1e9))
for b, k in top:
    print('   %-14s %8.1f KB' % (k, b / 1e3))
