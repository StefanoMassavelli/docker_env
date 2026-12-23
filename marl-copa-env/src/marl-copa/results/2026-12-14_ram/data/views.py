import importlib, sys
import numpy as np
importlib.import_module(sys.argv[1]).install()
from dycon import paths
paths.setup()
from dycon.config import load_run_config
from dycon.env.vec_env import VecEnv
from dycon.methods import build, dims_from_obs
from dycon.rollout import WindowRecorder
from dycon.train import derived
cfg = load_run_config(sys.argv[2]); cfg.device = 'cpu'
n = cfg.training.n_envs
venv = VecEnv(cfg, n, 1); obs = venv.reset()
method = build(cfg, dims_from_obs(obs, cfg), train=True)
rec = WindowRecorder(n, derived(cfg).window, method.dycon, cfg.obs.mode, None)
method.policy.reset(obs); rec.reset()
wins = []
for t in range(40):
    a, r = method.policy.act(obs, 1.0, 1.0)
    nobs, rew, _, _ = venv.step(a)
    rec.add(obs, a, rew, record=r)
    wins += rec.windows(t)
    obs = nobs
w = wins[-1]
tot_own = tot_base = 0
for k, v in w.items():
    if isinstance(v, np.ndarray):
        own = v.nbytes
        base = v.base.nbytes if (v.base is not None and isinstance(v.base, np.ndarray)) else 0
        tot_own += own; tot_base += max(base, own)
        if base > own:
            print('VIEW %-12s own %7d B  keeps base %8d B' % (k, own, base))
print('window own %.1f KB, with retained bases %.1f KB' % (tot_own / 1e3, tot_base / 1e3))
