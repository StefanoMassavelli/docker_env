"""Observation fingerprints of Mode A and Mode B (default config; regenerate ONLY on purpose).

The Mode B golden was recorded with the former 2 m cone (``MODE_B_GOLDEN_OBS``); the test and ``--write``
pass that override, so it keeps checking the Mode B code path after the default became 1.13 m.

``python3 -B tests/modeA_golden.py --write [--mode B]`` stores the SHA-256 of every observation array of
the first 3 S5 scenarios x 145 steps under fixed random actions in ``tests/data/mode<M>_obs_golden.json``.
The tests (test_dycon_modeB.py, test_dycon_ego.py) recompute them and require a bit-for-bit match.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
GOLDEN = Path(__file__).resolve().parent / 'data' / 'modeA_obs_golden.json'
GOLDEN_B = Path(__file__).resolve().parent / 'data' / 'modeB_obs_golden.json'
MODE_B_GOLDEN_OBS = {'obs': {'fov_range_m': 2}}   # cone length the Mode B golden was recorded with


def fingerprint(n_scenarios=3, mode='A', overrides=None, keys=None):
    """``{key: sha256}`` over all steps of the first S5 scenarios (default config in ``mode``).

    Args:
        overrides: Extra config overrides (e.g. ``{'obs': {'ego': True}}``).
        keys: Only these observation keys (default: all).
    """
    import numpy as np
    from dycon.config import load
    from dycon.env.scenario import load_set
    from dycon.env.vec_env import VecEnv
    over = {'device': 'cpu', 'obs': {'mode': mode}}
    for section, values in (overrides or {}).items():
        over.setdefault(section, {}).update(values)
    cfg = load(overrides=over)
    scenarios = load_set('S5')[:n_scenarios]
    venv = VecEnv(cfg, n_scenarios, cfg.seed, in_process=True)
    rng = np.random.default_rng(12345)
    obs = venv.reset(scenarios)
    digests = {}

    def add(o):
        for k in sorted(o):
            if keys is not None and k not in keys:
                continue
            a = np.ascontiguousarray(np.asarray(o[k]))
            h = digests.setdefault(k, hashlib.sha256())
            h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    add(obs)
    for _ in range(cfg.env.max_steps):
        obs, reward, _, _ = venv.step(rng.integers(0, 5, (n_scenarios, cfg.env.n_slots)))
        add(obs)
        add({'reward': np.asarray(reward)})
    venv.close()
    return {k: h.hexdigest() for k, h in digests.items()}


if __name__ == '__main__':
    mode = 'B' if '--mode' in sys.argv and sys.argv[sys.argv.index('--mode') + 1] == 'B' else 'A'
    fp = fingerprint(mode=mode, overrides=MODE_B_GOLDEN_OBS if mode == 'B' else None)
    target = GOLDEN_B if mode == 'B' else GOLDEN
    if '--write' in sys.argv:
        target.write_text(json.dumps(fp, indent=1, sort_keys=True) + '\n')
        print('wrote', target, len(fp), 'keys')
    else:
        print(json.dumps(fp, indent=1, sort_keys=True))
