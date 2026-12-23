"""How good are the agents' maps? (user 2026-12-19, DYCON44_PLAN D17). Works for v4, v4.2, v4.3 and v4.4 runs.

Greedy replays of the first S5 scenarios with each seed's best_val policy; at every step the map each active agent acted
on is compared with the simulator (slots 1-7: six resources and the invader). Diagnostic only, nothing is trained on it.

* ``coverage``  objects that exist and are "present" in the map, of all objects that exist;
* ``correct``   known entries that are right (exists or gone as stated; if it exists, within 0.05 sim units);
* ``stale``     entries stating "present" whose object is gone, of all entries stating "present";
* ``pos_err``   mean distance to the true position, over entries stating "present" whose object exists.

    python3 -B -m dycon44.map_quality --tags tr_A_v42 tr_A_v43 tr_A_v44_rule tr_A_v44_learned [--episodes 30] [--out FILE]
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from dycon44.install import install
install()
from dycon import paths   # noqa: E402
paths.setup()
from dycon4 import tasks   # noqa: E402

KEYS = ('coverage', 'correct', 'stale', 'pos_err')
NEAR = 0.05


def counts(M, alive, pos, exists):
    """Raw sums of one step: maps ``M [N, 8, 5]``, ``alive [N]``, true positions ``[8, 2]`` and existence ``[8]``."""
    M, pos, exists = np.asarray(M)[np.asarray(alive) > 0, 1:], np.asarray(pos)[1:], np.asarray(exists)[1:] > 0
    known, says = M[..., tasks.F_INFO] > 0, (M[..., tasks.F_INFO] > 0) & (M[..., tasks.F_PRES] > 0)
    err = np.linalg.norm(M[..., tasks.F_X:tasks.F_Y + 1] - pos, axis=-1)
    hit = says & exists
    right = known & np.where(exists, says & (err <= NEAR), ~says)
    return np.array([hit.sum(), exists.sum() * len(M), right.sum(), known.sum(), (says & ~exists).sum(), says.sum(),
                     err[hit].sum(), hit.sum()], float)


def ratios(s):
    """The four measures from the summed counts."""
    return {k: float(s[2 * i] / s[2 * i + 1]) if s[2 * i + 1] else float('nan') for i, k in enumerate(KEYS)}


def seed_quality(run_dir, episodes):
    """The four measures of one seed's best_val policy."""
    from dycon.config import load_run_config
    from dycon.env.dynamic_env import DynamicResourceEnv
    from dycon.env.scenario import load_set
    from dycon.env.vec_env import stack
    from dycon.methods import build, dims_from_obs
    from dycon.rollout import DyConPolicy
    from dycon.strategy import isolated_rng
    ck = Path(run_dir) / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    method = build(cfg, dims_from_obs(stack([DynamicResourceEnv(cfg).reset()]), cfg), train=False)
    method.load_for_eval(ck)
    total = np.zeros(8)
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:episodes]:
            env = DynamicResourceEnv(cfg)
            obs1 = env.reset(sc)
            pol = DyConPolicy(method.agent, cfg.obs.mode, torch.device('cpu'), cfg)
            pol.reset(stack([obs1]))
            for _ in range(cfg.env.max_steps):
                actions, _ = pol.act(stack([obs1]), 0.0, cfg.consensus.T_r_end)
                total += counts(pol.state['map'][0], obs1['alive'], obs1['e'][:tasks.N_LM, :2], obs1['lm_alive'][:tasks.N_LM])
                obs1, _, _, _ = env.step(actions[0])
    return ratios(total)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[1001, 1003, 1005, 1007, 1009, 1011])
    ap.add_argument('--episodes', type=int, default=30)
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    torch.set_num_threads(2)                    # small batches: more threads are slower and starve a running training
    lines = ['Map quality: greedy replays, first %d S5 scenarios, best_val, mean [min-max] over seeds.' % a.episodes, '',
             '%-22s %5s' % ('run', 'seeds') + ''.join('%22s' % k for k in KEYS)]
    for tag in a.tags:
        run = paths.find_run(tag)
        dirs = [] if run is None else [run / 'dycon' / ('seed%d' % s) for s in a.seeds]
        res = [seed_quality(d, a.episodes) for d in dirs if (d / 'best_val').is_dir()]
        cells = ['%.3f [%.3f-%.3f]' % (np.mean(v), min(v), max(v)) for v in ([r[k] for r in res] for k in KEYS)] if res \
            else ['no run found']
        lines.append('%-22s %5d' % (tag, len(res)) + ''.join('%22s' % c for c in cells))
        print(lines[-1], flush=True)
    if a.out:
        Path(a.out).write_text('\n'.join(lines) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
