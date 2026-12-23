"""Same-target pairs split by the kind of the shared target (user question 3 / 4, 2026-12-14).

    python3 -B r_evals/v5fl_plan_vs_behaviour_20261214/pairs.py PKG LABEL RUN_DIR [SEED ...]

PKG = the install package (dycon5 for v4 / v5, dycon_mag1, dycon42). Greedy replays of the first 10 S5 scenarios,
best_val. Pairs of free (not carrying) agents whose targets are < 0.05 apart (the gate's measure), split by what the
shared target is: home / resource / invader (nearest alive landmark within 0.06) / other (scout ring, none).
Writes pairs_<LABEL>.json next to this file.
"""
import importlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

PKG, LABEL, RUN = sys.argv[1], sys.argv[2], sys.argv[3]
SEEDS = [int(s) for s in sys.argv[4:]] or [1001, 1003, 1005, 1007, 1009, 1011]
importlib.import_module(PKG + '.install').install()
from dycon import paths  # noqa: E402
paths.setup()
from dycon.config import load_run_config  # noqa: E402
from dycon.env.dynamic_env import DynamicResourceEnv  # noqa: E402
from dycon.env.scenario import load_set  # noqa: E402
from dycon.env.vec_env import stack  # noqa: E402
from dycon.methods import build, dims_from_obs  # noqa: E402
from dycon.rollout import DyConPolicy  # noqa: E402
from dycon.strategy import isolated_rng  # noqa: E402

torch.set_num_threads(2)
OUT = Path(__file__).resolve().parent


def kind(p, lms):
    d = [np.linalg.norm(p - x) if al else 9 for x, al in lms]
    k = int(np.argmin(d))
    if d[k] >= 0.06:
        return 'other'
    return 'home' if k == 0 else ('invader' if k == 7 else 'resource')


def seed_stats(run_dir):
    ck = run_dir / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    c = Counter()
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:10]:
            env = DynamicResourceEnv(cfg)
            obs1 = env.reset(sc)
            pol = DyConPolicy(method.agent, cfg.obs.mode, torch.device('cpu'), cfg)
            obs = stack([obs1])
            pol.reset(obs)
            for _ in range(cfg.env.max_steps):
                actions, rec = pol.act(obs, 0.0, cfg.consensus.T_r_end)
                job = np.asarray(rec['aux']['job'])[0]
                tgt = np.asarray(rec['aux']['target'])[0]
                w = env.world
                lms = [(np.array(l.state.p_pos), bool(l.alive)) for l in w.landmarks]
                free = [i for i in range(len(job)) if obs1['alive'][i] > 0 and job[i] >= 0 and int(w.agents[i].hold) == 0]
                fp = list(combinations(free, 2))
                if fp:
                    c['steps'] += 1
                    same = [(a, b) for a, b in fp if np.linalg.norm(tgt[a] - tgt[b]) < 0.05]
                    c['all'] += len(same) / len(fp)
                    for k in ('home', 'resource', 'invader', 'other'):
                        c[k] += sum(kind(tgt[a], lms) == k for a, b in same) / len(fp)
                obs1, _, _, _ = env.step(actions[0])
                obs = stack([obs1])
    n = c['steps']
    return {k: float(c[k] / n) for k in ('all', 'home', 'resource', 'invader', 'other')}


if __name__ == '__main__':
    res = {}
    for s in SEEDS:
        res['seed%d' % s] = seed_stats(paths.ROOT / RUN / 'dycon' / ('seed%d' % s))
        print(LABEL, s, res['seed%d' % s], flush=True)
    mean = {k: float(np.mean([r[k] for r in res.values()])) for k in next(iter(res.values()))}
    res['mean'] = mean
    print(LABEL, 'mean', mean, flush=True)
    (OUT / ('pairs_%s.json' % LABEL)).write_text(json.dumps(res, indent=1))
