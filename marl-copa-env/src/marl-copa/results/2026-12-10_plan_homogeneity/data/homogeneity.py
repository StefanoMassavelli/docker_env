"""Homogeneous or complementary plans? (user, 2026-12-10). Greedy replays of the first 10 S5 scenarios with the
best_val policy of every seed; per step, over pairs of active agents:

* job_pair_same     fraction of agent pairs with the same own job (m equally used jobs at random: 1/m);
* all_same          fraction of steps where every active agent has the same job;
* distinct_jobs     mean number of distinct jobs among the active agents;
* target_pair_same  fraction of pairs of NOT-carrying agents heading to the same target (within 0.05 sim units).
Writes homogeneity.json and homogeneity_summary.txt next to this file. Run inside the container
(PYTHONPATH=/root/marl-copa).
"""
import glob
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from dycon5.install import install
install()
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
ROOT = Path('/root/marl-copa')
OUT = Path(__file__).resolve().parent
RUNS = [('v4_std', 'results_v4/+v4A_std'), ('v4_obs02', 'results_v4/+v4A_obs02'),
        ('v5_FL', 'results_v5/+v5A_fl'), ('v5_EB', 'results_v5/tr_A_v5_eb')]
N_EP = 10
KEYS = ('job_pair_same', 'all_same', 'distinct_jobs', 'target_pair_same')


def seed_stats(run_dir):
    ck = run_dir / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    jp, ja, tp, dj = [], [], [], []
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:N_EP]:
            env = DynamicResourceEnv(cfg)
            obs1 = env.reset(sc)
            pol = DyConPolicy(method.agent, cfg.obs.mode, torch.device('cpu'), cfg)
            obs = stack([obs1])
            pol.reset(obs)
            for _ in range(cfg.env.max_steps):
                actions, rec = pol.act(obs, 0.0, cfg.consensus.T_r_end)
                job = np.asarray(rec['aux']['job'])[0]
                tgt = np.asarray(rec['aux']['target'])[0]
                act = [i for i in range(len(job)) if obs1['alive'][i] > 0 and job[i] >= 0]
                if len(act) >= 2:
                    pairs = list(combinations(act, 2))
                    jp.append(np.mean([job[a] == job[b] for a, b in pairs]))
                    ja.append(float(len({int(job[a]) for a in act}) == 1))
                    dj.append(len({int(job[a]) for a in act}))
                    free = [i for i in act if int(env.world.agents[i].hold) == 0]
                    fp = list(combinations(free, 2))
                    if fp:
                        tp.append(np.mean([np.linalg.norm(tgt[a] - tgt[b]) < 0.05 for a, b in fp]))
                obs1, _, _, _ = env.step(actions[0])
                obs = stack([obs1])
    return dict(job_pair_same=float(np.mean(jp)), all_same=float(np.mean(ja)), distinct_jobs=float(np.mean(dj)),
                target_pair_same=float(np.mean(tp)), m=int(cfg.model.n_roles))


def main():
    res = {}
    for label, root in RUNS:
        for d in sorted(glob.glob(str(ROOT / root / 'dycon' / 'seed*'))):
            d = Path(d)
            if not (d / 'best_val').is_dir():
                continue
            s = seed_stats(d)
            res.setdefault(label, {})[d.name] = s
            print(label, d.name, {k: round(v, 3) for k, v in s.items()}, flush=True)
    (OUT / 'homogeneity.json').write_text(json.dumps(res, indent=1))
    lines = ['Homogeneous or complementary? Greedy replays, first %d S5 scenarios, best_val, every seed.' % N_EP,
             'job_pair_same: pairs of agents with the same job (m jobs used uniformly at random: 1/m).',
             'all_same: steps with every agent on the same job. target_pair_same: pairs of not-carrying agents '
             'heading to the same target (< 0.05). Mean [min-max] over seeds.', '',
             '%-9s %5s %3s %18s %18s %18s %18s' % ('run', 'seeds', 'm', *KEYS)]
    for label, seeds in res.items():
        m = list(seeds.values())[0]['m']
        cells = []
        for k in KEYS:
            v = np.array([s[k] for s in seeds.values()])
            cells.append('%.2f [%.2f-%.2f]' % (v.mean(), v.min(), v.max()))
        lines.append('%-9s %5d %3d %18s %18s %18s %18s' % (label, len(seeds), m, *cells))
    (OUT / 'homogeneity_summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


main()
