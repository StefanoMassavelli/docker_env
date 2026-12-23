"""Mag1's plan diversification (user, 2026-12-13, question 4). Greedy replays of the first 10 S5 scenarios, best_val,
seeds 1001-1011 of tr_A_mag1. Mag1's own "job" = the argmax entity of its own claim row (0 home, 1-6 resources,
7 invader); target = that entity's position in the agent's map.

* the problem-3 measures of dycon42.homogeneity: job_pair_same, all_same, distinct_jobs, target_pair_same (free pairs);
* target kinds of free agents, reach12 (the agent gets within 0.1 of its target within 12 steps);
* how sharp the own claim row is (max softmax probability at the agent's tau_f).
Run inside the container: python3 -B r_evals/mag1_plan_20261214/mag1_plan.py
"""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from dycon_mag1.install import install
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
OUT = Path(__file__).resolve().parent
SEEDS = (1001, 1003, 1005, 1007, 1009, 1011)
N_EP, H, R = 10, 12, 0.1


def kind(k):
    return 'home' if k == 0 else ('invader' if k == 7 else 'resource')


def seed_stats(run_dir):
    ck = run_dir / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    jp, ja, dj, tp, pmax = [], [], [], [], []
    c = Counter()
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:N_EP]:
            env = DynamicResourceEnv(cfg)
            obs1 = env.reset(sc)
            pol = DyConPolicy(method.agent, cfg.obs.mode, torch.device('cpu'), cfg)
            obs = stack([obs1])
            pol.reset(obs)
            traj = []
            for _ in range(cfg.env.max_steps):
                actions, rec = pol.act(obs, 0.0, cfg.consensus.T_r_end)
                ax = rec['aux']
                job = np.asarray(ax['job'])[0]
                tgt = np.asarray(ax['target'])[0]
                ol = torch.as_tensor(np.asarray(ax['own_logits'])[0]).float()
                pr = torch.softmax(ol, -1).max(-1)[0].numpy()
                w = env.world
                act = [i for i in range(len(job)) if obs1['alive'][i] > 0 and job[i] >= 0]
                free = [i for i in act if int(w.agents[i].hold) == 0]
                if len(act) >= 2:
                    pairs = list(combinations(act, 2))
                    jp.append(np.mean([job[a] == job[b] for a, b in pairs]))
                    ja.append(float(len({int(job[a]) for a in act}) == 1))
                    dj.append(len({int(job[a]) for a in act}))
                    fp = list(combinations(free, 2))
                    if fp:
                        tp.append(np.mean([np.linalg.norm(tgt[a] - tgt[b]) < 0.05 for a, b in fp]))
                for i in free:
                    pmax.append(float(pr[i]))
                    c['tgt_' + kind(int(job[i]))] += 1
                    c['n'] += 1
                traj.append((tgt.copy(), job.copy(), [(np.array(a.state.p_pos), int(a.hold), obs1['alive'][i] > 0)
                                                      for i, a in enumerate(w.agents)]))
                obs1, _, _, _ = env.step(actions[0])
                obs = stack([obs1])
            for t in range(len(traj) - H):
                tgt, job, ag = traj[t]
                for i, (p, hold, alive) in enumerate(ag):
                    if not alive or hold or job[i] < 0 or not traj[t + H][2][i][2]:
                        continue
                    reach = min(np.linalg.norm(traj[t + s][2][i][0] - tgt[i]) for s in range(1, H + 1)) < R
                    k = kind(int(job[i]))
                    c['rn_' + k] += 1
                    c['reach_' + k] += reach
    n = c['n']
    return dict(job_pair_same=float(np.mean(jp)), all_same=float(np.mean(ja)), distinct_jobs=float(np.mean(dj)),
                target_pair_same=float(np.mean(tp)), own_row_max_p=float(np.mean(pmax)),
                **{'target_' + k: c['tgt_' + k] / n for k in ('home', 'resource', 'invader')},
                **{'reach12_' + k: (c['reach_' + k] / c['rn_' + k] if c['rn_' + k] else None)
                   for k in ('home', 'resource', 'invader')})


if __name__ == '__main__':
    res = {}
    for s in SEEDS:
        res['seed%d' % s] = seed_stats(paths.ROOT / 'results_mag1/tr_A_mag1/dycon' / ('seed%d' % s))
        print(s, json.dumps(res['seed%d' % s]), flush=True)
    (OUT / 'mag1_plan.json').write_text(json.dumps(res, indent=1))
    keys = list(next(iter(res.values())))
    print('\nmean over seeds:')
    for k in keys:
        v = [r[k] for r in res.values() if r[k] is not None]
        print('  %-18s %.3f [%.3f-%.3f]' % (k, np.mean(v), min(v), max(v)))
