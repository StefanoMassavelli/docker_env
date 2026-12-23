"""Does the agent go where its plan says? v5 FL (plan reads "home") vs v4 (user, 2026-12-13, question 3).

Greedy replays of the first 10 S5 scenarios, best_val, seeds 1001-1011 of +v4A_std and +v5A_fl. Per step and alive
agent: the decoded target point (aux['target']) and its kind (nearest alive landmark within 0.06: home / resource /
invader, else "other" = scout ring, intercept lead or no target). Then, from the trajectory:
* reach12   the agent comes within r = 0.1 of that target point within the next 12 steps;
* at_t      it is already within 0.1 at step t;
* where12   what the agent is next to 12 steps later (landmark within 0.1, else none);
* near_home share of steps within 0.3 of home.
Split by carrying / not carrying. Run inside the container: python3 -B r_evals/v5fl_plan_vs_behaviour_20261214/plan_follow.py
"""
import json
import sys
from collections import Counter, defaultdict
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
OUT = Path(__file__).resolve().parent
RUNS = {'v4_std': 'results_v4/+v4A_std', 'v5_FL': 'results_v5/+v5A_fl'}
SEEDS = (1001, 1003, 1005, 1007, 1009, 1011)
N_EP, H, R = 10, 12, 0.1


def kind(k):
    return 'home' if k == 0 else ('invader' if k == 7 else 'resource')


def lm_kind(p, lms, tol):
    d = [np.linalg.norm(p - x) if al else 9 for x, al in lms]
    k = int(np.argmin(d))
    return kind(k) if d[k] < tol else None


def seed_stats(run_dir):
    ck = run_dir / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    c = defaultdict(Counter)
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
                tgt = np.asarray(rec['aux']['target'])[0]
                w = env.world
                lms = [(np.array(l.state.p_pos), bool(l.alive)) for l in w.landmarks]
                ag = [(np.array(a.state.p_pos), int(a.hold), obs1['alive'][i] > 0) for i, a in enumerate(w.agents)]
                traj.append((tgt.copy(), lms, ag))
                obs1, _, _, _ = env.step(actions[0])
                obs = stack([obs1])
            T = len(traj)
            for t in range(T - H):
                tgt, lms, ag = traj[t]
                home = lms[0][0]
                for i, (p, hold, alive) in enumerate(ag):
                    if not alive or not traj[t + H][2][i][2]:
                        continue
                    grp = 'carrying' if hold else 'free'
                    tk = lm_kind(tgt[i], lms, 0.06) or 'other'
                    future = [traj[t + s][2][i][0] for s in range(1, H + 1)]
                    reach = min(np.linalg.norm(q - tgt[i]) for q in future) < R
                    c[grp]['n'] += 1
                    c[grp]['tgt_' + tk] += 1
                    c[grp]['reach_' + tk] += reach
                    c[grp]['at_' + tk] += np.linalg.norm(p - tgt[i]) < R
                    c[grp]['near_home'] += np.linalg.norm(p - home) < 0.3
                    p12, lms12 = traj[t + H][2][i][0], traj[t + H][1]
                    c[grp]['where_' + (lm_kind(p12, lms12, R) or 'none')] += 1
    return {g: dict(v) for g, v in c.items()}


def summary(stats):
    out = {}
    for g in ('free', 'carrying'):
        tot = Counter()
        for s in stats.values():
            tot.update(s.get(g, {}))
        n = tot['n']
        row = {'steps': n, 'near_home': tot['near_home'] / n}
        for k in ('home', 'resource', 'invader', 'other'):
            nk = tot['tgt_' + k]
            row['target_' + k] = nk / n
            row['reach12_given_' + k] = tot['reach_' + k] / nk if nk else None
            row['already_at_given_' + k] = tot['at_' + k] / nk if nk else None
        for k in ('home', 'resource', 'invader', 'none'):
            row['where12_' + k] = tot['where_' + k] / n
        out[g] = row
    return out


if __name__ == '__main__':
    res = {}
    for label, rd in RUNS.items():
        res[label] = {}
        for s in SEEDS:
            res[label]['seed%d' % s] = seed_stats(paths.ROOT / rd / 'dycon' / ('seed%d' % s))
            print(label, s, flush=True)
    (OUT / 'plan_follow_raw.json').write_text(json.dumps(res, indent=1, default=float))
    summ = {label: summary(st) for label, st in res.items()}
    (OUT / 'plan_follow.json').write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))
