"""Homogeneous or complementary? The problem-3 measure and the v42 gate (user, 2026-12-10 / 2026-12-12).

Greedy replays of the first 10 S5 scenarios with the best_val policy of each seed (the method of
``r_evals/plan_homogeneity_20261210/homogeneity.py``, unchanged); per step, over pairs of active agents:

* ``job_pair_same``     pairs with the same own job;
* ``all_same``          steps where every active agent has the same job;
* ``distinct_jobs``     distinct jobs among the active agents;
* ``target_pair_same``  pairs of NOT-carrying agents heading to the same target (within 0.05 sim units).

Gate (user, 2026-12-12): problem 3 counts as resolved when the mean ``target_pair_same`` of the seeds is at most
``--gate`` (0.25, v4 level: v4 0.18 [0.14-0.25], v5 FL 0.62). Exit code 3 when it is not.

    python3 -B -m dycon42.homogeneity --tag tr_A_v42 --seeds 1001 1003 1005 --gate 0.25 --out FILE
    python3 -B -m dycon42.homogeneity --tag tr_A_v42 --compare --out FILE   (all seeds + v4 / v5 rows)

``--root DATA`` (e.g. ``ablations/v4.2/noGRU/data``) reads ``DATA/<TAG>``; default: :func:`dycon.paths.find_run`.

Run inside the container (PYTHONPATH=/root/marl-copa).
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from dycon42.install import install
install()
from dycon import paths  # noqa: E402
paths.setup()

KEYS = ('job_pair_same', 'all_same', 'distinct_jobs', 'target_pair_same')
N_EP = 10
STORED = paths.moved('r_evals/plan_homogeneity_20261210/homogeneity.json')[0]   # v4 / v5 rows (2026-12-10)


def seed_stats(run_dir, n_ep=N_EP):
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
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    jp, ja, tp, dj = [], [], [], []
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:n_ep]:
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


def row(label, seeds):
    """One summary line: mean [min-max] over seeds per measure."""
    m = list(seeds.values())[0]['m']
    cells = []
    for k in KEYS:
        v = np.array([s[k] for s in seeds.values()])
        cells.append('%.2f [%.2f-%.2f]' % (v.mean(), v.min(), v.max()))
    return '%-9s %5d %3d %18s %18s %18s %18s' % (label, len(seeds), m, *cells)


def header():
    return ['Homogeneous or complementary? Greedy replays, first %d S5 scenarios, best_val, every seed.' % N_EP,
            'target_pair_same: pairs of not-carrying agents heading to the same target (< 0.05); mean [min-max].', '',
            '%-9s %5s %3s %18s %18s %18s %18s' % ('run', 'seeds', 'm', *KEYS)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', help='data folder holding TAG (relative to the project or absolute); default: find_run')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, help='default: every seed with a best_val checkpoint')
    ap.add_argument('--gate', type=float, help='exit 3 when the mean target_pair_same is above this value')
    ap.add_argument('--compare', action='store_true', help='add the stored v4 / v5 rows')
    ap.add_argument('--label', default='v42')
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    run = paths.ROOT / a.root / a.tag if a.root else paths.find_run(a.tag)
    if run is None:
        print('run %s not found' % a.tag)
        return 2
    base = run / 'dycon'
    dirs = [base / ('seed%d' % s) for s in a.seeds] if a.seeds else sorted(base.glob('seed*'))
    dirs = [d for d in dirs if (d / 'best_val').is_dir()]
    if not dirs:
        print('no best_val checkpoint under %s' % base)
        return 2
    res = {}
    for d in dirs:
        res[d.name] = seed_stats(d)
        print(d.name, {k: round(v, 3) for k, v in res[d.name].items()}, flush=True)
    lines = header()
    if a.compare and STORED.exists():
        stored = json.loads(STORED.read_text())
        for label, seeds in stored.items():
            lines.append(row(label, seeds))
    lines.append(row(a.label, res))
    code = 0
    if a.gate is not None:
        mean = float(np.mean([s['target_pair_same'] for s in res.values()]))
        ok = mean <= a.gate
        lines += ['', 'GATE %s: mean target_pair_same = %.3f over %d seeds (%s), threshold %.2f' % (
            'PASSED' if ok else 'FAILED', mean, len(res), ' '.join(sorted(res)), a.gate)]
        code = 0 if ok else 3
    text = '\n'.join(lines) + '\n'
    print(text)
    if a.out:
        Path(a.out).write_text(text)
        Path(a.out).with_suffix('.json').write_text(json.dumps(res, indent=1))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
