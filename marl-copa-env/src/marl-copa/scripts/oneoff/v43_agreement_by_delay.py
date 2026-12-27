"""How often does v4.3's agreement guarantee hold when acting? (report Part 7.4, items 2 and 5; 2026-12-27)

Greedy replays of the first 36 S5 scenarios with each seed's best_val policy of tr_A_v43. Per episode: the share of steps in
which two agents of one connected component end the rounds with different claim tables (``cons_disagree``) and in which a
component's diameter is above 3 (``diam_gt_K``), grouped by the episode's message delay and, without delay, by its packet loss.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python3 -B scripts/oneoff/v43_agreement_by_delay.py      (container, about 5 min)
"""
import collections
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dycon44.install import install   # noqa: E402
install()
from dycon import paths   # noqa: E402
paths.setup()
from dycon.config import load_run_config   # noqa: E402
from dycon.env.dynamic_env import DynamicResourceEnv   # noqa: E402
from dycon.env.scenario import load_set   # noqa: E402
from dycon.env.vec_env import stack   # noqa: E402
from dycon.methods import build, dims_from_obs   # noqa: E402
from dycon.rollout import DyConPolicy   # noqa: E402
from dycon.strategy import isolated_rng   # noqa: E402

by_delay, by_loss = collections.defaultdict(list), collections.defaultdict(list)
for seed in (1001, 1003, 1005, 1007, 1009, 1011):
    ck = paths.find_run('tr_A_v43') / 'dycon' / ('seed%d' % seed) / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    method = build(cfg, dims_from_obs(stack([DynamicResourceEnv(cfg).reset()]), cfg), train=False)
    method.load_for_eval(ck)
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:36]:
            env = DynamicResourceEnv(cfg)
            obs = env.reset(sc)
            pol = DyConPolicy(method.agent, cfg.obs.mode, torch.device('cpu'), cfg)
            pol.reset(stack([obs]))
            steps = []
            for _ in range(cfg.env.max_steps):
                actions, rec = pol.act(stack([obs]), 0.0, cfg.consensus.T_r_end)
                steps.append([float(rec['aux'][k][0]) for k in ('cons_disagree', 'diam_gt_K')])
                obs, _, _, _ = env.step(actions[0])
            row = np.mean(steps, 0)
            by_delay[sc['channel']['delay']].append(row)
            if sc['channel']['delay'] == 0:
                by_loss[round(sc['channel']['p_loss'], 1)].append(row)
for name, groups in (('delay', by_delay), ('delay 0, packet loss about', by_loss)):
    for k in sorted(groups):
        dis, diam = np.mean(groups[k], 0)
        print('%s %s: %d episodes, steps with disagreement %.3f, diameter > 3 %.4f' % (name, k, len(groups[k]), dis, diam))
