#!/usr/bin/env python3
"""Ceiling test (2027-01-01): what would a perfect plan give to robots that are already trained?

The targets that the trained v4 / v4.2 robots read are replaced, at every step, by the plan of a central planner
(exact assignment of :mod:`dycon45.solver` with the hand-written values of :mod:`dycon45.tasks45`):

* ``self``: no replacement (the run as trained);
* ``maps``: the planner knows the union of what all robots have seen (the best a perfect radio could give);
* ``all``: the planner sees every resource and invader;
* ``random``, ``none`` (2027-01-02): controls. Random known targets, drawn again every step, or no target at all (carrying
  robots go home, the others scout). If the reward stays the same, the robots do not use their plan.

Scripted robots (``*_go``) walk straight to the planned target, without any learned part. They show what the plan itself is
worth: ``all_go`` and ``maps_go`` use the two planners above; ``greedy_go`` has the same information and values as
``maps_go``, but every robot takes its own best task and ignores the others, so two robots may choose the same target.
``all_greedy_go`` is the same with the full view. ``maps_go - greedy_go`` and ``all_go - all_greedy_go`` are the value of agreeing. They do not depend on the run or the seed: one run is enough.

Everything else (movement policy, memory, radio) stays the run's own. It is a lower bound of what a good plan can give,
because these robots never trained with such a planner. Information only: nothing is selected with it.

Usage (container, from /root/marl-copa):
    python3 -B scripts/oneoff/ceiling_test.py --run tr_A_v42 --seed 1001 --set S5_scarce --planner maps --episodes 300
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class CentralPlanner:
    """Replaces ``(z, tau)`` in the Q-head's input ``[h; z; tau; ...]`` by the central plan."""

    def __init__(self, agent, kind):
        self.agent, self.kind = agent, kind
        self.M = self.sub = None
        agent.q_head.register_forward_pre_hook(self.swap)

    def reset(self):
        self.M = None

    def plan(self, obs):
        """Central plan of this step from the full observation dict (tensors)."""
        import torch
        import torch.nn.functional as F
        from dycon4 import tasks
        from dycon45 import solver, tasks45
        prm, alive = self.agent.prm, obs['alive']
        B, N = alive.shape
        inp = tasks.local_inputs(obs, 'A', alive, all_invaders=True)
        L = inp['seen'].shape[-1]
        if self.kind.startswith('all'):
            there = (obs['ms'][:, :, N:] * alive.unsqueeze(-1)).amax(1, keepdim=True).expand(B, N, L)
            pos = obs['e'][:, None, :, :2].expand(B, N, L, 2)
            M = tasks.pack(torch.ones_like(there), there, pos, torch.zeros_like(there), alive)
        else:
            M = tasks.init_map(B, N, alive.device, L) if self.M is None else self.M
            M = tasks.observe(M, inp, prm, alive)
            psi = tasks.psi_from_map(inp['own'], inp['hold'], M, prm)
            links = alive.unsqueeze(1).expand(B, N, N) * (1 - torch.eye(N, device=alive.device))
            M = self.M = tasks.merge(M, psi, links, torch.zeros(B, device=alive.device), prm, alive)
        one = M[torch.arange(B), alive.argmax(-1)]                            # every live robot holds the same map
        f = tasks45.features(one, inp['own'], inp['hold'], obs['c'], prm)
        gain, ok = tasks45.hand_values(f, inp['own'], inp['hold'], obs['c'], prm)
        if self.kind == 'random':
            gain = torch.rand_like(gain) + 1
        elif self.kind == 'none':
            ok = torch.zeros_like(ok)
        if 'greedy' in self.kind:
            top, task = torch.where(ok > 0, gain, torch.full_like(gain, -1.0)).max(-1)
            task = torch.where((top > 0) & (alive > 0), task, torch.full_like(task, -1))
        else:
            task = solver.assign(gain, ok * alive.unsqueeze(-1))
        scout = ((task < 0) & (inp['hold'][..., 0] > 0.5) & (alive > 0)).float()
        tau, _, lm = tasks45.targets(M, inp['own'], inp['hold'], task, scout.cumsum(-1) - scout,
                                     scout.sum(-1, keepdim=True).expand(B, N), prm)
        z = F.one_hot(tasks45.job_of(lm, inp['hold']), tasks.N_JOBS).float()
        # scripted mover: push along the axis with the larger remaining error (velocity taken into account)
        err = (tau[..., :2] - 2 * tasks45.STEP * obs['o'][..., :2])
        x_axis = err[..., 0].abs() >= err[..., 1].abs()
        self.go = torch.where(x_axis, torch.where(err[..., 0] < 0, 1, 2), torch.where(err[..., 1] < 0, 3, 4))
        self.sub = torch.cat([z, tau], -1) * alive.unsqueeze(-1)

    def swap(self, module, args):
        import torch
        x, h = args[0], self.agent.hidden
        if self.kind.endswith('_go'):
            return None
        return (torch.cat([x[..., :h], self.sub, x[..., h + self.sub.shape[-1]:]], -1),)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--set', dest='set_', nargs='+', required=True)
    ap.add_argument('--planner', nargs='+', choices=['self', 'maps', 'all', 'random', 'none', 'greedy_go', 'maps_go', 'all_greedy_go', 'all_go'], required=True)
    ap.add_argument('--episodes', type=int, default=300)
    ap.add_argument('--n_envs', type=int, default=25)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', type=Path, default=Path('results/2027-01-01_ceiling/data'))
    a = ap.parse_args()
    from dycon42.install import install
    install()
    import numpy as np
    import torch
    from dycon import paths
    from dycon.env.scenario import load_set
    from dycon.env.vec_env import VecEnv
    from dycon.eval_metrics import episode_counts
    from dycon.evaluate import evaluate_scenarios, load_checkpoint_config
    from dycon.methods import build, dims_from_obs
    from dycon.rollout import to_torch
    from dycon.scenarios_multi_invader import set_env_for
    paths.setup()
    ck = next(paths.find_run(a.run).glob('*/seed%d/best_val' % a.seed))
    jobs = []
    for s in a.set_:                                           # every environment pool before CUDA is initialised
        cfg = load_checkpoint_config(ck)
        cfg.device = a.device
        scenarios = load_set(s)[:a.episodes]
        set_env_for(cfg, scenarios)
        jobs.append((s, cfg, scenarios, VecEnv(cfg, a.n_envs, cfg.seed)))
    for s, cfg, scenarios, venv in jobs:
        for kind in a.planner:
            out = a.out / kind / a.run / ('seed%d_%s' % (a.seed, s))
            if (out / 'mean.json').exists():
                continue
            torch.manual_seed(cfg.seed)
            np.random.seed(cfg.seed)
            method = build(cfg, dims_from_obs(venv.reset(), cfg), train=False)
            method.load_for_eval(ck)
            pol = method.policy
            if kind != 'self':
                planner = CentralPlanner(pol.agent, kind)
                act, reset = pol.act, pol.reset

                def act_planned(obs, *x, _act=act, _pl=planner, **k):
                    with torch.no_grad():
                        _pl.plan(to_torch(obs, pol.device))
                    actions, rec = _act(obs, *x, **k)
                    return (_pl.go.cpu().numpy() if _pl.kind.endswith('_go') else actions), rec

                def reset_planned(obs, _reset=reset, _pl=planner):
                    _pl.reset()
                    return _reset(obs)
                pol.act, pol.reset = act_planned, reset_planned
            rows = evaluate_scenarios(method, venv, scenarios, cfg, dict(planner=kind, run=a.run, seed=a.seed, map=s),
                                      extra=episode_counts)
            out.mkdir(parents=True, exist_ok=True)
            with (out / 'episodes.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            mean = float(np.mean([r['M1_reward'] for r in rows]))
            (out / 'mean.json').write_text(json.dumps(dict(reward=mean, episodes=len(rows))) + '\n')
            print('%-5s %-16s seed %d %-15s %7.1f' % (kind, a.run, a.seed, s, mean), flush=True)
        venv.close()


if __name__ == '__main__':
    main()
