"""The reality field computed from each agent's own map (partial, stale knowledge) vs from the true state.

Agents are driven by the MAP field (depletion by arrival among the agents' map-based options; a scripted ring sweep
when no option has value). The maps come from Mag1 seed 1001's map pipeline (own sensing + radio merges); its own
actions are discarded. Run inside the container:
PYTHONPATH=/root/marl-copa python3 -B r_evals/field_reality_20261214/map_check.py [N_EP]
"""
import json
import sys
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
from dycon_mag1 import agent as magent  # noqa: E402
from dycon_mag2 import reality as R  # noqa: E402
from dycon4 import tasks  # noqa: E402

OUT = Path(__file__).resolve().parent
N_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 20
COLOUR = (-1, 0, 1, 2, 0, 1, 2, -1)
cap = {}
_row = magent.Mag1Agent.own_row


def row_hook(self, M, amp, claim, valid):
    cap['M'] = M
    return _row(self, M, amp, claim, valid)


magent.Mag1Agent.own_row = row_hook


def true_state(w):
    res = [(k, np.array(lm.state.p_pos, float), int(lm.type) - 1) for k, lm in enumerate(w.landmarks[1:7], 1)
           if lm.alive]
    inv = np.array(w.landmarks[7].state.p_pos, float) if w.landmarks[7].alive else None
    return res, inv


def map_state(M):
    pres = (M[:, tasks.F_INFO] > 0) & (M[:, tasks.F_PRES] > 0)
    pos = M[:, tasks.F_X:tasks.F_Y + 1]
    res = [(k, pos[k].astype(float), COLOUR[k]) for k in range(1, 7) if pres[k]]
    inv = pos[7].astype(float) if pres[7] else None
    return res, inv


def sweep_goal(p):
    ang = np.arctan2(p[1], p[0]) + 0.8
    return np.array([np.cos(ang), np.sin(ang)]) * 0.7


def main():
    tm = json.load(open(OUT / 'validate.json'))['A']
    fm = R.RealityField(gamma=0.99, travel=R.TravelModel(tm['a'], tm['b']))
    ck = Path('results_mag1/tr_A_mag1/dycon/seed1001/best_val')
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    rets, rows, cnt = [], [], dict(catch=0, breach=0, collect=0, deliver=0)
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:N_EP]:
            env = DynamicResourceEnv(cfg)
            obs = stack([env.reset(sc)])
            pol = DyConPolicy(method.agent, cfg.obs.mode, torch.device('cpu'), cfg)
            pol.reset(obs)
            w, total = env.world, 0.0
            for t in range(cfg.env.max_steps):
                pol.act(obs, 0.0, cfg.consensus.T_r_end)
                M = cap['M'][0].numpy()
                tres, tinv = true_state(w)
                tpos = {k: p for k, p, _ in tres}
                opts_map, opts_true = {}, {}
                for i, ag in enumerate(w.agents):
                    if not ag.alive:
                        continue
                    x, hold = np.array(ag.state.p_pos, float), int(ag.hold) > 0
                    mres, minv = map_state(M[i])
                    args = (ag.attribute[:3], float(ag.attribute[3]))
                    opts_map[i] = fm.options(x, hold, *args, mres, minv)
                    opts_true[i] = fm.options(x, hold, *args, tres, tinv)
                    if not hold:
                        err = [np.linalg.norm(p - tpos[k]) for k, p, _ in mres if k in tpos]
                        bm = max(opts_map[i], key=lambda o: o[4])
                        bt = max(opts_true[i], key=lambda o: o[4])
                        tv = {(o[0], o[1]): o for o in opts_true[i]}
                        got = 0.0
                        if bm[4] > 0:
                            o = tv.get((bm[0], bm[1]))
                            if o is not None and (bm[0] != 'res' or np.linalg.norm(bm[2] - o[2]) < 0.1):
                                got = o[4]
                        rows.append(dict(n_known=len(mres), stale=float(np.mean([e > 0.1 for e in err])) if err else
                                         np.nan, pos_err=float(np.mean(err)) if err else np.nan,
                                         inv_known=float(minv is not None), inv_true=float(tinv is not None),
                                         none=float(bm[4] <= 0), same=float((bm[0], bm[1]) == (bt[0], bt[1])),
                                         v_map=float(bm[4]), v_true_best=float(bt[4]), v_got=float(got)))
                chosen = R.assign(opts_map)
                acts = np.zeros(len(w.agents), dtype=np.int64)
                for i, o in chosen.items():
                    ag = w.agents[i]
                    p, v, s = np.array(ag.state.p_pos, float), np.array(ag.state.p_vel, float), float(ag.attribute[3])
                    acts[i] = R.track(p, v, o[2] if o[4] > 0 else sweep_goal(p), s)
                pol.state['a'] = torch.as_tensor(acts).view(1, -1)
                o1, r, done, info = env.step(acts)
                total += r
                for ev in info['events']:
                    if ev['event'] in cnt:
                        cnt[ev['event']] += 1
                obs = stack([o1])
                if done:
                    break
            rets.append(total)
            print(len(rets), round(total, 1), flush=True)

    def m(k):
        v = [x[k] for x in rows if not np.isnan(x[k])]
        return float(np.mean(v))
    out = dict(return_mean=float(np.mean(rets)), return_sd=float(np.std(rets, ddof=1)), n_ep=len(rets),
               per_episode={k: v / len(rets) for k, v in cnt.items()},
               free_agent_steps=len(rows), known_resources=m('n_known'), stale_share=m('stale'),
               pos_err=m('pos_err'), invader_known_when_present=float(np.mean([x['inv_known'] for x in rows
                                                                               if x['inv_true'] > 0])),
               no_option_share=m('none'), same_best_as_truth=m('same'),
               value_believed=m('v_map'), value_obtained=m('v_got'), value_true_best=m('v_true_best'))
    json.dump(out, open(OUT / 'map_check.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
