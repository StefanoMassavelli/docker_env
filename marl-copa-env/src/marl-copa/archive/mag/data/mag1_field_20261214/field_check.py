"""Why Mag1's own "job" is mostly home (user, 2026-12-14). Greedy replays of S5 scenarios, best_val of tr_A_mag1.
Captures, at the final own-row evaluation of each step, the amplitudes a_ie, the hand-written prior, the importance u,
the claim mass and the own row; decomposes Phi_i(p_home) into home's own well and the other wells' basins.
Run inside the container: python3 -B r_evals/mag1_field_20261214/field_check.py
"""
import json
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
from dycon_mag1 import agent as magent, field  # noqa: E402
from dycon4 import tasks  # noqa: E402

torch.set_num_threads(2)
OUT = Path(__file__).resolve().parent
SEEDS = (1001, 1003, 1005, 1007, 1009, 1011)
N_EP = 6
cap = {}
_amp, _row = magent.Mag1Agent.amplitudes, magent.Mag1Agent.own_row


def amp_hook(self, c_raw, hold, phi, prior, u):
    out = _amp(self, c_raw, hold, phi, prior, u)
    cap.update(hold=hold, prior=prior, u=u, amp=out)
    return out


def row_hook(self, M, amp, claim, valid):
    cap.update(M=M, claim=claim, valid=valid, amp_row=amp)
    return _row(self, M, amp, claim, valid)


magent.Mag1Agent.amplitudes = amp_hook
magent.Mag1Agent.own_row = row_hook


def seed_rows(run_dir):
    ck = run_dir / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    ag = method.agent
    rows = []
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:N_EP]:
            env = DynamicResourceEnv(cfg)
            obs = stack([env.reset(sc)])
            pol = DyConPolicy(ag, cfg.obs.mode, torch.device('cpu'), cfg)
            pol.reset(obs)
            for _ in range(cfg.env.max_steps):
                actions, rec = pol.act(obs, 0.0, cfg.consensus.T_r_end)
                ax = rec['aux']
                M = cap['M'][0]
                pos = M[..., tasks.F_X:tasks.F_Y + 1]
                job = np.asarray(ax['job'])[0]
                amp, claim, prior, u = (cap[k][0] for k in ('amp_row', 'claim', 'prior', 'u'))
                valid = cap['valid'][0]
                free = cap['hold'][0][:, 0]
                for i in range(len(job)):
                    if job[i] < 0 or free[i] < 0.5:
                        continue
                    vm = valid[i].numpy() > 0
                    w = (amp[i] - claim[i]).numpy()
                    d = (pos[i] - pos[i, 0:1]).norm(dim=-1)
                    kap = field.kernel(d, ag.s1, ag.s2).numpy()
                    contrib = w * kap * vm
                    res = [k for k in range(1, 7) if vm[k]]
                    row = (-(field.field_at(pos[i:i+1].unsqueeze(0), pos[i:i+1].unsqueeze(0), amp[i:i+1].unsqueeze(0),
                            claim[i:i+1].unsqueeze(0), valid[i:i+1].unsqueeze(0), ag.s1, ag.s2))[0, 0]).numpy()
                    rows.append(dict(
                        job=int(job[i]), n_res=len(res),
                        amp_home=float(amp[i, 0]), prior_home=float(prior[i, 0]), u_home=float(u[i, 0]),
                        own_home=float(contrib[0]), others_home=float(contrib[1:].sum()),
                        amp_res=float(np.mean([amp[i, k] for k in res])) if res else np.nan,
                        prior_res=float(np.mean([prior[i, k] for k in res])) if res else np.nan,
                        u_res=float(np.mean([u[i, k] for k in res])) if res else np.nan,
                        claim_home=float(claim[i, 0]),
                        claim_res=float(np.mean([claim[i, k] for k in res])) if res else np.nan,
                        claim_max=float(claim[i].max()), amp_max=float((amp[i] * valid[i]).max()),
                        depth_job=int(np.argmax(np.where(vm, w, -1e9))),
                        field_home=float(row[0]), field_best_res=float(max(row[k] for k in res)) if res else np.nan,
                    ))
                obs1, _, _, _ = env.step(actions[0])
                obs = stack([obs1])
    return rows


def main():
    root = Path('results_mag1/tr_A_mag1')
    allr, per = [], {}
    for sd in SEEDS:
        rd = root / 'dycon' / f'seed{sd}'
        r = seed_rows(rd)
        allr += r
        per[sd] = len(r)
        print(sd, len(r), flush=True)
    def m(key, sel):
        v = [x[key] for x in allr if sel(x) and not np.isnan(x[key])]
        return float(np.mean(v)) if v else float('nan')
    home = lambda x: x['job'] == 0
    res = lambda x: 1 <= x['job'] <= 6
    anyr = lambda x: True
    out = dict(n=len(allr), share_job_home=float(np.mean([x['job'] == 0 for x in allr])),
               share_depth_home=float(np.mean([x['depth_job'] == 0 for x in allr])),
               share_depth_res=float(np.mean([1 <= x['depth_job'] <= 6 for x in allr])),
               share_home_with_no_res=float(np.mean([x['n_res'] == 0 for x in allr if x['job'] == 0])))
    for name, sel in (('all', anyr), ('job_home', home), ('job_res', res)):
        out[name] = {k: m(k, sel) for k in ('amp_home', 'prior_home', 'u_home', 'own_home', 'others_home', 'amp_res',
                                            'prior_res', 'u_res', 'claim_home', 'claim_res', 'claim_max', 'amp_max',
                                            'field_home', 'field_best_res', 'n_res')}
    json.dump(out, open(OUT / 'field_check.json', 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
