"""Why is the Mag2 field flat? Collects A/R (gate), A_sec, W, D and tau_f over a few S5 episodes."""
import sys, json
sys.argv = [sys.argv[0]] + sys.argv[1:]
import importlib.util
spec = importlib.util.spec_from_file_location('cmp', 'r_evals/mag2_field_20261214/compare.py')
cmp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cmp)
import torch
from dycon_mag2 import agent as magent
S = dict(gate_res=[], gate_home=[], gate_inv=[], A_sec=[], R_sec_c=[], W=[], D=[], pres_res=[], free=[])
inner = magent.Mag2Agent.parts
def hook(self, st, M, u, cov, own, hold, c_raw, T_r):
    p = inner(self, st, M, u, cov, own, hold, c_raw, T_r)
    from dycon_mag2 import field2
    R, R_sec = field2.rule_rewards(c_raw, hold[..., 0]); R = R * p['pres']
    g = torch.where(R > 0, p['A'] / R.clamp_min(1e-9), torch.full_like(R, float('nan')))
    S['gate_res'].append(g[..., 1:7].flatten()); S['gate_home'].append(g[..., 0].flatten())
    S['gate_inv'].append(g[..., 7].flatten()); S['A_sec'].append(p['A_sec'].flatten())
    S['R_sec_c'].append(R_sec.flatten()); S['W'].append(p['W'].flatten()); S['D'].append(p['D'].flatten())
    S['pres_res'].append(p['pres'][..., 1:7].sum(-1).flatten().float()); S['free'].append(p['free'].flatten().float())
    return p
magent.Mag2Agent.parts = hook
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1001
import numpy as np
cfg, ag = cmp.load_agent(cmp.Path('results_mag2/tr_A_mag2/dycon/seed%d' % seed), False)
rows, shots = [], dict(eps=[])
with cmp.isolated_rng(), torch.no_grad():
    for sc in cmp.load_set('S5')[:3]:
        cmp.episode(cfg, ag, sc, rows, shots)
acts = np.bincount([r['a'] for r in rows], minlength=5) / len(rows)
ev = sum(len(e) for ep in shots['eps'] for e in ep)
out = {'seed': seed, 'actions_share': acts.round(3).tolist(), 'reward_events': ev,
       'tau_f': float(torch.nn.functional.softplus(ag.theta_tau)) if hasattr(ag, 'theta_tau') else None}
for k, v in S.items():
    x = torch.cat(v); x = x[~torch.isnan(x)]
    out[k] = dict(n=int(x.numel()), mean=round(float(x.mean()), 4) if x.numel() else None,
                  min=round(float(x.min()), 4) if x.numel() else None, max=round(float(x.max()), 4) if x.numel() else None)
print(json.dumps(out, indent=1))
