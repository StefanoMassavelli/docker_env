"""When did the Mag2 field go flat? Gate / W / sector values / action shares per checkpoint (1 S5 episode each).
Usage (container): python3 -B r_evals/mag2_field_20261214/diag/timeline.py SEED STEP_DIR...   ('init' = untrained)"""
import sys, json, importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location('cmp', 'r_evals/mag2_field_20261214/compare.py')
cmp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cmp)
import numpy as np, torch
from dycon_mag2 import agent as magent, field2
S = {}
inner = magent.Mag2Agent.parts
def hook(self, st, M, u, cov, own, hold, c_raw, T_r):
    p = inner(self, st, M, u, cov, own, hold, c_raw, T_r)
    R, R_sec = field2.rule_rewards(c_raw, hold[..., 0]); R = R * p['pres']
    g = torch.where(R > 0, p['A'] / R.clamp_min(1e-9), torch.full_like(R, float('nan')))
    gs = torch.where(R_sec > 0, p['A_sec'] / R_sec.clamp_min(1e-9), torch.full_like(R_sec, float('nan')))
    for k, v in (('g_res', g[..., 1:7]), ('g_home', g[..., 0]), ('g_inv', g[..., 7]), ('g_sec', gs),
                 ('W', p['W']), ('known_res', p['pres'][..., 1:7].sum(-1).float())):
        S.setdefault(k, []).append(v.flatten())
    return p
magent.Mag2Agent.parts = hook
seed = int(sys.argv[1])
import os
run = Path(os.environ.get('RUN', 'results_mag2/tr_A_mag2/dycon/seed%d' % seed))
sc = cmp.load_set('S5')[0]
for step in sys.argv[2:]:
    S.clear()
    if step == 'init':
        cfg, ag = cmp.load_agent(run, True)
    else:
        ck = run / 'checkpoints' / step
        cfg = cmp.load_run_config(ck / 'effective_config.yaml'); cfg.device = 'cpu'
        env = cmp.DynamicResourceEnv(cfg)
        m = cmp.build(cfg, cmp.dims_from_obs(cmp.stack([env.reset()]), cfg), train=False); m.load_for_eval(ck); ag = m.agent
    rows, shots = [], dict(eps=[])
    with cmp.isolated_rng(), torch.no_grad():
        cmp.episode(cfg, ag, sc, rows, shots)
    out = dict(step=step, tau_f=round(float(ag.tau()), 3),
               act=(np.bincount([r['a'] for r in rows], minlength=5) / len(rows)).round(2).tolist(),
               rew_events=sum(len(e) for e in shots['eps'][0]),
               V_spread=round(float(np.std([r['V'] for r in rows])), 4))
    for k, v in S.items():
        x = torch.cat(v); x = x[~torch.isnan(x)]
        out[k] = round(float(x.mean()), 4) if x.numel() else None
    print(json.dumps(out), flush=True)
