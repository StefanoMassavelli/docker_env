"""Magnet3 field health per checkpoint (1 greedy S5 episode): action shares, V spread, gates, presence, W.
Usage (container): RUN=results_mag3/<tag>/dycon/seed1001 python3 -B r_evals/mag3_field_20261217/timeline.py STEP_DIR...
Healthy (plan 2026-12-16): V_spread > 0, every gate >= the floor, no-op share < 0.5."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as c3  # noqa: E402  (installs Mag3 and hooks parts)
from dycon_mag2 import field2  # noqa: E402

S = {}
inner = c3.parts_hook


def hook(self, st, M, u, cov, own, hold, c_raw, T_r):
    p = inner(self, st, M, u, cov, own, hold, c_raw, T_r)
    R, R_sec = field2.rule_rewards(c_raw, hold[..., 0])
    R = R * p['pres_map']
    g = torch.where(R > 0, p['A'] / R.clamp_min(1e-9), torch.full_like(R, float('nan')))
    gs = torch.where(R_sec > 0, p['A_sec'] / R_sec.clamp_min(1e-9), torch.full_like(R_sec, float('nan')))
    for k, v in (('g_res', g[..., 1:7]), ('g_sec', gs), ('W', p['W']), ('p_keep', p['p_keep'][..., 1:7]),
                 ('corr', p['corr']), ('D', p['D'][..., 1:7]), ('known_res', p['pres_map'][..., 1:7].sum(-1).float())):
        S.setdefault(k, []).append(v.flatten())
    return p


c3.m3.Mag3Agent.parts = hook
run = Path(os.environ['RUN'])
sc = c3.cmp.load_set('S5')[0]
for step in sys.argv[1:]:
    S.clear()
    ck = run / 'checkpoints' / step
    cfg = c3.cmp.load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    env = c3.cmp.DynamicResourceEnv(cfg)
    m = c3.cmp.build(cfg, c3.cmp.dims_from_obs(c3.cmp.stack([env.reset()]), cfg), train=False)
    m.load_for_eval(ck)
    ag = m.agent
    rows, shots = [], dict(eps=[])
    with c3.cmp.isolated_rng(), torch.no_grad():
        c3.cmp.episode(cfg, ag, sc, rows, shots)
    out = dict(step=step, act=(np.bincount([r['a'] for r in rows], minlength=5) / len(rows)).round(2).tolist(),
               rew_events=sum(len(e) for e in shots['eps'][0]), V_spread=round(float(np.std([r['V'] for r in rows])), 4))
    for k, v in S.items():
        x = torch.cat(v)
        x = x[~torch.isnan(x)]
        out[k] = round(float(x.mean()), 4) if x.numel() else None
    print(json.dumps(out), flush=True)
