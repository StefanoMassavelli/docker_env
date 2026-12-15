"""Magnet2 learned field: the fixed parts (pure torch; user 2026-12-14, docs in dycon_mag2/README.md).

Everything here is an environment rule or physics, nothing is learned:

* **rule reward** ``R`` of each option for agent i (:func:`rule_rewards`): resource of colour k = 10 c_ik when the agent
  carries nothing (else 0); home = 1 when it carries (else 0: going home is worth nothing when free); invader = 8
  (catch +4 and the breach -4 it prevents); search sector = 10 mean(c_i) when free (else 0);
* **travel time** (:func:`travel_steps`): steps to touch a point, fitted on the exact MPE physics
  (r_evals/field_reality_20261214: mean error 0.67 steps): ``T = a max(0, d - reach) / (0.1 speed) + b``;
* **invader interception** (:func:`intercept`): the invader walks 0.05 per step straight to home; earliest step t at
  which agent i can touch it, before the breach step; infeasible otherwise;
* **look-ahead** (:func:`look_ahead`): exact positions after holding a force for k steps (damping 0.25, the force
  5 speed, |v| clipped to speed, dt 0.1).

Options (16): the 8 map slots (0 home, 1-6 resources of colour (k-1) mod 3, 7 invader) + 8 search sectors of the
resource ring (centres at radius ``sector_r``).
"""
import math

import torch

from dycon4 import tasks

DT, DAMP = 0.1, 0.25
REACH_HOME, REACH_RES, REACH_INV = 0.13, 0.10, 0.08        # agent 0.04 + entity size + 0.01 contact margin
INV_STEP, BREACH = 0.05, 0.12
N_SEC = 8
N_OPT = tasks.N_LM + N_SEC
COLOUR_OF_SLOT = (-1, 0, 1, 2, 0, 1, 2, -1)
DIRS = torch.tensor([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
T_INV = 40                                                  # interception horizon (steps)
BIG = 1e4


def sector_centres(r, device=None):
    """``[8, 2]`` centres of the search sectors at radius ``r``."""
    th = (torch.arange(N_SEC, dtype=torch.float32, device=device) + 0.5) * (2 * math.pi / N_SEC)
    return torch.stack([th.cos(), th.sin()], -1) * r


def travel_steps(d, reach, speed, a=0.999, b=1.37):
    """Steps to touch a point at distance ``d`` (any shape; ``speed`` broadcastable). Continuous in ``d``."""
    free = (d - reach).clamp_min(0.0)
    return a * free / (DT * speed.clamp_min(0.05)) + b * (free / 0.05).clamp(max=1.0)


def rule_rewards(c_raw, free):
    """``(R_ent [B,N,8], R_sec [B,N,8])`` from the skills ``c_raw [B,N,>=3]`` and ``free [B,N]`` (1 = carries nothing)."""
    B, N = free.shape
    R = torch.zeros(B, N, tasks.N_LM, device=free.device)
    for k, col in enumerate(COLOUR_OF_SLOT):
        if col >= 0:
            R[..., k] = 10.0 * c_raw[..., col] * free
    R[..., tasks.HOME] = 1.0 - free
    R[..., tasks.INVADER] = 8.0
    R_sec = (10.0 * c_raw[..., :3].mean(-1) * free).unsqueeze(-1).expand(B, N, N_SEC)
    return R, R_sec


def intercept(X, q0, speed, a=0.999, b=1.37):
    """Earliest catch step ``[B,N,P]`` (``BIG`` if infeasible) for agents at points ``X [B,N,P,2]`` and the invader at
    ``q0 [B,N,2]`` (agent i's map), walking 0.05 per step to home (origin), breach at distance 0.12."""
    d0 = q0.norm(dim=-1, keepdim=True).clamp_min(1e-6)                                  # [B,N,1]
    u = q0 / d0
    t = torch.arange(T_INV + 1, dtype=X.dtype, device=X.device)                         # [T]
    t_b = ((d0 - BREACH).clamp_min(0) / INV_STEP).ceil()                                # [B,N,1]
    path = q0.unsqueeze(2) - u.unsqueeze(2) * (t * INV_STEP).clamp(max=(d0 - BREACH).clamp_min(0)).unsqueeze(-1)
    dist = (X.unsqueeze(3) - path.unsqueeze(2)).norm(dim=-1)                            # [B,N,P,T]
    tt = travel_steps(dist, REACH_INV, speed.view(*speed.shape, 1, 1), a, b)
    ok = (tt <= t) & (t <= t_b.unsqueeze(-1))
    return torch.where(ok, t.expand_as(tt), torch.full_like(tt, BIG)).amin(-1)


def look_ahead(p, v, speed, ks=(1, 3, 6)):
    """Exact positions ``[B,N,5,len(ks),2]`` after holding each force for k steps (from position p, velocity v)."""
    dirs = DIRS.to(p.device)
    s = speed.clamp_min(0.05).view(*speed.shape, 1, 1)                                   # [B,N,1,1]
    pos = p.unsqueeze(2).expand(*p.shape[:2], 5, 2)
    vel = v.unsqueeze(2).expand(*v.shape[:2], 5, 2)
    out = []
    for step in range(1, max(ks) + 1):
        vel = vel * (1 - DAMP) + dirs * (5 * s * DT)
        n = vel.norm(dim=-1, keepdim=True)
        vel = torch.where(n > s, vel / n.clamp_min(1e-9) * s, vel)
        pos = pos + vel * DT
        if step in ks:
            out.append(pos)
    return torch.stack(out, 3)
