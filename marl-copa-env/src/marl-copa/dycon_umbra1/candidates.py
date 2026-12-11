"""DyCon_Umbra1 candidate targets, navigator and intercept point (pure torch; docs/UMBRA_IMPLEMENTATION.md 4.1-4.3).

Candidates (``E = 12``, the same indices for every agent, from agent i's own v4 map):

====== ============================== ===================================================== ========
index  candidate                      valid when (agent i's map)                            priced
====== ============================== ===================================================== ========
0      home                           the agent carries a resource                          no
1-6    resource slots                 known, present, and the agent carries nothing         yes
7      invader                        known, present, and an intercept point exists         yes
8-11   scout anchors (ring r_s)       always                                                no
====== ============================== ===================================================== ========

MPE physics: forces ``0 none, 1 -x, 2 +x, 3 -y, 4 +y``; ``dt = 0.1``, damping 0.25, acceleration ``5 x speed``, speed
clipped at ``max_speed = speed``, so the terminal speed is ``v_inf = min(5 speed dt / 0.25, speed) = speed`` per second
(``0.1 speed`` sim units per step).
"""
import math

import torch

from dycon4 import tasks

E = 12
N_SLOT = tasks.N_LM
PRICED = list(range(1, 8))          # candidate index = map slot for 1..7
SCOUT0 = 8
N_FEAT = 16
COLOUR = (-1, 0, 1, 2, 0, 1, 2, -1)
DIRS = torch.tensor([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
DT = 0.1


def v_step(c_raw):
    """Distance per step at terminal speed ``[...]`` (``0.1 * speed``; speed = attribute index 3)."""
    return DT * c_raw[..., 3]


def intercept(own, vstep, inv, home, inv_speed, breach, catch, horizon):
    """Earliest point on the invader's straight path to home that agent i reaches first.

    Args:
        own ``[B,N,2]``, vstep ``[B,N]``, inv / home ``[B,N,2]`` (agent i's map), inv_speed (per step), breach radius,
        catch radius, horizon (steps).

    Returns:
        ``(goal [B,N,2], ok [B,N], t [B,N])``: ``ok`` = such a point exists before the breach within the horizon.
    """
    t = torch.arange(horizon + 1, device=own.device, dtype=own.dtype).view(1, 1, -1)       # [1,1,T]
    to_home = home - inv
    dist = to_home.norm(dim=-1, keepdim=True).clamp_min(1e-6)                              # [B,N,1]
    run = (dist - breach).clamp_min(0)                                                     # path length to the breach
    s = (inv_speed * t).clamp(max=run)                                                     # [B,N,T]
    path = inv.unsqueeze(2) + (to_home / dist).unsqueeze(2) * s.unsqueeze(-1)              # [B,N,T,2]
    reach = (path - own.unsqueeze(2)).norm(dim=-1) <= vstep.unsqueeze(-1) * t + catch      # [B,N,T]
    before = (inv_speed * t) < run                                                         # not yet breached
    good = reach & before
    ok = good.any(-1)
    first = torch.where(good, t.expand_as(good), torch.full_like(t.expand_as(good), 1e9)).argmin(-1)
    goal = torch.gather(path, 2, first.view(*first.shape, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
    return goal, ok, first.to(own.dtype)


def anchors(home, r):
    """4 scout points on the ring of radius ``r`` around home ``[B,N,4,2]`` (0, 90, 180, 270 degrees)."""
    ang = torch.tensor([0.0, 0.5, 1.0, 1.5], device=home.device) * math.pi
    ring = torch.stack([ang.cos(), ang.sin()], -1) * r                                     # [4,2]
    return home.unsqueeze(2) + ring.view(1, 1, 4, 2)


def build(M, own, hold, c_raw, price, alive, prm, cfg_u):
    """Candidate goals, validity and features of every agent.

    Args:
        M ``[B,N,8,5]`` own maps; own ``[B,N,2]``; hold ``[B,N,4]`` (none, r, g, b); c_raw ``[B,N,4]`` (skills, speed);
        price ``[B,N,8]`` per map slot (0 where unpriced); alive ``[B,N]``; prm :class:`dycon4.tasks.MapParams`;
        cfg_u the ``umbra1`` config section.

    Returns:
        dict ``goal [B,N,12,2]``, ``valid [B,N,12]``, ``feat [B,N,12,16]``, ``price [B,N,12]``.
    """
    B, N = own.shape[:2]
    dev = own.device
    free = hold[..., 0]
    info = M[..., tasks.F_INFO]
    pres = (M[..., tasks.F_PRES] > 0).float()
    pos = M[..., tasks.F_X:tasks.F_Y + 1]
    home = pos[..., tasks.HOME, :]
    vs = v_step(c_raw)
    inv_goal, inv_ok, _ = intercept(own, vs, pos[..., tasks.INVADER, :], home, prm.speed, prm.breach,
                                    float(cfg_u.catch_radius), int(cfg_u.intercept_horizon))
    goal = torch.cat([home.unsqueeze(2), pos[..., 1:7, :], inv_goal.unsqueeze(2),
                      anchors(home, float(cfg_u.scout_radius) * (1.0 if prm.mode == 'A' else prm.scout_r / 0.7))], 2)
    valid = torch.zeros(B, N, E, device=dev)
    valid[..., 0] = 1 - free
    valid[..., 1:7] = info[..., 1:7] * pres[..., 1:7] * free.unsqueeze(-1)
    valid[..., 7] = info[..., 7] * pres[..., 7] * inv_ok.float()
    valid[..., SCOUT0:] = 1.0
    valid = valid * alive.unsqueeze(-1)
    # features
    typ = torch.zeros(B, N, E, 4, device=dev)
    typ[..., 0, 0] = 1
    typ[..., 1:7, 1] = 1
    typ[..., 7, 2] = 1
    typ[..., SCOUT0:, 3] = 1
    col = torch.zeros(B, N, E, 4, device=dev)
    col[..., :, 0] = 1
    skill = torch.zeros(B, N, E, device=dev)
    for k in range(1, 7):
        col[..., k, 0] = 0
        col[..., k, 1 + COLOUR[k]] = 1
        skill[..., k] = c_raw[..., COLOUR[k]]
    rel = goal - own.unsqueeze(2)
    dist = rel.norm(dim=-1)
    eta = dist / vs.clamp_min(1e-3).unsqueeze(-1) / 50.0
    age = torch.zeros(B, N, E, device=dev)
    age[..., :8] = M[..., tasks.F_AGE] / prm.age_scale * info
    pr = torch.zeros(B, N, E, device=dev)
    pr[..., 1:8] = price[..., 1:8]
    from dycon_mag1.field import breach_time
    tb = torch.zeros(B, N, E, device=dev)
    tb[..., 7] = breach_time(M, prm) / 50.0
    feat = torch.cat([typ, col, rel, dist.unsqueeze(-1), eta.unsqueeze(-1), skill.unsqueeze(-1), age.unsqueeze(-1),
                      pr.unsqueeze(-1), tb.unsqueeze(-1)], -1) * valid.unsqueeze(-1)
    return dict(goal=goal, valid=valid, feat=feat, price=pr)


def navigate(own, vel, goal, c_raw, r_slow):
    """Force ``[B,N]`` towards ``goal``: desired velocity ``v* = v_inf (g - p) / max(|g - p|, r_slow) *
    min(1, |g - p| / r_slow)``; action ``argmax_a u_a . (v* - v)`` (0 when no force improves it; ties 1 < 2 < 3 < 4)."""
    d = goal - own
    dist = d.norm(dim=-1, keepdim=True)
    v_inf = c_raw[..., 3:4]                                                                 # per second
    vstar = v_inf * d / dist.clamp_min(r_slow) * (dist / r_slow).clamp(max=1.0)
    score = torch.einsum('bnd,ad->bna', vstar - vel, DIRS.to(own.device))                   # [B,N,5]
    score[..., 0] = 0.0
    best = score[..., 1:].argmax(-1) + 1
    return torch.where(score.gather(-1, best.unsqueeze(-1)).squeeze(-1) > 1e-6, best, torch.zeros_like(best))
