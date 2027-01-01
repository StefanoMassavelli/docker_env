"""Task list of DyCon v4.5 and v4.6: fixed slots, features, hand-written values and targets (pure torch, no parameters).

Task k = 0 .. L-2 is landmark k + 1 of the map: 6 resources, then one slot per invader. These tasks are EXCLUSIVE: one
robot each. Every robot also has one PRIVATE option that needs no agreement: bring the carried resource home, or scout its
own point of the guard ring. So many robots may do the same job, and no two robots share a target except home.
"""
import math

import torch

from dycon4 import tasks

N_INVADERS = 3                              # invader slots (training uses one invader; the other slots stay empty)
N_LM = tasks.INVADER + N_INVADERS           # 10 landmarks in the map
N_TASK = N_LM - 1                           # 9 exclusive tasks
STEP = 0.1                                  # sim units per step at speed 1 (MPE dt)
REACH = 0.1                                 # contact distance robot - landmark used for the travel time
WAIT_COST = 0.2                             # mean team reward per robot and step
HORIZON = 32                                # an invader needs at most 1.4 / 0.05 = 28 steps to reach home


def features(M, p, hold, skill, prm):
    """What decides a robot's value for a task, for robots ``j`` seen through the maps ``M``.

    Args:
        M: maps ``[..., L, 5]``.
        p: robot positions ``[..., J, 2]``; hold: ``[..., J, 4]`` one-hot; skill: ``[..., J, 4]`` raw (3 colours, speed).

    Returns:
        dict of ``[..., J, K]`` tensors: ``rel`` (+2), ``dist``, ``age``, ``skill`` (of that colour; 0 for an invader),
        ``valid`` (known, present, and a resource only for a free robot), ``steps`` (travel time; invader: interception),
        ``in_time`` (an invader can be met before it reaches home).
    """
    T = M[..., 1:, :].unsqueeze(-3)                                                  # [..., 1, K, 5]
    x = T[..., tasks.F_X:tasks.F_Y + 1]
    K, R = x.shape[-2], tasks.INVADER - 1                                            # R = 6 resources
    rel = x - p.unsqueeze(-2)
    dist = rel.norm(dim=-1)                                                          # [..., J, K]
    known = (T[..., tasks.F_INFO] * T[..., tasks.F_PRES]).expand_as(dist)
    free = hold[..., :1]
    is_res = (torch.arange(K, device=M.device) < R).float()
    valid = known * torch.where(is_res > 0, free.expand_as(dist), torch.ones_like(dist))
    colour = torch.cat([skill[..., [k % 3 for k in range(R)]], torch.zeros_like(dist[..., R:])], -1)
    speed = (skill[..., 3:4] * STEP * prm.speed / 0.05).clamp_min(1e-3)              # in map units (mode B: p / L)
    unit = prm.speed / 0.05
    steps = ((dist - REACH * unit).clamp_min(0) / speed)
    inv = x[..., R:, :]                                                              # [..., 1, V, 2]
    t = torch.arange(HORIZON + 1, device=M.device, dtype=M.dtype)
    r = inv.norm(dim=-1, keepdim=True)                                               # [..., 1, V, 1]
    r_t = (r - t * prm.speed).clamp_min(0)                                           # radius of the invader after t steps
    path = inv.unsqueeze(-2) * (r_t / r.clamp_min(1e-9)).unsqueeze(-1)               # [..., 1, V, H, 2]
    gap = (path - p.unsqueeze(-2).unsqueeze(-2)).norm(dim=-1)                        # [..., J, V, H]
    meet = (gap <= speed.unsqueeze(-1) * t + REACH * unit) & (r_t > prm.breach)
    in_time = meet.any(-1).float()
    first = torch.where(in_time > 0, meet.float().argmax(-1).to(M.dtype), torch.full_like(in_time, float(HORIZON)))
    steps = torch.cat([steps[..., :R], first], -1)
    return dict(rel=rel, dist=dist, age=(T[..., tasks.F_AGE] / prm.age_scale).expand_as(dist), skill=colour, valid=valid,
                steps=steps, in_time=torch.cat([torch.ones_like(dist[..., :R]), in_time], -1), is_res=is_res)


def hand_values(f, p, hold, skill, prm):
    """Hand-written values (ladder step 7): ``(gain [..., J, K] over the private option, valid)``.

    Resource: 10 x skill + 1. Invader met in time: 8 (+4 for the catch, and the -4 of the breach avoided). Home: 1.
    Each minus :data:`WAIT_COST` per travel step. Scouting: 0.
    """
    R = tasks.INVADER - 1
    pay = torch.cat([10 * f['skill'][..., :R] + 1, torch.full_like(f['skill'][..., R:], 8.0)], -1)
    unit = prm.speed / 0.05
    home_steps = p.norm(dim=-1) / (skill[..., 3] * STEP * unit).clamp_min(1e-3)
    private = (1 - hold[..., 0]) * (1 - WAIT_COST * home_steps)
    return pay - WAIT_COST * f['steps'] - private.unsqueeze(-1), f['valid'] * f['in_time']


def targets(M, own, hold, task, scouts_before, n_scouts, prm):
    """Target of each robot for its task (-1 = private option).

    Args:
        M ``[B, N, L, 5]`` own maps; own ``[B, N, 2]``; hold ``[B, N, 4]``; task ``[B, N]``;
        scouts_before, n_scouts ``[B, N]``: rank and number of the scouts in the robot's plan (ring points, as v4).

    Returns:
        ``(tau [B, N, 5], target [B, N, 2], landmark [B, N])``; tau as :func:`dycon4.tasks.decode_targets`; landmark 0 =
        home, -1 = ring point.
    """
    free = hold[..., 0] > 0.5
    lm = torch.where(task >= 0, task + 1, torch.where(free, torch.full_like(task, -1), torch.zeros_like(task)))
    at = lm.clamp_min(0)
    row = M.gather(2, at.view(*at.shape, 1, 1).expand(-1, -1, 1, tasks.MAP_FIELDS)).squeeze(2)
    pos = row[..., tasks.F_X:tasks.F_Y + 1]
    moving = (lm >= tasks.INVADER).to(M.dtype)
    pos = tasks.advance_invader(pos, moving, prm.speed)                              # an invader: one step ahead
    th = 2 * math.pi * scouts_before / n_scouts.clamp_min(1)
    ring = prm.scout_r * torch.stack([torch.cos(th), torch.sin(th)], -1)
    scout = (lm < 0).unsqueeze(-1)
    target = torch.where(scout, ring, pos)
    age = torch.where(lm > 0, row[..., tasks.F_AGE] / prm.age_scale, torch.zeros_like(row[..., 0]))
    rel = target - own
    tau = torch.cat([rel, rel.norm(dim=-1, keepdim=True), torch.ones_like(age).unsqueeze(-1), age.unsqueeze(-1)], -1)
    return tau, target, lm


def job_of(lm, hold):
    """v4's job name index of a landmark: harvest r/g/b 0-2 (carrying home: the carried colour), 3 intercept, 4 scout."""
    job = torch.where(lm >= tasks.INVADER, torch.full_like(lm, tasks.INTERCEPT), (lm - 1) % 3)
    carried = hold[..., 1:].argmax(-1)
    job = torch.where(lm == 0, carried, job)
    return torch.where(lm < 0, torch.full_like(lm, tasks.SCOUT), job)
