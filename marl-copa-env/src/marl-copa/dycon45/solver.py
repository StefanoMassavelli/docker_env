"""Exact assignment of robots to tasks, batched and deterministic (pure torch, no parameters).

Every exclusive task (a resource or an invader) gets at most one robot, every robot at most one exclusive task. A robot
without one keeps its private option (scout, or home while carrying), which costs nobody anything. The solver maximises
the summed gain over the private options.

Method: dynamic programming over the subsets of robots that already have a task (64 subsets for 6 robots), one task after
the other. Gains are rounded to integers first and every tie is broken by a fixed order (no robot before robot 0 before
robot 1 ...), so the same table gives the same plan on every robot and every device.
"""
import functools

import torch

SCALE = 10 ** 5             # gains are compared with 5 decimals (early in training they are about 0.001)
LIMIT = 10 ** 9             # |gain| bound after scaling; also "impossible"


@functools.lru_cache(maxsize=None)
def _subsets(n, device):
    """``(has [2^n, n] bool: robot i in subset S; without [2^n, n]: index of S minus i)``."""
    s = torch.arange(2 ** n, device=device).unsqueeze(-1)
    bit = 2 ** torch.arange(n, device=device)
    has = (s // bit) % 2 == 1
    return has, torch.where(has, s - bit, s)


@torch.no_grad()
def assign(gain, valid):
    """Best assignment.

    Args:
        gain: ``[..., N, T]`` gain of robot i on task k over its private option.
        valid: ``[..., N, T]`` robot i may take task k.

    Returns:
        ``[..., N]`` long: the task of every robot, -1 = private option.
    """
    lead, (N, T) = gain.shape[:-2], gain.shape[-2:]
    g = gain.reshape(-1, N, T).double().mul(SCALE).round().clamp(-LIMIT, LIMIT).long()
    ok = valid.reshape(-1, N, T) > 0
    P, dev = g.shape[0], g.device
    has, without = _subsets(N, dev)
    S = has.shape[0]
    bad = -(N + T + 1) * LIMIT
    best = torch.full((P, S), bad, device=dev)
    best[:, 0] = 0
    choice = []
    order = torch.arange(N + 1, device=dev)
    for k in range(T):
        take = best[:, without] + g[:, None, :, k]                                   # [P, S, N]
        take = torch.where(has & ok[:, None, :, k], take, torch.full_like(take, bad))
        opts = torch.cat([best.unsqueeze(-1), take], -1).clamp_min(bad)              # [P, S, 1 + N], 0 = nobody
        pick = (opts * (N + 1) - order).argmax(-1)                                   # unique maximum: ties by order
        choice.append(pick)
        best = opts.gather(-1, pick.unsqueeze(-1)).squeeze(-1)
    s = (best * S - torch.arange(S, device=dev)).argmax(-1)                          # [P]
    out = torch.full((P, N), -1, dtype=torch.long, device=dev)
    row = torch.arange(P, device=dev)
    for k in reversed(range(T)):
        i = choice[k][row, s] - 1                                                    # [P], -1 = nobody
        got = i >= 0
        j = i.clamp_min(0)
        out[row, j] = torch.where(got, torch.full_like(j, k), out[row, j])
        s = torch.where(got, without[s, j], s)
    return out.view(*lead, N)
