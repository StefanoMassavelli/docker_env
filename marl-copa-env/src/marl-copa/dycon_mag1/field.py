"""DyCon_Mag1 potential field, entity features and look-ahead (pure torch; docs/MAGNET_IMPLEMENTATION.md 5.1, 5.4, 5.6).

Shapes: ``B`` environments, ``N`` agents, ``E = 8`` entities (the v4 map slots: 0 home, 1-6 resources of colour
``(k - 1) mod 3``, 7 invader), ``P`` evaluation points, ``A = 5`` actions.

Kernel (fixed, multiquadric): ``kappa(d) = 1/2 [(1 + (d / s1)^2)^(-1/2) + (1 + (d / s2)^2)^(-1/2)]``.
Field of agent i: ``Phi_i(x) = sum_e (claim_ie - a_ie) kappa(|x - p_e|)`` over valid entities, i.e. wells of depth
``a_ie`` (attraction) raised by the others' claim mass ``claim_ie = eta sum_{j != i} rho_ij P_i[j, e]`` (repulsion).
"""
import torch

from dycon4 import tasks
from dycon4.aqmix_comm import LM_TYPE

N_LM = tasks.N_LM
# Actions are forces: 0 none, 1 -x, 2 +x, 3 -y, 4 +y (multiagent/environment.py).
ACTION_DIRS = torch.tensor([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
N_ENT_FEAT = 5 + 4          # type one-hot (home, red, green, blue, invader), available, age, distance, t_breach
COLOUR_OF_SLOT = (-1, 0, 1, 2, 0, 1, 2, -1)


def kernel(d, s1, s2):
    """Multiquadric kernel, decreasing in ``d >= 0``; ``kappa(0) = 1``."""
    return 0.5 * ((1 + (d / s1) ** 2).rsqrt() + (1 + (d / s2) ** 2).rsqrt())


def distance(a, b):
    """``|a - b|`` over the last axis, with a finite gradient at 0."""
    return ((a - b) ** 2).sum(-1).add(1e-12).sqrt()


def field_at(points, ent_pos, amp, claim, valid, s1, s2):
    """``Phi [B, N, P]`` at ``points [B, N, P, 2]`` for entities ``ent_pos [B, N, E, 2]`` (agent i's map).

    ``amp``, ``claim``, ``valid`` ``[B, N, E]``: well depth, claim mass, 1 where the entity enters the field.
    """
    d = distance(points.unsqueeze(3), ent_pos.unsqueeze(2))                       # [B,N,P,E]
    w = ((claim - amp) * valid).unsqueeze(2)                                      # [B,N,1,E]
    return (kernel(d, s1, s2) * w).sum(-1)


def breach_time(M, prm):
    """Steps until the invader in agent i's map reaches the breach radius (0 if unknown / absent) ``[B, N]``."""
    inv = M[..., tasks.INVADER, tasks.F_X:tasks.F_Y + 1]
    home = M[..., tasks.HOME, tasks.F_X:tasks.F_Y + 1]
    known = M[..., tasks.INVADER, tasks.F_INFO] * (M[..., tasks.INVADER, tasks.F_PRES] > 0).float()
    t = ((inv - home).norm(dim=-1) - prm.breach).clamp_min(0) / max(prm.speed, 1e-6)
    return t * known


def entity_features(M, own, prm):
    """``phi [B, N, E, 9]``: type one-hot (5), available (info and present; home always), age / age_scale,
    distance from the agent, the invader's breach time / 50 (invader slot only)."""
    B, N = M.shape[:2]
    typ = LM_TYPE.to(M.device).view(1, 1, N_LM, 5).expand(B, N, -1, -1)
    from dycon5.jobs import slot_present
    avail = slot_present(M)
    age = M[..., tasks.F_AGE] / prm.age_scale * M[..., tasks.F_INFO]
    dist = (M[..., tasks.F_X:tasks.F_Y + 1] - own.unsqueeze(2)).norm(dim=-1) * avail
    tb = torch.zeros_like(avail)
    tb[..., tasks.INVADER] = breach_time(M, prm) / 50.0
    return torch.cat([typ, avail.unsqueeze(-1), age.unsqueeze(-1), dist.unsqueeze(-1), tb.unsqueeze(-1)], -1)


def skip_prior(c_raw, hold, avail):
    """Scripted well depths ``[B, N, E]`` in reward units (design 5.4): a resource of colour k when the agent carries
    nothing ``10 skill_i[k] + 1``; home when it carries ``1``; the invader ``4``; otherwise 0 (masked by ``avail``)."""
    B, N = c_raw.shape[:2]
    free = hold[..., 0]                                                          # carries nothing
    out = torch.zeros(B, N, N_LM, device=c_raw.device)
    for k, col in enumerate(COLOUR_OF_SLOT):
        if col >= 0:
            out[..., k] = (10 * c_raw[..., col] + 1) * free
    out[..., tasks.HOME] = 1 - free
    out[..., tasks.INVADER] = 4.0
    return out * avail


def look_ahead(own, vel, c_raw, t):
    """Points ``[B, N, A, 2]`` reached after ``t`` seconds under each force: ``p + v t + 1/2 a_max t^2 u_a`` with
    ``a_max = 5 * speed`` (the env sets acceleration = 5 x the speed attribute, attribute index 3)."""
    a_max = 5 * c_raw[..., 3:4]                                                  # [B,N,1]
    dirs = ACTION_DIRS.to(own.device).view(1, 1, 5, 2)
    base = own + vel * t                                                         # [B,N,2]
    return base.unsqueeze(2) + 0.5 * (a_max * t * t).unsqueeze(-1) * dirs
