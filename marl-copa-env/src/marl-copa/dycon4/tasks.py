"""DyCon v4 job types, the explicit landmark map and the deterministic plan decoding (pure torch, no parameters).

Job types (plan columns, m = 5): interchangeable, i.e. a job names a KIND of work, never one landmark:

    0 harvest red    1 harvest green    2 harvest blue    3 intercept    4 scout

Harvest = go to a resource of that colour, pick it up, bring it home (while carrying, the target is home).
A carrying agent can still be agreed on intercept (mpe84: catching the invader has no ``hold == 0``
condition); carrying only changes the target of a harvest job.

Map memory of agent i, per landmark k = 0..7 (0 home, 1-6 resources, colour (k - 1) mod 3, 7 invader):
``M_i[k] = (info, present, x, y, age)``; positions in sim units (mode A) or p / L (mode B + ego); age in steps.
Several invaders (test sets ``*_inv2`` / ``*_inv3``): an agent that reads the map as tokens may hold one slot per invader
(7, 8, 9; ``all_invaders``); v4 to v4.4 have a fixed-size input and keep one slot, the nearest invader in view.

The plan is decoded into ONE target by a deterministic rule; positions are never averaged.
"""
import math

import torch

N_LM = 8
HOME, INVADER = 0, 7
F_INFO, F_PRES, F_X, F_Y, F_AGE = range(5)
MAP_FIELDS = 5

JOBS = ('harvest_red', 'harvest_green', 'harvest_blue', 'intercept', 'scout')
N_JOBS = len(JOBS)
INTERCEPT, SCOUT = 3, 4
HARVEST_LM = ((1, 4), (2, 5), (3, 6))         # landmarks of colour 0 (red), 1 (green), 2 (blue)

N_HOLD = 4                                      # held colour one-hot: none, red, green, blue
D_PSI = 2 + N_HOLD + N_LM * MAP_FIELDS          # 46: [own position; held colour; map]
N_FEAT = 12                                     # proposal features per (row j, job t)
TAU_DIM = 5                                     # target features read by the Q-head
BIG = 1e6


class MapParams:
    """Map / decoding constants in the frame of the observation mode (``v4`` section of the config).

    Mode A: sim units. Mode B (+ ego): every length divided by L (the tokens carry p / L).
    """
    def __init__(self, mode, L, rho_o, v4):
        """``L``, ``rho_o`` in sim units (:func:`dycon.config.derived`); ``v4`` = ``cfg.v4``."""
        s = 1.0 if mode == 'A' else 1.0 / float(L)
        self.mode = mode
        self.age_scale = float(v4.age_scale)
        self.speed = float(v4.invader_speed) * s
        self.breach = float(v4.breach_radius) * s
        self.view = (float(rho_o) - float(v4.view_margin)) if mode == 'A' else None   # seen-empty: mode A only
        self.scout_r = float(v4.scout_radius) * s
        self.ttl_absent = float(v4.ttl_absent)
        self.ttl_present = [BIG] + [float(v4.ttl_resource)] * 6 + [float(v4.ttl_invader)]   # home never expires

    @classmethod
    def from_cfg(cls, cfg):
        """Constants of a v4 configuration."""
        from dycon.config import derived
        geo = derived(cfg)
        return cls(cfg.obs.mode, geo.L, geo.rho_o, cfg.v4)


# ----------------------------------------------------------------------------- local inputs
def local_inputs(obs, mode, alive, all_invaders=False):
    """Agent i's own position, held colour, home position and landmark sightings (local keys only).

    ``all_invaders``: one entry per invader (``8`` below becomes ``7 + n_invaders``) instead of the nearest seen one.

    Returns:
        dict ``own [B,N,2]``, ``hold [B,N,4]``, ``home [B,N,2]``, ``seen [B,N,8]``, ``pos [B,N,8,2]``,
        ``age [B,N,8]`` (age of the sighting: 0 in mode A, the track age in mode B).
    """
    a1 = alive.unsqueeze(-1)
    if mode == 'A':
        o = obs['o']
        N = o.shape[1]
        own, hold = o[..., 2:4], o[..., 4:8]
        seen = obs['m'][:, :, N:] * a1
        pos = obs['e'][:, None, :, :2].expand(-1, N, -1, -1)
        age = torch.zeros_like(seen)
        home = obs['e'][:, None, HOME, :2].expand(-1, N, -1)
    else:
        sf = obs['ob_self']
        N = sf.shape[1]
        own, hold, home = sf[..., 12:14], sf[..., 2:6], sf[..., 16:18]
        seen = obs['ob_mask'][:, :, N:] * a1
        tok = obs['ob_tok'][:, :, N:]
        pos, age = tok[..., :2], tok[..., -1] * seen
    if seen.shape[-1] > N_LM and not all_invaders:      # one invader slot: the nearest invader in view
        d = (pos[:, :, INVADER:] - own.unsqueeze(-2)).norm(dim=-1)                      # [B,N,k]
        k = INVADER + torch.where(seen[..., INVADER:] > 0, d, torch.full_like(d, BIG)).argmin(-1, keepdim=True)
        seen = torch.cat([seen[..., :INVADER], seen.gather(2, k)], -1)
        age = torch.cat([age[..., :INVADER], age.gather(2, k)], -1)
        pos = torch.cat([pos[:, :, :INVADER], pos.gather(2, k.unsqueeze(-1).expand(-1, -1, 1, 2))], 2)
    return dict(own=own * a1, hold=hold * a1, home=home * a1, seen=seen, pos=pos * seen.unsqueeze(-1), age=age)


# ----------------------------------------------------------------------------- map operations
def init_map(B, N, device, n_lm=N_LM):
    """Empty map ``[B, N, 8, 5]`` (home is written by the first :func:`observe`)."""
    return torch.zeros(B, N, n_lm, MAP_FIELDS, device=device)


def fit_map(M, n_lm):
    """``M`` with empty invader slots added up to ``n_lm`` landmarks (the first step of an episode with more invaders)."""
    if M.shape[2] >= n_lm:
        return M
    return torch.cat([M, M.new_zeros(*M.shape[:2], n_lm - M.shape[2], MAP_FIELDS)], 2)


def _ttl(prm, pres, device):
    """Validity limit per entry: ttl of a present landmark of that kind, or the absent ttl."""
    present = torch.tensor(prm.ttl_present + prm.ttl_present[-1:] * (pres.shape[-1] - N_LM), device=device)
    return torch.where(pres > 0, present, torch.full_like(present, prm.ttl_absent))


def advance_invader(pos, steps, speed):
    """Move positions ``[..., 2]`` ``steps * speed`` straight towards home (origin), never past it."""
    norm = pos.norm(dim=-1, keepdim=True)
    move = torch.minimum(norm, steps.unsqueeze(-1) * speed)
    return pos - move * pos / norm.clamp_min(1e-9)


def observe(M, inp, prm, alive):
    """One step of agent i's own map update (before any message): age, predict, expire, sight, seen-empty.

    Args:
        M: Map of the previous step ``[B, N, 8, 5]``.
        inp: :func:`local_inputs`.
        prm: :class:`MapParams`.
        alive: [B, N].
    """
    info, pres = M[..., F_INFO], M[..., F_PRES]
    pos, age = M[..., F_X:F_Y + 1], (M[..., F_AGE] + 1) * info
    # 1. Every invader moves straight home: predicted one step; marked absent at the breach radius.
    moving = info[..., INVADER:] * pres[..., INVADER:]
    p_inv = advance_invader(pos[..., INVADER:, :], moving, prm.speed)
    breach = moving * (p_inv.norm(dim=-1) <= prm.breach).float()
    pos = torch.cat([pos[..., :INVADER, :], p_inv], -2)
    pres = torch.cat([pres[..., :INVADER], pres[..., INVADER:] * (1 - breach)], -1)
    # 2. Expiry.
    info = info * (age <= _ttl(prm, pres, M.device)).float()
    # 3. Own sighting (fresher than what is remembered).
    seen = inp['seen']
    fresher = seen * torch.maximum(1 - info, (inp['age'] <= age).float())
    info = torch.maximum(info, fresher)
    pres = torch.where(fresher > 0, torch.ones_like(pres), pres)
    pos = torch.where(fresher.unsqueeze(-1) > 0, inp['pos'], pos)
    age = torch.where(fresher > 0, inp['age'], age)
    # 4. Seen-empty (mode A): remembered within the view radius but not seen -> gone (fresh "absent" fact).
    if prm.view is not None:
        near = ((pos - inp['own'].unsqueeze(-2)).norm(dim=-1) <= prm.view).float()
        empty = info * pres * (1 - seen) * near
        empty = torch.cat([torch.zeros_like(empty[..., :1]), empty[..., 1:]], -1)     # never home
        pres = pres * (1 - empty)
        age = age * (1 - empty)
    # 5. Home: fixed and always known.
    k0 = torch.zeros(M.shape[2], device=M.device)
    k0[HOME] = 1
    info = torch.maximum(info, k0)
    pres = torch.maximum(pres, k0)
    pos = torch.where(k0.view(1, 1, -1, 1) > 0, inp['home'].unsqueeze(-2), pos)
    age = age * (1 - k0)
    return pack(info, pres, pos, age, alive)


def pack(info, pres, pos, age, alive):
    """Map tensor from its fields; unknown entries are all zero, inactive agents hold nothing."""
    out = torch.cat([info.unsqueeze(-1), (pres * info).unsqueeze(-1), pos * info.unsqueeze(-1),
                     (age * info).unsqueeze(-1)], -1)
    return out * alive.view(*alive.shape, 1, 1)


def psi_from_map(own, hold, M, prm):
    """Explicit psi ``[B, N, 46]``: own position, held colour one-hot, map (age / age_scale)."""
    scaled = torch.cat([M[..., :F_AGE], M[..., F_AGE:] / prm.age_scale], -1)
    return torch.cat([own, hold, scaled.flatten(-2)], -1)


def map_from_psi(psi, prm):
    """Map ``[..., 8, 5]`` carried in psi (ages back in steps)."""
    m = psi[..., 2 + N_HOLD:].unflatten(-1, (-1, MAP_FIELDS))
    return torch.cat([m[..., :F_AGE], m[..., F_AGE:] * prm.age_scale], -1)


def merge(M, psi_in, direct, delay, prm, alive):
    """Adopt, per landmark, the freshest entry received directly in this round (freshest wins).

    A sender's entry is ``delay`` steps older when it arrives (its invader prediction is advanced by
    ``delay`` steps). Home is never merged (fixed).

    Args:
        M: Receiver maps ``[B, i, 8, 5]``.
        psi_in: Senders' psi as received ``[B, l, 46]``.
        direct: ``[B, i, l]`` 1 where the message of l reached i in this round.
        delay: ``[B]`` message delay (steps).
    """
    Ml = map_from_psi(psi_in, prm)                                                    # [B,l,8,5]
    d = delay.to(M.dtype).view(-1, 1, 1)
    l_age = Ml[..., F_AGE] + d                                                       # [B,l,8]
    valid = direct.unsqueeze(-1) * Ml[..., F_INFO].unsqueeze(1)                      # [B,i,l,8]
    cand = torch.where(valid > 0, l_age.unsqueeze(1).expand_as(valid), torch.full_like(valid, BIG))
    best_age, idx = cand.min(2)                                                      # [B,i,8]
    src = Ml.unsqueeze(1).expand(-1, M.shape[1], -1, -1, -1)                         # [B,i,l,8,5]
    best = torch.gather(src, 2, idx.view(*idx.shape[:2], 1, -1, 1).expand(-1, -1, 1, -1, MAP_FIELDS)).squeeze(2)
    inv = best[..., INVADER:, F_X:F_Y + 1]
    inv = advance_invader(inv, best[..., INVADER:, F_PRES] * d, prm.speed)
    best_pos = torch.cat([best[..., :INVADER, F_X:F_Y + 1], inv], -2)
    own_age = torch.where(M[..., F_INFO] > 0, M[..., F_AGE], torch.full_like(best_age, BIG))
    take = (best_age < own_age).float()
    take = torch.cat([torch.zeros_like(take[..., :1]), take[..., 1:]], -1)           # never home
    t1 = take.unsqueeze(-1)
    info = torch.maximum(M[..., F_INFO], take)
    pres = take * best[..., F_PRES] + (1 - take) * M[..., F_PRES]
    pos = t1 * best_pos + (1 - t1) * M[..., F_X:F_Y + 1]
    age = take * best_age + (1 - take) * M[..., F_AGE]
    return pack(info, pres, pos, age, alive)


# ----------------------------------------------------------------------------- plan inputs
def _avail(M):
    """``[..., 8]`` 1 where the landmark is known and present."""
    return M[..., F_INFO] * M[..., F_PRES]


def availability(M, cpsi):
    """``a [B, i, j, 5]``: jobs agent i may assign to row j (masked softmax).

    harvest t: a present resource of colour t is in i's map, or j carries colour t (it must deliver);
    intercept: the invader is in i's map as present (also while j carries); scout: always.
    """
    av = _avail(M)                                                                   # [B,i,8]
    hold_j = cpsi[..., 2:2 + N_HOLD]                                                 # [B,i,j,4]
    jobs = []
    for t, (k1, k2) in enumerate(HARVEST_LM):
        known = torch.maximum(av[..., k1], av[..., k2]).unsqueeze(-1)                # [B,i,1]
        jobs.append(torch.maximum(known.expand_as(hold_j[..., 0]), hold_j[..., 1 + t]))
    jobs.append(av[..., INVADER].unsqueeze(-1).expand_as(hold_j[..., 0]))
    jobs.append(torch.ones_like(hold_j[..., 0]))
    return torch.stack(jobs, -1)


def proposal_features(M, cpsi, cc, prm):
    """``f [B, i, j, 5, 12]``: what agent i knows about job t for row j (its map, j's cached psi and c).

    Per job: [count of present instances (/2), distance from p_j to the nearest one, its age / A,
    job one-hot (5), j's matching characteristic (colour skill; speed for intercept / scout), j carrying,
    j carrying colour t, any information]. Scout: distance of p_j to the guard ring and the fraction of
    landmarks i knows nothing about.
    """
    p_j = cpsi[..., :2]                                                              # [B,i,j,2]
    hold_j = cpsi[..., 2:2 + N_HOLD]
    x = M[..., F_X:F_Y + 1]                                                          # [B,i,8,2]
    dist = (x.unsqueeze(2) - p_j.unsqueeze(3)).norm(dim=-1)                          # [B,i,j,8]
    av = _avail(M).unsqueeze(2).expand_as(dist)
    info = M[..., F_INFO].unsqueeze(2).expand_as(dist)
    age = (M[..., F_AGE] / prm.age_scale).unsqueeze(2).expand_as(dist)
    carry = 1 - hold_j[..., 0]
    eye = torch.eye(N_JOBS, device=M.device)
    zero = torch.zeros_like(carry)
    rows = []
    for t, ks in enumerate(HARVEST_LM):
        ks = list(ks)
        a = av[..., ks]                                                              # [B,i,j,2]
        dm = torch.where(a > 0, dist[..., ks], torch.full_like(a, BIG))
        dmin, arg = dm.min(-1)
        has = (a.sum(-1) > 0).float()
        a_age = torch.gather(age[..., ks], -1, arg.unsqueeze(-1)).squeeze(-1)
        rows.append([a.sum(-1) / 2, dmin * has, a_age * has, cc[..., t], carry, hold_j[..., 1 + t],
                     info[..., ks].amax(-1)])
    a7 = av[..., INVADER]
    rows.append([a7, dist[..., INVADER] * a7, age[..., INVADER] * a7, cc[..., 3], carry, zero, info[..., INVADER]])
    unknown = 1 - info[..., 1:].mean(-1)
    rows.append([zero, (p_j.norm(dim=-1) - prm.scout_r).abs(), unknown, cc[..., 3], carry, zero, torch.ones_like(carry)])
    feats = []
    for t, (cnt, d, ag, ch, ca, match, inf) in enumerate(rows):
        onehot = eye[t].expand(*cnt.shape, N_JOBS)
        feats.append(torch.cat([torch.stack([cnt, d, ag], -1), onehot, torch.stack([ch, ca, match, inf], -1)], -1))
    return torch.stack(feats, -2)                                                    # [B,i,j,5,12]


# ----------------------------------------------------------------------------- plan decoding
def decode_targets(P, known, hc, cpsi, M, inp, prm, own_job=None):
    """Turn agent i's copy of the agreed plan into ONE target (deterministic; no averaging of positions).

    * agreed jobs ``a_ij = argmax_t P_i[j, t]`` for the rows i holds with a cached (position, held colour);
    * harvest t: carrying -> home; else the not-carrying agents agreed on t are matched to the present
      resources of colour t in i's map by greedy nearest pairs (shortest first, ties by id); an agent left
      without a match takes its nearest one;
    * intercept: the invader position predicted one step ahead (also while carrying);
    * scout: the scouts i knows of, ordered by id, guard evenly spaced points on the ring of radius r_s.

    ``own_job`` [B, N] (optional, v4.2): replaces agent i's own agreed job (job exploration, candidate targets);
    i then also counts as agreed on that job in its own matching.

    Returns:
        ``(tau [B, N, 5], target [B, N, 2], own_job [B, N])`` with
        ``tau = [target - p_i (2), |target - p_i|, target known, target age / A]``.
    """
    B, N = P.shape[:2]
    dev = P.device
    idx = torch.arange(N, device=dev)
    jobs = P.argmax(-1)                                                              # [B,i,j]
    if own_job is not None:                                                          # explored / candidate own job
        jobs = jobs.clone()
        jobs[:, idx, idx] = own_job
    valid = known * hc                                                               # [B,i,j]
    own_job = jobs[:, idx, idx]                                                      # [B,i]
    own, hold = inp['own'], inp['hold']
    p_j, hold_j = cpsi[..., :2], cpsi[..., 2:2 + N_HOLD]
    carrying = 1 - hold[..., 0]
    av = _avail(M)                                                                   # [B,i,8]
    x = M[..., F_X:F_Y + 1]
    age = M[..., F_AGE]
    # --- harvest: greedy matching for the own colour (rows of other jobs are excluded).
    colour = own_job.clamp(max=2)                                                    # [B,i]
    lm = torch.tensor(HARVEST_LM, device=dev)[colour]                                # [B,i,2]
    inst_x = torch.gather(x, 2, lm.unsqueeze(-1).expand(-1, -1, -1, 2))              # [B,i,2,2]
    inst_av = torch.gather(av, 2, lm)                                                # [B,i,2]
    inst_age = torch.gather(age, 2, lm)
    comp = valid * (jobs == colour.unsqueeze(-1)).float() * hold_j[..., 0]           # [B,i,j]
    d = (p_j.unsqueeze(3) - inst_x.unsqueeze(2)).norm(dim=-1)                        # [B,i,j,2]
    ok = comp.unsqueeze(-1) * inst_av.unsqueeze(2)
    d = torch.where(ok > 0, d, torch.full_like(d, BIG))
    flat = d.flatten(-2)                                                             # [B,i,j*2] (j-major: ties by id)
    v1, a1 = flat.min(-1)
    j1, k1 = a1 // 2, a1 % 2
    used = (idx.view(1, 1, N, 1) == j1.view(B, N, 1, 1)) | (torch.arange(2, device=dev).view(1, 1, 1, 2) == k1.view(B, N, 1, 1))
    v2, a2 = torch.where(used, torch.full_like(d, BIG), d).flatten(-2).min(-1)
    j2, k2 = a2 // 2, a2 % 2
    me = idx.view(1, N)
    m1 = (v1 < BIG / 2) & (j1 == me)
    m2 = (v2 < BIG / 2) & (j2 == me)
    d_own = torch.where(inst_av > 0, (inst_x - own.unsqueeze(-2)).norm(dim=-1), torch.full_like(inst_av, BIG))
    k_near = d_own.argmin(-1)
    k_sel = torch.where(m1, k1, torch.where(m2, k2, k_near))                         # [B,i]
    h_has = torch.gather(inst_av, 2, k_sel.unsqueeze(-1)).squeeze(-1)
    h_pos = torch.gather(inst_x, 2, k_sel.view(B, N, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
    h_age = torch.gather(inst_age, 2, k_sel.unsqueeze(-1)).squeeze(-1)
    home = x[..., HOME, :]
    c1 = carrying.unsqueeze(-1)
    h_pos = c1 * home + (1 - c1) * h_pos
    h_has = torch.maximum(carrying, h_has)
    h_age = (1 - carrying) * h_age
    # --- intercept: predicted one step ahead.
    i_has = av[..., INVADER]
    i_pos = advance_invader(x[..., INVADER, :], i_has, prm.speed)
    i_age = age[..., INVADER]
    # --- scout: rank among the scouts i knows of.
    scouts = valid * (jobs == SCOUT).float()                                         # [B,i,j]
    lower = (idx.view(1, N) < idx.view(N, 1)).float()                                # [i,j] j < i
    rank = (scouts * lower.unsqueeze(0)).sum(-1)
    n_sc = scouts.sum(-1).clamp_min(1)
    theta = 2 * math.pi * rank / n_sc
    s_pos = prm.scout_r * torch.stack([torch.cos(theta), torch.sin(theta)], -1)
    # --- select by the own job.
    is_h = (own_job < INTERCEPT).float()
    is_i = (own_job == INTERCEPT).float()
    is_s = (own_job == SCOUT).float()
    has = is_h * h_has + is_i * i_has + is_s
    target = (is_h.unsqueeze(-1) * h_pos + is_i.unsqueeze(-1) * i_pos + is_s.unsqueeze(-1) * s_pos) * has.unsqueeze(-1)
    t_age = (is_h * h_age + is_i * i_age) * has
    rel = (target - own) * has.unsqueeze(-1)
    tau = torch.cat([rel, rel.norm(dim=-1, keepdim=True), has.unsqueeze(-1), (t_age / prm.age_scale).unsqueeze(-1)], -1)
    return tau, target, own_job


def candidate_taus(P, known, hc, cpsi, M, inp, prm):
    """``tau_t [B, N, 5 jobs, 5]``: the target features agent i would get for each own job t (v4.2 job loss).

    Each candidate is decoded on its own with :func:`decode_targets` (own job forced to t); nothing is averaged.
    """
    B, N = P.shape[:2]
    out = []
    for t in range(N_JOBS):
        forced = torch.full((B, N), t, dtype=torch.long, device=P.device)
        out.append(decode_targets(P, known, hc, cpsi, M, inp, prm, own_job=forced)[0])
    return torch.stack(out, 2)


# ----------------------------------------------------------------------------- job exploration (v4.2)
HASH_MOD = 1 << 24          # seeds stay below 2^24: exact in the float32 replay storage


def _mix(x):
    """32-bit integer hash (int64 arithmetic, exact on CPU and GPU)."""
    m = 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & m
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & m
    return x ^ (x >> 16)


def hash_uniform(seed, salt):
    """Uniform numbers in (0, 1) from the carried seed ``[B, N]`` (float, integer-valued) and an integer salt."""
    x = _mix(seed.long() * 8 + salt) & (HASH_MOD - 1)
    return (x.double() + 0.5).div(HASH_MOD).to(torch.float32)


def next_seed(seed):
    """The seed of the next step (deterministic, so the learner re-draws the same noise from the stored state)."""
    return (_mix(seed.long() * 8 + 7) & (HASH_MOD - 1)).to(seed.dtype)


def explore_jobs(avail_own, greedy, seed, eps):
    """Own job with exploration: with probability ``eps`` a job drawn **uniformly among the available ones**, else ``greedy``.

    Uniform, not from the plan row: a saturated row (e.g. all "scout") would otherwise only ever sample itself
    (first v4.2 pilot, 2026-11-26).

    Args:
        avail_own: Availability of the own row ``[B, N, 5]``.
        greedy: Argmax job ``[B, N]``.
        seed: Carried seed ``[B, N]``; eps: exploration probability ``[B, N]``.
    """
    explore = hash_uniform(seed, 0) < eps
    u = torch.stack([hash_uniform(seed, 1 + t) for t in range(N_JOBS)], -1)
    pick = torch.where(avail_own > 0, u, torch.full_like(u, -1.0)).argmax(-1)
    return torch.where(explore, pick, greedy)
