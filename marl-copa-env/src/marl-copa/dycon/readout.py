"""Read-only readouts of what the agents are doing: colour target and behavioural role.

DyCon keeps m = 3 *latent* roles (meant as collect / defend / deliver) and
leaves the colour of the resource an agent goes for implicit in its Q-head.
This module makes both observable **without changing the policy, the reward,
M1 or the consensus**. Everything here is computed from positions only (numpy)
and is used for logging, diagnostics and rendering.

Colour indices: ``RED, GREEN, BLUE = 0, 1, 2`` and ``NONE = 3`` (the 4 classes of
the learned target head, :class:`dycon.modules.losses.TargetHead`).

Behavioural readout (rule-based, no learning; flagged constants in config ``readout:``)
---------------------------------------------------------------------------------
* **committed colour** of agent i: among the *free* resources (alive landmarks
  1-6) within the observation radius rho_o of i, keep those towards which i is
  heading - cosine between its velocity and the direction to the resource
  > ``cos_min`` (0.5) - and return the colour of the closest one; ``NONE``
  if there is none, if i is not moving, or if i already holds a resource
  (then it is delivering). It is the ground truth the target head is checked
  against.
* **behavioural role**: ``DELIVER`` if i holds a resource; ``DEFEND`` if the
  invader is alive and i heads towards it (cosine > ``cos_min``, any distance);
  ``COLLECT`` if i has a committed colour; ``IDLE`` otherwise.

Target-head training label (training time only, privileged like the reward)
--------------------------------------------------------------------------
For the window start t and the next W = 4 steps: ``NONE`` if i holds a resource
at t, catches the invader in t+1..t+W, or its behavioural role at t is DEFEND;
otherwise the colour i collects first in t+1..t+W; otherwise the colour whose
nearest free resource gets closest to i over t+1..t+W (flagged rule
``readout.label_rule: min_distance``).

Naming the latent roles
-----------------------
The latent roles have no fixed meaning: role 0 is not "collect" by
construction. :func:`name_roles` matches latent roles to behavioural roles
with the permutation that maximises the agreement (Hungarian matching on the
3 x 3 confusion matrix, brute force over the 3! permutations) and reports its
purity (share of matched agent-steps). This is a post-hoc *description*.

Limits: the readouts explain the behaviour, they do not cause it. The colour is
not part of the consensus (P agrees only on collect / defend / deliver), so two
collectors can chase the same colour; :func:`colour_conflicts` counts it.
"""
import itertools

import numpy as np

RED, GREEN, BLUE, NONE = 0, 1, 2, 3
COLOUR_NAMES = ('red', 'green', 'blue', 'none')
COLOUR_RGB = ((230, 40, 40), (40, 190, 60), (50, 90, 235), (150, 150, 150))
COLLECT, DEFEND, DELIVER, IDLE = 0, 1, 2, 3
ROLE_NAMES = ('collect', 'defend', 'deliver')
INVADER = 7                 # landmark index of the invader in mpe84
RESOURCES = slice(1, 7)     # landmarks 1..6 are the resources


def _unit(v):
    """Rows of ``v`` normalised to unit length (zero rows stay zero)."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-8, v / np.maximum(n, 1e-8), 0.0)


def resource_colours(e):
    """Colour index (0-2) of each landmark row of ``e`` (``-1`` for home / invader).

    ``e [L, 7]`` = position (2) + one-hot type [home, red, green, blue, invader].
    """
    t = np.asarray(e)[:, 2:7].argmax(-1)
    return np.where((t >= 1) & (t <= 3), t - 1, -1)


def nearest_colour_distance(pos, e, lm_alive):
    """Distance from every agent to the nearest free resource of each colour: [N, 3] (inf if none)."""
    pos, e = np.asarray(pos, dtype=float), np.asarray(e, dtype=float)
    col = resource_colours(e)
    d = np.linalg.norm(pos[:, None, :] - e[None, :, :2], axis=-1)              # [N, L]
    out = np.full((pos.shape[0], 3), np.inf)
    for c in range(3):
        sel = (col == c) & (np.asarray(lm_alive) > 0)
        if sel.any():
            out[:, c] = d[:, sel].min(-1)
    return out


def committed_colour(pos, vel, alive, hold, e, lm_alive, radius, cos_min=0.5):
    """Behavioural colour readout of every agent (see module docstring).

    Args:
        pos, vel: [N, 2] agent positions / velocities.
        alive, hold: [N] activity and held colour (0 = nothing, 1-3 = colour).
        e: [L, 7] landmark rows; lm_alive: [L] landmark activity.
        radius: Visibility radius (rho_o).
        cos_min: Heading threshold.

    Returns:
        ``(colour [N] in 0..3, target [N] landmark index or -1)``.
    """
    pos, vel, e = np.asarray(pos, float), np.asarray(vel, float), np.asarray(e, float)
    N = pos.shape[0]
    col = resource_colours(e)
    free = (col >= 0) & (np.asarray(lm_alive) > 0)
    delta = e[None, :, :2] - pos[:, None, :]                                    # [N, L, 2]
    dist = np.linalg.norm(delta, axis=-1)
    cos = (_unit(delta) * _unit(vel)[:, None, :]).sum(-1)
    moving = np.linalg.norm(vel, axis=-1) > 1e-6
    ok = free[None] & (dist <= radius) & (cos > cos_min) & moving[:, None]
    ok &= ((np.asarray(alive) > 0) & (np.asarray(hold) == 0))[:, None]
    colour = np.full(N, NONE, dtype=np.int64)
    target = np.full(N, -1, dtype=np.int64)
    for i in range(N):
        if ok[i].any():
            j = int(np.where(ok[i], dist[i], np.inf).argmin())
            colour[i], target[i] = col[j], j
    return colour, target


def behaviour_role(pos, vel, alive, hold, e, lm_alive, colour, cos_min=0.5):
    """Behavioural role of every agent: COLLECT / DEFEND / DELIVER / IDLE ([N]; -1 if inactive)."""
    pos, vel, e = np.asarray(pos, float), np.asarray(vel, float), np.asarray(e, float)
    role = np.full(pos.shape[0], IDLE, dtype=np.int64)
    if np.asarray(lm_alive)[INVADER] > 0:
        cos = (_unit(e[INVADER, :2][None] - pos) * _unit(vel)).sum(-1)
        role[cos > cos_min] = DEFEND
    role[np.asarray(colour) != NONE] = COLLECT
    role[np.asarray(hold) > 0] = DELIVER
    role[np.asarray(alive) <= 0] = -1
    return role


def readout(obs, radius, cos_min=0.5):
    """Both behavioural readouts of one environment from its observation dict.

    ``obs`` must hold ``pos vel alive hold e lm_alive`` (numpy, one environment).

    Returns:
        Dict ``colour [N], target [N], role [N]``.
    """
    colour, target = committed_colour(obs['pos'], obs['vel'], obs['alive'], obs['hold'], obs['e'],
                                      obs['lm_alive'], radius, cos_min)
    role = behaviour_role(obs['pos'], obs['vel'], obs['alive'], obs['hold'], obs['e'], obs['lm_alive'],
                          colour, cos_min)
    return dict(colour=colour, target=target, role=role)


def readout_batch(obs, radius, cos_min=0.5):
    """:func:`readout` of B environments at once (same values as calling it per environment).

    ``obs`` holds ``pos vel [B,N,2], alive hold [B,N], e [B,L,7], lm_alive [B,L]``.

    Returns:
        Dict ``colour, target, role`` of shape [B, N].
    """
    pos, vel, e = (np.asarray(obs[k], float) for k in ('pos', 'vel', 'e'))
    alive, hold, lm = np.asarray(obs['alive']), np.asarray(obs['hold']), np.asarray(obs['lm_alive'])
    t = e[..., 2:7].argmax(-1)
    col = np.where((t >= 1) & (t <= 3), t - 1, -1)                                # [B, L]
    free = (col >= 0) & (lm > 0)
    delta = e[:, None, :, :2] - pos[:, :, None, :]                                # [B, N, L, 2]
    dist = np.linalg.norm(delta, axis=-1)
    uv = _unit(vel)
    cos = (_unit(delta) * uv[:, :, None, :]).sum(-1)
    moving = np.linalg.norm(vel, axis=-1) > 1e-6
    ok = free[:, None] & (dist <= radius) & (cos > cos_min) & moving[..., None]
    ok &= ((alive > 0) & (hold == 0))[..., None]
    j = np.where(ok, dist, np.inf).argmin(-1)                                     # [B, N]
    has = ok.any(-1)
    colour = np.where(has, np.take_along_axis(col, j, 1), NONE).astype(np.int64)
    target = np.where(has, j, -1).astype(np.int64)
    role = np.full(alive.shape, IDLE, dtype=np.int64)
    inv = e[:, INVADER, :2]                                                       # [B, 2]
    cos_inv = (_unit(inv[:, None] - pos) * uv).sum(-1)
    role[(lm[:, INVADER] > 0)[:, None] & (cos_inv > cos_min)] = DEFEND
    role[colour != NONE] = COLLECT
    role[hold > 0] = DELIVER
    role[alive <= 0] = -1
    return dict(colour=colour, target=target, role=role)


def target_label(steps, radius, cos_min=0.5):
    """Training label of the target head for the first step of a window.

    Args:
        steps: List of W + 1 per-step dicts of one environment (keys of
            :func:`readout` plus ``at [N]``, the task event of the step:
            1-3 collected colour, 4 caught invader, 0 delivered, -1 nothing).

    Returns:
        [N] int64 labels in 0..3 (``NONE`` also for inactive agents).
    """
    first = steps[0]
    N = np.asarray(first['alive']).shape[0]
    role0 = readout(first, radius, cos_min)['role']
    label = np.full(N, NONE, dtype=np.int64)
    future = steps[1:]
    at = np.stack([np.asarray(s['at']) for s in future]) if future else np.zeros((0, N))   # [W, N]
    dmin = np.stack([nearest_colour_distance(s['pos'], s['e'], s['lm_alive']) for s in future]).min(0) \
        if future else np.full((N, 3), np.inf)                                              # [N, 3]
    for i in range(N):
        if np.asarray(first['alive'])[i] <= 0 or np.asarray(first['hold'])[i] > 0 or role0[i] == DEFEND:
            continue
        ev = at[:, i]
        if (ev == 4).any():
            continue
        coll = ev[(ev >= 1) & (ev <= 3)]
        if coll.size:
            label[i] = int(coll[0]) - 1
        elif np.isfinite(dmin[i]).any():
            label[i] = int(dmin[i].argmin())
    return label


def name_roles(confusion):
    """Match latent roles to behavioural roles (collect / defend / deliver).

    Args:
        confusion: [m, 3] counts, rows = latent role (argmax z), columns =
            behavioural role (IDLE excluded).

    Returns:
        ``(names, purity)``: list of m names (``role k`` for unmatched rows when
        m > 3) and the share of matched agent-steps (NaN if no data).
    """
    conf = np.asarray(confusion, dtype=float)
    m = conf.shape[0]
    best, best_perm = -1.0, None
    for perm in itertools.permutations(range(m), min(m, 3)):      # latent role per behavioural role
        score = sum(conf[perm[b], b] for b in range(len(perm)))
        if score > best:
            best, best_perm = score, perm
    names = ['role %d' % k for k in range(m)]
    for b, k in enumerate(best_perm):
        names[k] = ROLE_NAMES[b]
    total = conf.sum()
    return names, (float(best / total) if total > 0 else float('nan'))


def colour_conflicts(colour, role, e, lm_alive):
    """Number of colours chased by more collecting agents than there are free resources of it.

    Args:
        colour: [N] committed colours (behavioural readout).
        role: [N] behavioural roles (only COLLECT agents count).
    """
    col = resource_colours(e)
    n = 0
    for c in range(3):
        chasing = int(((np.asarray(colour) == c) & (np.asarray(role) == COLLECT)).sum())
        free = int(((col == c) & (np.asarray(lm_alive) > 0)).sum())
        if chasing >= 2 and chasing > free:
            n += 1
    return n
