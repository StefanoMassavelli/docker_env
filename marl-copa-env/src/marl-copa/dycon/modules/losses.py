"""Auxiliary losses of DyCon (brief, "Loss"):

    L = L_TD + lambda_a L_acc + lambda_m L_MI + lambda_c L_coh

* ``L_acc``  mean Jensen-Shannon divergence between the plan copies of connected
             agents, row by row, over rows known to both  -> :func:`agreement_loss`.
* ``L_MI``   variational lower bound as in COPA: the role of agent i, sampled
             as a discrete one-hot with straight-through Gumbel-softmax, must be
             recoverable from i's own trajectory over the next T = 4 steps;
             entropy weight eta_H = 0.1 (same sign convention as COPA's
             ``vi_loss - entropy * vi_lambda / 10``)  -> :class:`RolePosterior`,
             :func:`mi_loss`.
* ``L_coh``  ``(1 - chi) KL(z_t || z_{t-1})``, switched off for W = 4 steps
             after a composition event  -> :func:`coherence_loss`.

User options (2026-11-19, revised 2026-11-21; NOT in the brief, flagged in the config):

* ``L_acc^delta``  ``mean max(0, JS(P_i[j] || P_k[j]) - delta)`` (``loss.acc_margin``): copies should be
             mostly equal, not forced identical. ``delta = 0`` runs the brief's code path exactly.
* ``L_div``  role complementarity inside ONE copy: ``mean_{i, j != l} max(0, <R_i[j], R_i[l]> - tau)``
             over the rows copy i holds -> :func:`diversity_loss`. ``loss.div_form``:
             ``sharp`` (default since 2026-11-21, v2) R = :func:`sharpen` (straight-through argmax), tau = 0:
             uniform rows are a one-hot in the forward pass and cost like identical rows; complementary
             one-hot rows cost 0, identical ones 1. ``hinge`` (v1) R = P, tau = 1/m: uniform rows cost
             nothing - the v1 check run (2026-11-21) found the plans collapsing to uniform rows.
* ``L_cap``  role capacity, permutation-invariant over the latent roles (no role is named or singled
             out): ``mean_i sum_r max(0, s_r - ceil(f n_i))^2``, ``s_r = sum_j R_i[j, r]`` (R as for L_div),
             ``n_i`` the rows copy i holds -> :func:`capacity_loss`.
* ``L_ent``  mean row entropy ``H(P_i[j]) / ln m`` of the held rows (``loss.lambda_ent``, default 0)
             -> :func:`row_entropy_frac`.
* All three can be gated to the steps with an active invader (``loss.div_gate = invader``; global state,
  loss only) and are warmed up (``loss.div_warmup_frac``).
* :func:`coherence_loss` accepts a per-agent ``reset`` mask (``loss.coh_reset_on_events``: off at the
  step an agent picked up or delivered a resource).
* :func:`role_stats` (no gradient): M3 conflict rate, same-dominant-role fraction, mean pairwise
  ``<z_i, z_j>`` and per-role column sums, for the training logs.

User request (not in the brief, flagged in the config; default on, CLI --no_role_balance):

* ``L_bal``  ``-H(mean_i z_i)``: negative entropy of the team's average role
             distribution (active agents of one window). Added to ``L_MI`` it
             completes the mutual information ``I = H(role) - H(role | traj)``:
             ``L_MI`` alone is minimised by every agent holding the same constant
             role (observed in T_run1); this term rewards a team for spreading
             its roles  -> :func:`balance_loss`.

Diagnostic (user request, not in the brief, flagged in the config):

* ``L_target``  cross-entropy of the read-only colour head (:class:`TargetHead`)
             against the rule-based label of :func:`dycon.readout.target_label`
             -> :func:`target_loss`. The head reads ``stopgrad([h_i; z_i; c_i])``,
             so this loss cannot change the policy, the plan or the mixer.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.encoder import LocalEncoder

TINY = 1e-8


def js_divergence(p, q):
    """Jensen-Shannon divergence along the last axis (natural log)."""
    mid = 0.5 * (p + q)
    kl = lambda a, b: (a * (torch.log(a + TINY) - torch.log(b + TINY))).sum(-1)   # noqa: E731
    return 0.5 * kl(p, mid) + 0.5 * kl(q, mid)


def pairwise_js(P, known, G):
    """JS divergence between all connected pairs of copies on shared rows.

    Args:
        P: Plan copies [B, N(i), N(j), m] (row-softmaxed).
        known: [B, N(i), N(j)] rows held by each copy.
        G: Communication graph [B, N, N] (no self loops).

    Returns:
        ``(js [B, i, l, j], valid [B, i, l, j])`` with ``valid = G_il * known_ij * known_lj``.
    """
    js = js_divergence(P.unsqueeze(2), P.unsqueeze(1))           # [B,i,l,j]
    valid = G.unsqueeze(-1) * known.unsqueeze(2) * known.unsqueeze(1)
    return js, valid


def agreement_loss(P, known, G, margin=0.0, raw=False):
    """``L_acc`` for one step: mean JS over (connected pair, shared row) triples (0 if none).

    ``margin > 0``: ``mean max(0, JS - margin)`` (``L_acc^delta``). With ``raw=True`` returns
    ``(loss, mean JS without margin)``; for ``margin = 0`` both are the same tensor (brief code path).
    """
    js, valid = pairwise_js(P, known, G)
    n = valid.sum().clamp_min(1.0)
    plain = (js * valid).sum() / n
    loss = plain if margin <= 0 else (torch.relu(js - margin) * valid).sum() / n
    return (loss, plain) if raw else loss


def sharpen(P, known, soft=None):
    """Straight-through argmax of the plan rows: one-hot in the forward pass, softmax gradient in the backward pass.

    ``hard - soft.detach() + soft`` with ``hard = one_hot(argmax P) * known``. ``soft`` defaults to ``P``
    (``softmax(L / T_r)``); ``loss.div_temp`` passes ``softmax(L / div_temp) * known`` instead (same argmax,
    different backward slope). Permutation-equivariant over the roles; ties (measure zero) go to the first role.
    """
    soft = P if soft is None else soft
    hard = F.one_hot(P.argmax(-1), P.shape[-1]).to(P.dtype) * known.unsqueeze(-1)
    return hard - soft.detach() + soft


def diversity_loss(P, known, alive, tau, gate=None, form='hinge', soft=None):
    """``L_div`` for one step on every agent's own copy (after the K rounds).

    Args:
        P: Plan copies [B, i, j, m] (row-softmaxed, zero on rows not held).
        known: [B, i, j] rows held by copy i.
        alive: [B, i] copy owners active at this step.
        tau: Threshold of the inner product (hinge default 1/m; sharp default 0).
        gate: Optional [B] in {0, 1}: only gated steps count (``div_gate = invader``).
        form: ``hinge`` = soft rows (uniform rows cost nothing at tau = 1/m); ``sharp`` = rows of
            :func:`sharpen` (a flat row is a one-hot in the forward pass, so it cannot evade the penalty).
        soft: Optional soft rows for the straight-through backward pass (``loss.div_temp``).

    Returns:
        Mean of ``max(0, <P_i[j], P_i[l]> - tau)`` over (copy i, held rows j != l); 0 if none.
    """
    R = sharpen(P, known, soft) if form == 'sharp' else P
    N = P.shape[1]
    inner = torch.einsum('bijm,bilm->bijl', R, R)                                  # [B,i,j,l]
    off = 1.0 - torch.eye(N, device=P.device)
    valid = known.unsqueeze(-1) * known.unsqueeze(-2) * off * alive[:, :, None, None]
    if gate is not None:
        valid = valid * gate[:, None, None, None]
    return (torch.relu(inner - tau) * valid).sum() / valid.sum().clamp_min(1.0)


def capacity_loss(P, known, alive, max_frac, gate=None, form='hinge', soft=None):
    """``L_cap`` for one step: no latent role may hold more than ``ceil(max_frac * n_i)`` of copy i's rows.

    Permutation-invariant over the roles (same bound for every role, no minimum).

    Args:
        P, known, alive, gate, form, soft: As in :func:`diversity_loss` (``sharp``: column sums of one-hot rows).
        max_frac: Largest share of the copy's rows per role (0.5 -> at most ceil(n/2)).

    Returns:
        Mean over active (and gated) copies of ``sum_r max(0, s_r - hi_i)^2``; 0 if none.
    """
    R = sharpen(P, known, soft) if form == 'sharp' else P
    s = (R * known.unsqueeze(-1)).sum(2)                                         # [B,i,m] column sums of copy i
    hi = torch.ceil(max_frac * known.sum(-1) - 1e-6).unsqueeze(-1)               # [B,i,1]
    per_copy = (torch.relu(s - hi) ** 2).sum(-1)                                 # [B,i]
    valid = alive if gate is None else alive * gate.unsqueeze(-1)
    return (per_copy * valid).sum() / valid.sum().clamp_min(1.0)


def row_entropy_frac(P, known, alive, gate=None):
    """Mean ``H(P_i[j]) / ln m`` over the held rows of active (gated) copies: 1 = uniform rows, 0 = one-hot.

    Differentiable: it is ``L_ent`` (``loss.lambda_ent``) and, ungated and detached, the logged
    ``plan_entropy_frac``. Permutation-invariant over the roles. 0 if no row counts.
    """
    m = P.shape[-1]
    H = -(P * torch.log(P + TINY)).sum(-1) / math.log(m)                         # [B,i,j]
    valid = known * alive.unsqueeze(-1)
    if gate is not None:
        valid = valid * gate[:, None, None]
    return (H * valid).sum() / valid.sum().clamp_min(1.0)


@torch.no_grad()
def role_stats(P, known, G, z, alive):
    """Logging-only statistics of one step (no gradient).

    Returns:
        Dict of scalar tensors: ``M3_conflict_rate`` (connected pairs whose argmax differs on a
        shared row / pairs), ``same_role_frac`` (environments with >= 2 active agents whose dominant
        roles are all equal), ``role_overlap`` (mean ``<z_i, z_j>`` over active pairs i != j) and
        ``role_mass`` [m] (mean over environments of the per-role column sums ``sum_i z_i[r]``).
    """
    _, valid = pairwise_js(P, known, G)
    arg = P.argmax(-1)                                                           # [B,i,j]
    conflict = (arg.unsqueeze(2) != arg.unsqueeze(1)).float() * valid
    m3 = conflict.sum() / valid.sum().clamp_min(1.0)
    m = z.shape[-1]
    counts = (F.one_hot(z.argmax(-1), m).float() * alive.unsqueeze(-1)).sum(1)  # [B,m]
    n = alive.sum(-1)
    multi = (n >= 2).float()
    same = ((counts.max(-1)[0] == n).float() * multi).sum() / multi.sum().clamp_min(1.0)
    N = z.shape[1]
    pair = alive.unsqueeze(-1) * alive.unsqueeze(-2) * (1.0 - torch.eye(N, device=z.device))
    overlap = (torch.einsum('bim,bjm->bij', z, z) * pair).sum() / pair.sum().clamp_min(1.0)
    has = (n > 0).float()
    mass = ((z * alive.unsqueeze(-1)).sum(1) * has.unsqueeze(-1)).sum(0) / has.sum().clamp_min(1.0)
    return dict(M3_conflict_rate=m3, same_role_frac=same, role_overlap=overlap, role_mass=mass)


def coherence_loss(z_t, z_prev, alive_t, alive_prev, since_event, W, reset=None):
    """``L_coh`` for one step: ``(1 - chi) KL(z_t || z_{t-1})`` averaged over agents.

    ``chi = 1`` (term off) when the last composition event happened fewer than
    ``W`` steps ago; agents must be active at both steps. ``reset`` [B, N] (optional,
    ``loss.coh_reset_on_events``): 1 switches the term off for that agent at this step.
    """
    on = (since_event >= W).float().unsqueeze(-1) * alive_t * alive_prev     # [B,N]
    if reset is not None:
        on = on * (1.0 - reset)
    kl = (z_t * (torch.log(z_t + TINY) - torch.log(z_prev + TINY))).sum(-1)
    return (kl * on).sum() / on.sum().clamp_min(1.0)


class RolePosterior(nn.Module):
    """Variational posterior ``q(role_i | own trajectory t+1 .. t+T)`` (categorical).

    COPA-style: a local attention encoder (separate parameters, same structure
    as the agent's) applied to each step of the window together with the
    action taken, a GRU over the window, and a linear head with ``m`` logits.
    Uses agent i's local observations only.
    """
    def __init__(self, cfg, dims):
        """Build the encoder, the GRU and the output head."""
        super().__init__()
        h = cfg.model.hidden
        self.na = dims['n_actions']
        from dycon.env.sensing import self_dim
        self.encoder = LocalEncoder(cfg.obs.mode, dims['observation_dim'], dims['attribute_dim'],
                                    dims['entity_dim'], self.na, h, cfg.model.n_head,
                                    self_dim=self_dim(bool(cfg.obs.get('ego', False))))
        self.rnn = nn.GRUCell(h, h)
        self.head = nn.Linear(h, cfg.model.n_roles)
        self.hidden = h

    def forward(self, steps, actions):
        """Role logits from a window of local observations.

        Args:
            steps: List over the window of local observation dicts (as for the agent;
                ``c`` raw, ``alive`` included).
            actions: List of LongTensors [B, N] (action taken at each step).

        Returns:
            Logits [B, N, m].
        """
        B, N = actions[0].shape
        h = torch.zeros(B * N, self.hidden, device=actions[0].device)
        for obs, a in zip(steps, actions):
            a1 = obs['alive'].unsqueeze(-1)
            c = (obs['c'] - 0.5) * a1
            enc_in = {k: v for k, v in obs.items() if k not in ('links', 'delay')}
            if 'o' in enc_in:
                enc_in['o'] = obs['o'] * a1
            x = self.encoder(enc_in, c, F.one_hot(a, self.na).float()) * a1
            h = self.rnn(x.view(B * N, -1), h)
        return self.head(h).view(B, N, -1)


def mi_loss(own_logits, T_r, posterior_logits, alive, eta_H):
    """``L_MI`` = NLL of the ST-Gumbel role under the posterior - eta_H * entropy of z.

    Args:
        own_logits: ``L_i^(K)[i]`` at the window start [B, N, m].
        T_r: Role temperature (the role distribution is softmax(own_logits / T_r)).
        posterior_logits: Output of :class:`RolePosterior` [B, N, m].
        alive: [B, N] agents active at the window start.
        eta_H: Entropy weight (brief: 0.1).

    Returns:
        ``(loss, nll, entropy)`` scalars.
    """
    logits = own_logits / T_r
    role = F.gumbel_softmax(logits, tau=1.0, hard=True)          # discrete one-hot, straight-through
    nll = -(role * F.log_softmax(posterior_logits, -1)).sum(-1)
    p = F.softmax(logits, -1)
    ent = -(p * torch.log(p + TINY)).sum(-1)
    n = alive.sum().clamp_min(1.0)
    nll = (nll * alive).sum() / n
    ent = (ent * alive).sum() / n
    return nll - eta_H * ent, nll, ent


def balance_loss(own_logits, T_r, alive):
    """``L_bal`` = ``-H(z_bar)``, ``z_bar`` = mean role distribution of the active agents of each window.

    Args:
        own_logits: ``L_i^(K)[i]`` at the window start [B, N, m].
        T_r: Role temperature (``z_i = softmax(own_logits / T_r)``).
        alive: [B, N] agents active at the window start.

    Returns:
        ``(loss, team_entropy)`` scalars; windows without active agents are ignored.
        ``loss`` is ``-log m`` for an even spread and 0 when every agent holds the same one-hot role.
    """
    z = F.softmax(own_logits / T_r, -1) * alive.unsqueeze(-1)
    n = alive.sum(-1)                                              # [B]
    z_bar = z.sum(1) / n.clamp_min(1.0).unsqueeze(-1)              # [B, m]
    ent = -(z_bar * torch.log(z_bar + TINY)).sum(-1)               # [B]
    has = (n > 0).float()
    team_ent = (ent * has).sum() / has.sum().clamp_min(1.0)
    return -team_ent, team_ent


class TargetHead(nn.Module):
    """Read-only colour head: which resource colour agent i is going for.

    ``g_target(stopgrad([h_i; z_i; c_i]))`` -> logits over {red, green, blue, none}
    (indices of :mod:`dycon.readout`). The inputs are detached, so no gradient
    of this head (or of :func:`target_loss`) reaches the encoder, the GRU, the
    Q-head or the consensus: the head only *reads* them. Its output is not
    sent in messages; it is used for logging and rendering only.
    """
    N_CLASSES = 4

    def __init__(self, hidden, m, d_c):
        """Two-layer MLP of width ``hidden``."""
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden + m + d_c, hidden), nn.ReLU(), nn.Linear(hidden, self.N_CLASSES))

    def forward(self, h, z, c):
        """Logits [B, N, 4] from detached inputs."""
        return self.net(torch.cat([h, z, c], -1).detach())


def target_loss(logits, label, alive):
    """``L_target`` = cross-entropy over active agents, and the accuracy.

    Args:
        logits: [B, N, 4] target-head logits at the window start.
        label: [B, N] long labels (:func:`dycon.readout.target_label`).
        alive: [B, N] activity at the window start.

    Returns:
        ``(loss, accuracy)`` scalars.
    """
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), label.reshape(-1), reduction='none')
    a = alive.reshape(-1)
    n = a.sum().clamp_min(1.0)
    acc = ((logits.argmax(-1).reshape(-1) == label.reshape(-1)).float() * a).sum() / n
    return (ce * a).sum() / n, acc
