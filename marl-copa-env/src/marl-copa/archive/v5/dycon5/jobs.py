"""DyCon v5 job layer without task-specific parts (user, 2026-12-07).

v4 hand-codes its job layer: 5 named jobs, per-job availability rules, 12 hand features, per-job decoding
(nearest-pair matching, 1-step-ahead intercept, scout ring). v5 replaces exactly that and keeps everything else
(encoder, rule-based map and psi, consensus, GRU, Q-head on [h; z; tau], L_job, job exploration). Two modes
(``v5.job_mode``):

* ``entity`` (EB): a job is "serve map slot k" for the m = 8 map slots (home included). Available = the slot is
  known and present in the agent's own map (home always). Features of (row j, slot k) are generic: distance from
  p_j to the slot, the slot's age and presence, the slot index one-hot (what a slot means is learned, not coded),
  j's held item. Target = the slot's position in the agent's map.
* ``latent`` (FL): m unnamed jobs, always available. Features of (row j, job t): job one-hot, j's held item and
  position. A learned decoder points from (e_i, job t) to one of the 8 map entries (attention, hard argmax when
  acting, straight-through in training so the TD gradient reaches it through tau); target = that entry's position.

The target features are v4's: ``tau = [target - p_i (2), |target - p_i|, target known, target age / 10]``.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon4.tasks import F_AGE, F_INFO, F_PRES, F_X, F_Y, HOME, MAP_FIELDS, N_HOLD, N_LM, hash_uniform

N_FEAT_EB = 1 + 1 + 1 + N_LM + N_HOLD          # 15: distance, age, present, slot one-hot (8), held item (4)
N_FEAT_FL_BASE = N_HOLD + 2                     # held item (4), position (2); plus the job one-hot (m)
KEY_DIM = MAP_FIELDS + N_LM                     # decoder key of a map entry: its 5 fields + slot one-hot


def n_feat(mode, m):
    """Proposal feature size of a mode."""
    return N_FEAT_EB if mode == 'entity' else m + N_FEAT_FL_BASE


def slot_present(M):
    """``[B, i, 8]``: slot known and present in agent i's map (home always)."""
    a = M[..., F_INFO] * (M[..., F_PRES] > 0).float()
    a = a.clone()
    a[..., HOME] = 1.0
    return a


def availability(mode, M, N, m):
    """``A [B, i, j, m]``: EB = the slot is present in i's map (the same for every row j); FL = all ones."""
    B = M.shape[0]
    if mode == 'entity':
        return slot_present(M).unsqueeze(2).expand(B, N, N, N_LM)
    return torch.ones(B, N, N, m, device=M.device)


def features(mode, M, cpsi, m):
    """Generic proposal features ``f [B, i, j, m, F]`` from i's map and the cached ``psi_j`` (position, held item)."""
    B, N = M.shape[:2]
    p_j = cpsi[..., :2]                                                        # [B,i,j,2]
    hold_j = cpsi[..., 2:2 + N_HOLD]                                           # [B,i,j,4]
    if mode == 'entity':
        pos = M[..., F_X:F_Y + 1]                                              # [B,i,8,2]
        dist = (pos.unsqueeze(2) - p_j.unsqueeze(3)).norm(dim=-1)              # [B,i,j,8]
        age = (M[..., F_AGE] / 10.0).unsqueeze(2).expand(B, N, N, N_LM)
        pres = slot_present(M).unsqueeze(2).expand(B, N, N, N_LM)
        onehot = torch.eye(N_LM, device=M.device).view(1, 1, 1, N_LM, N_LM).expand(B, N, N, N_LM, N_LM)
        held = hold_j.unsqueeze(3).expand(B, N, N, N_LM, N_HOLD)
        return torch.cat([dist.unsqueeze(-1), age.unsqueeze(-1), pres.unsqueeze(-1), onehot, held], -1)
    onehot = torch.eye(m, device=M.device).view(1, 1, 1, m, m).expand(B, N, N, m, m)
    rest = torch.cat([hold_j, p_j], -1).unsqueeze(3).expand(B, N, N, m, N_FEAT_FL_BASE)
    return torch.cat([onehot, rest], -1)


def tau_of(target, known, age, own):
    """v4's target features ``[target - p_i (2), |target - p_i|, known, age / 10]`` (any leading shape)."""
    d = target - own
    return torch.cat([d, d.norm(dim=-1, keepdim=True), known.unsqueeze(-1), (age / 10.0).unsqueeze(-1)], -1)


def slot_taus(M, own):
    """EB: ``tau [B, N, 8, 5]`` of every slot as a target, from agent i's map."""
    pos = M[..., F_X:F_Y + 1]
    known = slot_present(M)
    return tau_of(pos, known, M[..., F_AGE] * known, own.unsqueeze(-2).expand_as(pos)), pos


class LatentDecoder(nn.Module):
    """FL: latent job t of agent i -> one map entry (pointer) -> its position as the target.

    ``s_itk = (W_q [e_i; emb_t]) . (W_k [fields_k; onehot_k]) / sqrt(d)`` over the entries agent i knows; acting uses
    the argmax entry, training a straight-through estimator (forward = hard pointer, backward = softmax weights).
    """
    def __init__(self, hidden, m, d=64):
        super().__init__()
        self.m, self.d = m, d
        self.emb = nn.Embedding(m, d)
        self.q = nn.Linear(hidden + d, d)
        self.k = nn.Linear(KEY_DIM, d)

    def forward(self, e, M, own):
        """``(tau [B, N, m, 5], target [B, N, m, 2])`` for every latent job of every agent."""
        B, N = e.shape[:2]
        fields = torch.cat([M[..., :F_AGE], (M[..., F_AGE] / 10.0).unsqueeze(-1)], -1)          # [B,N,8,5]
        onehot = torch.eye(N_LM, device=M.device).view(1, 1, N_LM, N_LM).expand(B, N, N_LM, N_LM)
        keys = self.k(torch.cat([fields, onehot], -1))                                          # [B,N,8,d]
        jobs = self.emb.weight.view(1, 1, self.m, self.d).expand(B, N, self.m, self.d)
        qry = self.q(torch.cat([e.unsqueeze(2).expand(B, N, self.m, e.shape[-1]), jobs], -1))  # [B,N,m,d]
        s = torch.einsum('bnjd,bnkd->bnjk', qry, keys) / math.sqrt(self.d)                      # [B,N,m,8]
        known = slot_present(M).unsqueeze(2)                                                    # home always known
        s = torch.where(known > 0, s, torch.full_like(s, -1e9))
        w = F.softmax(s, -1)
        hard = F.one_hot(w.argmax(-1), N_LM).to(w.dtype)
        ptr = hard + w - w.detach() if torch.is_grad_enabled() else hard                       # straight-through
        pos = M[..., F_X:F_Y + 1]                                                               # [B,N,8,2]
        target = ptr @ pos                                                                       # [B,N,m,2]
        known_t = (ptr * known).sum(-1)
        age_t = (ptr * M[..., F_AGE].unsqueeze(2)).sum(-1)
        return tau_of(target, known_t, age_t, own.unsqueeze(2).expand_as(target)), target


def explore(avail_own, greedy, seed, eps):
    """v4.2 job exploration for any number of jobs m: with probability eps a uniform draw among the available ones."""
    m = avail_own.shape[-1]
    go = hash_uniform(seed, 0) < eps
    u = torch.stack([hash_uniform(seed, 1 + t) for t in range(m)], -1)
    pick = torch.where(avail_own > 0, u, torch.full_like(u, -1.0)).argmax(-1)
    return torch.where(go, pick, greedy)
