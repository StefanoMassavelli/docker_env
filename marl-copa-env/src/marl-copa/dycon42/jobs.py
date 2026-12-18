"""Job-layer helpers of DyCon v4.2, taken from the archived DyCon v5 (``archive/v5/dycon5/jobs.py``, user 2026-12-17).

Only what v4.2 uses: the map-slot presence, v4's target features, the job exploration for any m, and the parameters
of v5's latent pointer decoder (built and deleted, so that seeded initialisation stays identical to the existing runs).
"""
import torch
import torch.nn as nn

from dycon4.tasks import F_INFO, F_PRES, HOME, MAP_FIELDS, N_HOLD, N_LM, hash_uniform

N_FEAT_FL_BASE = N_HOLD + 2                     # held item (4), position (2); plus the job one-hot (m)
KEY_DIM = MAP_FIELDS + N_LM                     # decoder key of a map entry: its 5 fields + slot one-hot


def n_feat(m):
    """Proposal feature size of v5's latent mode (the width of the v4 consensus scorer ``prop_f``)."""
    return m + N_FEAT_FL_BASE


def slot_present(M):
    """``[B, i, 8]``: slot known and present in agent i's map (home always)."""
    a = M[..., F_INFO] * (M[..., F_PRES] > 0).float()
    a = a.clone()
    a[..., HOME] = 1.0
    return a


def tau_of(target, known, age, own):
    """v4's target features ``[target - p_i (2), |target - p_i|, known, age / 10]`` (any leading shape)."""
    d = target - own
    return torch.cat([d, d.norm(dim=-1, keepdim=True), known.unsqueeze(-1), (age / 10.0).unsqueeze(-1)], -1)


class LatentDecoder(nn.Module):
    """v5 FL's pointer decoder, parameters only: built by :class:`dycon42.v5_agent.V5Agent` and deleted by v4.2.

    Kept because its parameter draw sits between the consensus and the GRU in the seeded initialisation; the
    forward pass is archived with v5 (``archive/v5/dycon5/jobs.py``).
    """
    def __init__(self, hidden, m, d=64):
        super().__init__()
        self.m, self.d = m, d
        self.emb = nn.Embedding(m, d)
        self.q = nn.Linear(hidden + d, d)
        self.k = nn.Linear(KEY_DIM, d)


def explore(avail_own, greedy, seed, eps):
    """v4.2 job exploration for any number of jobs m: with probability eps a uniform draw among the available ones."""
    m = avail_own.shape[-1]
    go = hash_uniform(seed, 0) < eps
    u = torch.stack([hash_uniform(seed, 1 + t) for t in range(m)], -1)
    pick = torch.where(avail_own > 0, u, torch.full_like(u, -1.0)).argmax(-1)
    return torch.where(go, pick, greedy)
