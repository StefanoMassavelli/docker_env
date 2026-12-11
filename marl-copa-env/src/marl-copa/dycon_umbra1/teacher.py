"""DyCon_Umbra1 Price-Teacher (training only; docs/UMBRA_IMPLEMENTATION.md 7.1).

``lambda_s(k) = softplus(head(attn(entity_k | entities, agents)))`` for the 8 map slots from the GLOBAL state of a
window step (true landmark positions and types, landmark presence, agents' positions, held items, skills). One
attention layer (4 heads, 64 units) with the entity tokens as queries over all tokens. Never called when acting.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 64


class Teacher(nn.Module):
    def __init__(self, d_c):
        super().__init__()
        self.ent = nn.Linear(2 + 5 + 1, D)                   # position, type one-hot, present
        self.agt = nn.Linear(2 + 4 + d_c + 1, D)             # position, held one-hot, characteristics, active
        self.attn = nn.MultiheadAttention(D, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * D, D), nn.ReLU(), nn.Linear(D, 1))

    def forward(self, o, e, c, ms, alive):
        """``[B, 8]`` prices (slot 0 = home: 0) from step tensors ``o [B,N,obs]``, ``e [B,L,7]``, ``c [B,N,4]``,
        ``ms [B,N,N+L]`` (global presence mask), ``alive [B,N]``."""
        N = o.shape[1]
        pres = ms[:, :, N:N + 8].amax(1)                                       # [B,8]
        et = self.ent(torch.cat([e[:, :8], pres.unsqueeze(-1)], -1))           # [B,8,D]
        at = self.agt(torch.cat([o[..., 2:4], o[..., 4:8], c, alive.unsqueeze(-1)], -1))   # [B,N,D]
        kv = torch.cat([et, at], 1)
        pad = torch.cat([torch.zeros_like(pres), 1 - alive], 1) > 0             # inactive agents masked
        ctx, _ = self.attn(et, kv, kv, key_padding_mask=pad)
        lam = F.softplus(self.head(torch.cat([et, ctx], -1)).squeeze(-1)) * pres
        lam = lam.clone()
        lam[:, 0] = 0.0
        return lam
