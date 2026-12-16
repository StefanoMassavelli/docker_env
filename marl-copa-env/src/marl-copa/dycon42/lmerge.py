"""Learned map merge (user, 2026-12-16): consensus on the map instead of the hand-coded "freshest wins".

Per receiver i and map slot k, the candidates are i's own entry and the entries of every sender heard directly in the
round. Each candidate gets a score ``-age / AGE_T + f(features)``; the merged entry is the softmax-weighted candidate
(position, presence, age). ``f``'s last layer starts at zero, so at initialisation the merge is a soft freshest-wins;
training (``L_map``: merged entry vs the simulator's truth, training only) teaches whom to trust. Execution stays
decentralised: only received messages and the own map are used.

Same call as :func:`dycon4.tasks.merge`. Presence is hard (> 0.5) in the forward pass, soft in the backward pass
(straight-through), so the rest of the agent (availability, decoding) sees a normal map. Home is never merged; a
sender's invader is advanced by the message delay, as in the rule.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon4 import tasks

AGE_T = 0.5            # temperature of the age prior: score difference 2 per step of age
N_FEAT = 6 + tasks.N_LM


class LearnedMerge(nn.Module):
    """``M' = merge(M, psi_in, direct, delay, prm, alive)``; the last call's soft fields are kept in ``self.soft``."""

    def __init__(self, d=32):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(N_FEAT, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.f[2].weight)
        nn.init.zeros_(self.f[2].bias)
        self.soft = None

    def forward(self, M, psi_in, direct, delay, prm, alive):
        B, N = M.shape[:2]
        E = tasks.N_LM
        Ml = tasks.map_from_psi(psi_in, prm)                                          # [B,l,8,5]
        d = delay.to(M.dtype).view(-1, 1, 1)
        inv = tasks.advance_invader(Ml[..., tasks.INVADER, tasks.F_X:tasks.F_Y + 1],
                                    Ml[..., tasks.INVADER, tasks.F_PRES] * d.view(-1, 1), prm.speed)
        Ml = torch.cat([Ml[..., :tasks.INVADER, :], torch.cat([Ml[..., tasks.INVADER, :tasks.F_X], inv,
                                                                Ml[..., tasks.INVADER, tasks.F_AGE:]], -1).unsqueeze(-2)], -2)
        Ml = torch.cat([Ml[..., :tasks.F_AGE], Ml[..., tasks.F_AGE:] + d.unsqueeze(-1)], -1)   # older on arrival
        # candidates [B, i, 1 + l, 8, 5]: own entry first, then every sender as seen by receiver i
        cand = torch.cat([M.unsqueeze(2), Ml.unsqueeze(1).expand(B, N, N, E, tasks.MAP_FIELDS)], 2)
        valid = torch.cat([M[..., tasks.F_INFO].unsqueeze(2),
                           direct.unsqueeze(-1) * Ml[..., tasks.F_INFO].unsqueeze(1)], 2)     # [B,i,1+l,8]
        pos = cand[..., tasks.F_X:tasks.F_Y + 1]
        age = cand[..., tasks.F_AGE]
        is_own = torch.zeros_like(valid)
        is_own[:, :, 0] = 1
        send_p = psi_in[..., :2].view(B, 1, N, 1, 2)                                     # sender position
        dist = torch.cat([torch.zeros_like(age[:, :, :1]), (pos[:, :, 1:] - send_p).norm(dim=-1)], 2)
        feat = torch.cat([(age / 10.0).unsqueeze(-1), cand[..., tasks.F_PRES].unsqueeze(-1), dist.unsqueeze(-1),
                          (age == 0).float().unsqueeze(-1) * valid.unsqueeze(-1),         # fresh sighting
                          is_own.unsqueeze(-1), d.view(B, 1, 1, 1, 1).expand(B, N, N + 1, E, 1) / 2.0,
                          torch.eye(E, device=M.device).view(1, 1, 1, E, E).expand(B, N, N + 1, E, E)], -1)
        score = -age / AGE_T + self.f(feat).squeeze(-1)
        score = torch.where(valid > 0, score, torch.full_like(score, -1e9))
        w = F.softmax(score, 2) * (valid.sum(2, keepdim=True) > 0).float()               # [B,i,1+l,8]
        info = (valid.sum(2) > 0).float()
        pres_s = (w * cand[..., tasks.F_PRES]).sum(2)
        pos_m = (w.unsqueeze(-1) * pos).sum(2)
        age_m = (w * age).sum(2)
        # home: the own entry unchanged
        home = torch.zeros(E, device=M.device)
        home[tasks.HOME] = 1
        h1 = home.view(1, 1, E)
        info = h1 * M[..., tasks.F_INFO] + (1 - h1) * info
        pres_s = h1 * M[..., tasks.F_PRES] + (1 - h1) * pres_s
        pos_m = h1.unsqueeze(-1) * M[..., tasks.F_X:tasks.F_Y + 1] + (1 - h1.unsqueeze(-1)) * pos_m
        age_m = h1 * M[..., tasks.F_AGE] + (1 - h1) * age_m
        self.soft = dict(info=info, pres=pres_s, pos=pos_m)
        pres = (pres_s > 0.5).to(pres_s.dtype)
        pres = pres + pres_s - pres_s.detach() if torch.is_grad_enabled() else pres
        return tasks.pack(info, pres, pos_m, age_m, alive)


def map_loss(steps, e, lm_alive):
    """``L_map`` over the window steps: presence BCE + position MSE (where the landmark is present), slots 1..7.

    Args:
        steps: list over window steps of ``(soft, alive)``, soft = :attr:`LearnedMerge.soft` of the step's last round.
        e: ``[B, T, L, 7]`` true landmark rows (positions in ``[..., :2]``).
        lm_alive: ``[B, T, L]`` true landmark activity.
    """
    tot, n = e.new_zeros(()), e.new_zeros(())
    for t, (soft, alive) in enumerate(steps):
        msk = soft['info'][..., 1:tasks.N_LM] * alive.unsqueeze(-1)                       # [B,N,7]
        truth = lm_alive[:, t, 1:tasks.N_LM].unsqueeze(1).expand_as(msk)
        p = soft['pres'][..., 1:].clamp(1e-4, 1 - 1e-4)
        bce = F.binary_cross_entropy(p, truth, reduction='none')
        tp = e[:, t, 1:tasks.N_LM, :2].unsqueeze(1)
        se = ((soft['pos'][..., 1:, :] - tp) ** 2).sum(-1) * truth
        tot = tot + ((bce + se) * msk).sum()
        n = n + msk.sum()
    return tot / n.clamp_min(1.0)
