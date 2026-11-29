"""Q-head read of the psi received from teammates (``--q-read-psi``, user option, 2026-11-21; not in the brief).

Every radio message already carries the sender's ``(c_l, psi_l)`` (``psi_l = W_psi e_l``, see
:mod:`dycon.modules.consensus`). Without this option a receiver uses them only inside the plan consensus
(proposals g_theta, attention keys), so a teammate's observation can reach an action only as a role change.
With it, each agent attends over the senders it heard in THIS step and the resulting context enters its
Q-head (:class:`dycon.modules.agent.DyConAgent`). Nothing new is sent (M7 bytes unchanged); whether psi
learns to carry, e.g., the invader's position is left to training (the TD gradient reaches the sender's
W_psi / encoder through psi). No memory: the context is not fed to the GRU (user decision).

Heard senders: ``heard[b, i, l] = max_k(links[b, k, i, l] * inbox_k.alive[b, l]) * alive[b, i]`` over the K
consensus rounds, with the radio delay already applied by :meth:`PlanConsensus.select_inbox`. psi_l and c_l
are the same in every round of a step, so they are read from the round-0 inbox. An agent that heard nobody
gets a zero context (then its Q-head is exactly the plain one).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9


def heard_mask(inboxes, links, alive):
    """``[B, i, l]`` 1 if receiver i got at least one message of sender l in this step (any round)."""
    rounds = [links[:, k] * inbox['alive'].unsqueeze(1) for k, inbox in enumerate(inboxes)]
    return torch.stack(rounds, 0).amax(0) * alive.unsqueeze(-1)


class PsiReader(nn.Module):
    """Multi-head attention of receiver i (query from h_i) over the heard senders' ``[c_l; psi_l]``.

    Args:
        hidden: Size of h_i.
        d_c: Characteristic size.
        d_psi: Size of psi.
        d_ctx: Context size (``assumptions.q_read_dim``); split over ``n_head`` heads.
        n_head: Attention heads (``model.n_head``).
    """
    def __init__(self, hidden, d_c, d_psi, d_ctx, n_head):
        """Query / key / value projections."""
        super().__init__()
        if d_ctx % n_head:
            raise ValueError('q_read_dim (%d) must be a multiple of n_head (%d)' % (d_ctx, n_head))
        self.n_head, self.dk, self.d_ctx = n_head, d_ctx // n_head, d_ctx
        self.query = nn.Linear(hidden, d_ctx)
        self.key = nn.Linear(d_c + d_psi, d_ctx)
        self.value = nn.Linear(d_c + d_psi, d_ctx)

    def forward(self, h, inboxes, links, alive):
        """Context ``[B, N, d_ctx]`` and the number of heard senders ``[B, N]``.

        Args:
            h: [B, N, hidden] receivers' hidden states.
            inboxes: The K round messages as received (delay applied), each with ``c``, ``psi``, ``alive``.
            links: [B, K, N, N] receive masks of the rounds.
            alive: [B, N] receivers' activity.
        """
        B, N = alive.shape
        mask = heard_mask(inboxes, links, alive)                                      # [B,i,l]
        msg = torch.cat([inboxes[0]['c'], inboxes[0]['psi']], -1)                     # [B,l,d_c+d_psi]
        q = self.query(h).view(B, N, self.n_head, self.dk).transpose(1, 2)           # [B,H,i,dk]
        k = self.key(msg).view(B, N, self.n_head, self.dk).transpose(1, 2)           # [B,H,l,dk]
        v = self.value(msg).view(B, N, self.n_head, self.dk).transpose(1, 2)         # [B,H,l,dk]
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dk)                              # [B,H,i,l]
        m = mask.unsqueeze(1)
        w = F.softmax(torch.where(m > 0, s, torch.full_like(s, NEG)), dim=-1) * m
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)                              # all-zero if nobody heard
        ctx = (w @ v).transpose(1, 2).reshape(B, N, self.d_ctx)
        return ctx, mask.sum(-1)
