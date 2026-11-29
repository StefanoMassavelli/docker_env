"""Plan consensus: every agent keeps its own copy of the whole agent x role logit matrix.

Brief, per-step algorithm (steps 2-4) - notation of the brief:

  2. Init plan copy:   L_i^(0)[j] = alpha * L_i^(K,prev)[j] + (1 - alpha) * g_theta(e_i, c_j, psi_j)
  3. K rounds:         L_i^(k+1)[j] = (1 - eps) L_i^(k)[j] + eps * sum_l w_il L_l^(k)[j]
                                      + eps_loc * 1[j = i] * f_loc(e_i)
     message = (id, c, psi, L); attention weights masked by G_t (and message
     loss), renormalised over the neighbours that know row j.
  4. Plan and role:    P_i = softmax_row(L_i^(K) / T_r),  z_i = P_i[i, :]

The consensus is on the *matrix*: rows of different agents stay different
(each row j describes agent j's role); only the copies of the same row held by
different agents converge.

Joins and leaves use the same protocol (brief):
  * Join: a new agent's message reaches its neighbours; they add its row with
    null logits (uniform). The joiner sets ``h_new^0 = phi_w(sum_l w_l psi_l)``.
  * Leave: no message; the row expires from every copy after ``tau_exp`` steps
    without messages.

Flagged conventions (``assumptions`` in the config):
  * row_expiry = relay_age: each row carries an age; a direct message from j
    resets row j to 0, a relayed copy gives ``age_l[j] + 1``; the row is dropped
    when its age exceeds tau_exp.
  * adopt_rule = weighted_average: a row first heard through a relay starts at
    the attention-weighted average of the received copies.
  * the neighbour sum excludes i itself; if nobody sent row j in a round, row j
    is unchanged in that round.
  * attention: query from e_i, key from [c_l; psi_l]; n_head heads, weights averaged.
  * g_theta(e_i, c_j, psi_j) uses the latest (c_j, psi_j) i received *directly*
    from j (cached); rows known only through relays keep their previous logits
    at initialisation.

Tensor layout (batched over B environments; slot index = agent id):
  ``L [B, N(i: copy owner), N(j: row), m]``, ``known [B, N, N]``, ``age [B, N, N]``,
  ``cc [B, N, N, d_c]``, ``cpsi [B, N, N, d_psi]``, ``hc [B, N, N]`` (cache valid).
Although the computation is batched, every quantity of agent i is computed only
from agent i's own state, its own encoding and the messages it received.
Everything is differentiable: the TD gradient reaches the attention weights,
g_theta, f_loc and W_psi through all K rounds.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9      # logit used to mask attention entries
BIG_AGE = 1e6   # "no relayed age" placeholder in min-reductions


def mlp(din, dh, dout):
    """Two-layer MLP used for g_theta, f_loc and phi_w."""
    return nn.Sequential(nn.Linear(din, dh), nn.ReLU(), nn.Linear(dh, dout))


def empty_message(B, N, m, d_c, d_psi, device):
    """A message from nobody (used when the delayed history does not exist yet)."""
    z = lambda *s: torch.zeros(*s, device=device)   # noqa: E731
    return dict(L=z(B, N, N, m), known=z(B, N, N), age=z(B, N, N), c=z(B, N, d_c), psi=z(B, N, d_psi), alive=z(B, N))


class PlanConsensus(nn.Module):
    """Learnable parts of the consensus and the consensus procedure itself.

    Args:
        hidden: Size of e_i (brief: 128); also the hidden size of the MLPs.
        d_c: Characteristic size (4).
        d_psi: Size of psi (flagged assumption).
        m: Number of roles (3).
        n_head: Attention heads (brief: 4).
        K, alpha, eps, tau_exp: Consensus constants from the brief.
        eps_loc: Weight of the local term (flagged assumption).
        age_increment: Age added to a relayed row (flagged assumption).
        id_slots, id_dim: ``--agent-id-embed`` (user option): a learned embedding of the slot id
            (the agent id carried by every message) is appended to the input of g_theta (id of
            row j) and of f_loc (own id). 0 = off (default): no extra parameter is created.
        d_extra: ``--invader-psi`` (user option): numbers appended to psi after ``W_psi e`` (the
            invader report). Every psi reader (g_theta, attention key, phi_w) takes ``d_psi + d_extra``;
            ``W_psi`` still outputs ``d_psi``. 0 = off (default): shapes identical to the brief.
    """
    def __init__(self, hidden, d_c, d_psi, m, n_head, K, alpha, eps, tau_exp, eps_loc, age_increment,
                 id_slots=0, id_dim=0, d_extra=0):
        """Build W_psi, g_theta, f_loc, phi_w and the attention projections."""
        super().__init__()
        self.d_w = d_psi                                      # output of W_psi
        d_psi = d_psi + int(d_extra)                          # psi as sent (+ invader report)
        self.m, self.d_c, self.d_psi = m, d_c, d_psi
        self.K, self.alpha, self.eps, self.tau_exp = int(K), float(alpha), float(eps), float(tau_exp)
        self.eps_loc, self.age_inc = float(eps_loc), float(age_increment)
        self.n_head = n_head
        self.dk = hidden // n_head
        self.id_dim = int(id_dim) if id_slots else 0
        self.W_psi = nn.Linear(hidden, self.d_w)              # psi_j = W_psi e_j (user definition)
        self.g_theta = mlp(hidden + d_c + d_psi + self.id_dim, hidden, m)   # proposal for row j by agent i
        self.f_loc = mlp(hidden + self.id_dim, hidden, m)     # local evidence for the own row
        self.phi_w = mlp(d_psi, hidden, hidden)               # joiner's initial hidden state
        self.query = nn.Linear(hidden, n_head * self.dk)      # from e_i
        self.key = nn.Linear(d_c + d_psi, n_head * self.dk)   # from the sender's (c_l, psi_l)
        if self.id_dim:                                       # created last: the default RNG stream is unchanged
            self.id_embed = nn.Embedding(int(id_slots), self.id_dim)

    # ----------------------------------------------------------------- helpers
    def scores(self, e, c_in, psi_in):
        """Attention logits ``s[b, h, i, l]`` of receiver i for sender l."""
        B, N = e.shape[:2]
        q = self.query(e).view(B, N, self.n_head, self.dk).transpose(1, 2)                     # [B,H,N,dk]
        k = self.key(torch.cat([c_in, psi_in], -1)).view(B, N, self.n_head, self.dk).transpose(1, 2)
        return q @ k.transpose(-1, -2) / math.sqrt(self.dk)                                    # [B,H,i,l]

    @staticmethod
    def masked_weights(s, mask):
        """Softmax of ``s`` over senders l restricted to ``mask``; heads averaged.

        Args:
            s: Logits [B, H, i, l] or [B, H, i, l, j] (broadcast against mask).
            mask: [B, i, l] or [B, i, l, j] in {0, 1}.

        Returns:
            Weights with the shape of ``mask`` (zero where masked; rows with no
            valid sender are all zero instead of NaN).
        """
        mask_h = mask.unsqueeze(1)
        # torch.where broadcasts s ([.., 1]) against the per-row mask ([.., j]).
        logits = torch.where(mask_h > 0, s, torch.full_like(s, NEG))
        w = F.softmax(logits, dim=3) * mask_h
        w = w / w.sum(3, keepdim=True).clamp_min(1e-12)
        return w.mean(1)

    @staticmethod
    def select_inbox(current, history, delay):
        """Message of round k as received with a per-environment delay.

        Args:
            current: Message sent in this step's round k (used where delay == 0).
            history: List ``[msg(t-1), msg(t-2)]`` for this round (may contain None).
            delay: LongTensor [B] in {0, 1, 2}.

        Returns:
            Message dict with every field taken from ``t - delay[b]`` for env b.
        """
        cands = [current] + [h if h is not None else None for h in history]
        out = {}
        for key, ref in current.items():
            stack = torch.stack([(c[key] if c is not None else torch.zeros_like(ref)) for c in cands], 0)
            out[key] = stack[delay, torch.arange(ref.shape[0], device=ref.device)]
        return out

    # ------------------------------------------------------------- main steps
    def prepare(self, state, e, c, alive, extra=None):
        """Start-of-step bookkeeping (before the rounds).

        * agents that left or (re)joined lose their old copy;
        * ages of all held rows grow by one step;
        * the own row is always held, with age 0 and the own (c, psi) cached.

        Args:
            extra: ``--invader-psi``: [B, N, d_extra] appended to ``W_psi e`` (None when off).

        Returns:
            ``(state, psi, join)`` where ``psi = W_psi e`` (+ ``extra``) [B, N, d_psi] and
            ``join`` [B, N] marks agents active now but not in the previous step.
        """
        B, N = alive.shape
        psi = self.W_psi(e)
        if extra is not None:
            psi = torch.cat([psi, extra], -1)
        join = alive * (1 - state['alive'])
        reset = (1 - alive) + join                                  # rows of these owners are cleared
        keep_owner = (1 - reset).clamp(0, 1)
        eye = torch.eye(N, device=e.device).unsqueeze(0)
        own = eye * alive.unsqueeze(-1)                             # [B,i,j] own row of active agents
        known = state['known'] * keep_owner.unsqueeze(-1)
        age = (state['age'] + 1) * known
        known = torch.maximum(known, own)
        age = age * (1 - own)
        hc = torch.maximum(state['hc'] * keep_owner.unsqueeze(-1), own)
        own4 = own.unsqueeze(-1)
        cc = state['cc'] * keep_owner[..., None, None] * (1 - own4) + own4 * c.unsqueeze(2)
        cpsi = state['cpsi'] * keep_owner[..., None, None] * (1 - own4) + own4 * psi.unsqueeze(2)
        L = state['L'] * keep_owner[..., None, None] * known.unsqueeze(-1)
        new = dict(state, L=L, known=known, age=age, hc=hc, cc=cc, cpsi=cpsi)
        return new, psi, join

    def join_hidden(self, e, inbox0, link0, alive, join, h_prev):
        """Initial hidden state: ``h_new^0 = phi_w(sum_l w_l psi_l)`` for joiners, else ``h_prev``.

        The weights are the consensus attention of the joiner over the
        messages it receives in round 0 (zero sum if it hears nobody).
        """
        s = self.scores(e, inbox0['c'], inbox0['psi'])
        mask = link0 * inbox0['alive'].unsqueeze(1) * alive.unsqueeze(-1)
        w = self.masked_weights(s, mask)                            # [B,i,l]
        h0 = self.phi_w(w @ inbox0['psi'])
        j = join.unsqueeze(-1)
        return j * h0 + (1 - j) * h_prev * alive.unsqueeze(-1)

    def initial_plan(self, state, e):
        """Brief step 2: ``L^(0) = alpha L^(K,prev) + (1 - alpha) g_theta(e_i, c_j, psi_j)``.

        Applied to rows whose (c_j, psi_j) agent i holds (direct contact);
        other held rows keep their previous logits.
        """
        B, N = e.shape[:2]
        parts = [e.unsqueeze(2).expand(B, N, N, e.shape[-1]), state['cc'], state['cpsi']]
        if self.id_dim:                                             # id of row j (--agent-id-embed)
            ids = self.id_embed(torch.arange(N, device=e.device))
            parts.append(ids.view(1, 1, N, -1).expand(B, N, N, self.id_dim))
        g_in = torch.cat(parts, -1)
        g = self.g_theta(g_in)                                      # [B,i,j,m]
        use = (state['known'] * state['hc']).unsqueeze(-1)
        L0 = use * (self.alpha * state['L'] + (1 - self.alpha) * g) + (1 - use) * state['L']
        return L0 * state['known'].unsqueeze(-1)

    def local(self, e):
        """``f_loc(e_i)`` (with the own id embedding under ``--agent-id-embed``) [B, N, m]."""
        if not self.id_dim:
            return self.f_loc(e)
        B, N = e.shape[:2]
        ids = self.id_embed(torch.arange(N, device=e.device)).view(1, N, -1).expand(B, N, self.id_dim)
        return self.f_loc(torch.cat([e, ids], -1))

    def round(self, state, e, alive, inbox, link, loc):
        """One consensus round (brief step 3) including join / relay / age bookkeeping.

        Args:
            state: Current state (``L`` = L^(k)).
            e: Encodings [B, N, hidden] (query of the attention).
            alive: [B, N] receivers' activity.
            inbox: Message of this round as received (after delay).
            link: [B, i, l] receive mask of this round (graph and drops).
            loc: f_loc(e) [B, N, m] (local term, own row only).

        Returns:
            Updated state (``L`` = L^(k+1)).
        """
        B, N = alive.shape
        # A message exists iff the link delivered it and the sender was active when sending.
        direct = link * inbox['alive'].unsqueeze(1) * alive.unsqueeze(-1)            # [B,i,l]
        mask = direct.unsqueeze(-1) * inbox['known'].unsqueeze(1)                    # [B,i,l,j]
        s = self.scores(e, inbox['c'], inbox['psi']).unsqueeze(-1)                   # [B,H,i,l,1]
        w = self.masked_weights(s, mask)                                             # [B,i,l,j]
        agg = torch.einsum('bilj,bljm->bijm', w, inbox['L'])                         # sum_l w_il L_l[j]
        has = (mask.sum(2) > 0).float()                                              # someone sent row j
        known_before = state['known']
        # Rows of senders heard directly (id, c, psi in the message).
        new_direct = direct * (1 - known_before)                                     # [B,i,j=l]
        new_relay = has * (1 - known_before) * (1 - new_direct)
        known = torch.clamp(known_before + direct + has, 0, 1)
        # Ages: direct contact -> 0; relayed copy -> min(own age, sender age + 1).
        sender_age = (inbox['age'] + self.age_inc).unsqueeze(1)                      # [B,1,l,j]
        relay_age = torch.where(mask > 0, sender_age, torch.full_like(mask, BIG_AGE)).amin(2)
        age = torch.where(has > 0, torch.minimum(state['age'] * known_before + BIG_AGE * (1 - known_before), relay_age),
                          state['age'])
        age = age * (1 - direct) * known
        # Cache of (c_j, psi_j) from direct messages.
        d4 = direct.unsqueeze(-1)
        cc = d4 * inbox['c'].unsqueeze(1) + (1 - d4) * state['cc']
        cpsi = d4 * inbox['psi'].unsqueeze(1) + (1 - d4) * state['cpsi']
        hc = torch.clamp(state['hc'] + direct, 0, 1)
        # Logit update. New direct rows start from null logits, new relayed rows from the average.
        nd, nr, hs = new_direct.unsqueeze(-1), new_relay.unsqueeze(-1), has.unsqueeze(-1)
        base = (1 - nd - nr) * state['L'] + nr * agg                                 # nd rows: 0
        L = hs * ((1 - self.eps) * base + self.eps * agg) + (1 - hs) * base
        eye = torch.eye(N, device=e.device).view(1, N, N, 1) * alive.view(B, N, 1, 1)
        L = (L + self.eps_loc * eye * loc.unsqueeze(2)) * known.unsqueeze(-1)
        return dict(state, L=L, known=known, age=age, cc=cc, cpsi=cpsi, hc=hc)

    def expire(self, state):
        """Drop rows whose age exceeds tau_exp (brief: leave = row expires after tau_exp steps)."""
        keep = state['known'] * (state['age'] <= self.tau_exp).float()
        k4 = keep.unsqueeze(-1)
        return dict(state, known=keep, age=state['age'] * keep, L=state['L'] * k4,
                    hc=state['hc'] * keep, cc=state['cc'] * k4, cpsi=state['cpsi'] * k4)

    @staticmethod
    def message(state, c, psi, alive):
        """The message every agent broadcasts in the current round: (id, c, psi, L) + row ages."""
        return dict(L=state['L'], known=state['known'], age=state['age'], c=c, psi=psi, alive=alive)

    def plan(self, state, T_r):
        """Brief step 4: ``P_i = softmax_row(L_i / T_r)`` and ``z_i = P_i[i, :]``."""
        P = F.softmax(state['L'] / T_r, dim=-1) * state['known'].unsqueeze(-1)
        idx = torch.arange(P.shape[1], device=P.device)
        z = P[:, idx, idx]                                                           # [B,N,m]
        return P, z
