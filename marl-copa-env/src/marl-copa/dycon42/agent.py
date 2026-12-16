"""DyCon v4.2 agent: consensus on per-agent belief rows with softmax certainty and max fusion (user, 2026-12-11/12).

Design: docs/DYCON42_FEASIBILITY.md (revisions 1-2). v5 FL with the plan layer replaced:

* every agent holds a **claim row**: for each agent j it knows, the latent job it believes j does, its certainty p
  (softmax probability at T = 1) and the claimant (:mod:`dycon42.belief`);
* round 0 (local data only): own proposal ``l_self = pi_self(e_i, h_prev, z_prev)``, teammates
  ``l_ij = pi_pred(e_i, p_j - p_i, hold_j, c_j, previous claim, age)``; fused with the held, age-discounted claims;
* rounds: claims are sent and **fused per agent by the maximum** (``p * gamma**age``); in rounds 1..K-2 the agent
  responds: ``l_ii = l_self + Delta_self(e_i, h_prev, t, tau_t, ctx_i(t), held own claim)`` (not cumulative), and its
  own new claim competes with a teammate's directive; the last round only announces;
* **dynamic rounds (standard)**: an agent sends in a round only if its row changed in the previous one; the step's
  consensus ends when nobody sends (cap ``consensus.K``). ``v42.fixed_rounds: true``: every agent sends every round;
* **public decoder** ``D(t, psi_j, M_i)``: job t of agent j -> one entry of i's map, from data every holder has;
* act: own job = the diagonal claim; ``Q_i = MLP([h_i; onehot a_i; tau_i; ctx_i(a_i)])``,
  ``ctx_i(t)`` = attention from (t, its entry, e_i) over the teammates' claims (job, p, decoded target, entry, priority bit,
  held item); GRU input ``[e_i; a_prev; onehot(job_prev)]``.

Messages are detached between agents (claims are discrete; caches are inputs). Losses (training only, :func:`v42_losses`):
``L_job = CE(l_ii, pi*_i)`` at round 0 and after the responses, ``pi*_i = softmax(V_i(t | ctx_i(t)) / beta)``;
``L_pred = CE(l_ij^0, pi*_j)`` on pairs where i heard j directly in the step (pi*_j travels with j's latest
message); ``L_int`` (Mag1's intent label).
Mode A only.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import empty_message
from dycon4 import tasks
from dycon4.agent import V4_STATE_KEYS
from dycon5 import jobs
from dycon5.agent import V5Agent
from dycon42 import belief
from dycon42.lmerge import LearnedMerge

V42_STATE_KEYS = V4_STATE_KEYS
D_PSI_V42 = tasks.D_PSI + 1                 # 47: v4 psi + the per-step priority
PRIO_SALT = 6                              # hash salt of the priority (0..m: job exploration, 7: next seed)
D_CTX = 32
P_EPS = 0.01                               # a response re-issues the own claim only if p moved more than this


def mlp(din, dh, dout):
    return nn.Sequential(nn.Linear(din, dh), nn.ReLU(), nn.Linear(dh, dout))


class PublicDecoder(nn.Module):
    """``D(t, psi_j, M_i)``: latent job t of agent j -> one entry of holder i's map (pointer, straight-through).

    Query ``W_q [emb_t; hold_j]``; key ``W_k [info, present, x - x_j, y - y_j, age / 10, |p - p_j|, onehot_k]``. Only
    the holder's map and j's cached position / held item are used, so any agent can decode any teammate's job.
    """
    def __init__(self, m, d=32):
        super().__init__()
        self.m, self.d = m, d
        self.emb = nn.Embedding(m, 16)
        self.q = nn.Linear(16 + tasks.N_HOLD, d)
        self.k = nn.Linear(6 + tasks.N_LM, d)

    def forward(self, M, ref, hold):
        """Decode every job for reference agents ``R``.

        Args:
            M: Holder maps ``[B, N, 8, 5]``.
            ref: Reference positions ``[B, N, R, 2]`` (p_j as held by i; R = N teammates or 1 = self).
            hold: Reference held item ``[B, N, R, 4]``.

        Returns:
            ``(w_st [B,N,R,m,8], w_soft [B,N,R,m,8], slot [B,N,R,m] long)``: straight-through pointer (hard forward),
            soft weights, hard entry index.
        """
        B, N, R = ref.shape[:3]
        E = tasks.N_LM
        pos = M[..., tasks.F_X:tasks.F_Y + 1]                                                  # [B,N,8,2]
        rel = pos.unsqueeze(2) - ref.unsqueeze(3)                                              # [B,N,R,8,2]
        info = M[..., tasks.F_INFO].unsqueeze(2).expand(B, N, R, E)
        pres = M[..., tasks.F_PRES].unsqueeze(2).expand(B, N, R, E)
        age = (M[..., tasks.F_AGE] / 10.0).unsqueeze(2).expand(B, N, R, E)
        onehot = torch.eye(E, device=M.device).view(1, 1, 1, E, E).expand(B, N, R, E, E)
        keys = self.k(torch.cat([info.unsqueeze(-1), pres.unsqueeze(-1), rel, age.unsqueeze(-1),
                                 rel.norm(dim=-1, keepdim=True), onehot], -1))                 # [B,N,R,8,d]
        jobs_ = self.emb.weight.view(1, 1, 1, self.m, -1).expand(B, N, R, self.m, 16)
        qry = self.q(torch.cat([jobs_, hold.unsqueeze(3).expand(B, N, R, self.m, tasks.N_HOLD)], -1))   # [B,N,R,m,d]
        s = torch.einsum('bnrtd,bnrkd->bnrtk', qry, keys) / math.sqrt(self.d)
        known = jobs.slot_present(M).view(B, N, 1, 1, E)
        s = torch.where(known > 0, s, torch.full_like(s, -1e9))
        w = F.softmax(s, -1)
        slot = w.argmax(-1)
        hard = F.one_hot(slot, E).to(w.dtype)
        w_st = hard + w - w.detach() if torch.is_grad_enabled() else hard
        return w_st, w, slot


class V42LatentAgent(V5Agent):
    """Parameter-shared v42 policy (``cfg.v42.enabled``); see the module docstring."""
    v42 = True
    N_SLOT = tasks.N_LM                        # entry one-hot width (v42: + 1 for "no map entry", the scout ring)

    def __init__(self, cfg, dims):
        check_config(cfg)
        sent = cfg.assumptions.d_psi                  # 47 = what is sent; v5 builds with v4's 46
        cfg.assumptions.d_psi = tasks.D_PSI
        try:
            super().__init__(cfg, dims)
        finally:
            cfg.assumptions.d_psi = sent
        g = cfg.v42
        h, m, d_c = self.hidden, self.m, self.d_c
        self.d_psi = self.d_msg_psi = D_PSI_V42
        self.consensus.d_psi = D_PSI_V42
        self.fixed_rounds = bool(g.fixed_rounds)
        self.gamma_age = float(g.gamma_age)
        self.beta = float(g.beta)
        self.lambda_job6, self.lambda_pred, self.lambda_int = float(g.lambda_job), float(g.lambda_pred), float(g.lambda_int)
        del self.decoder                                                          # v5's private decoder
        self.pub = PublicDecoder(m)
        self.pi_self = mlp(h + h + m, h, m)
        self.pi_pred = mlp(h + 2 + tasks.N_HOLD + d_c + m + 1 + 1, h, m)
        self.d_tok = m + 1 + tasks.TAU_DIM + self.N_SLOT + 1 + tasks.N_HOLD
        self.ctx_q = nn.Linear(m + self.N_SLOT + h, D_CTX)
        self.ctx_k = nn.Linear(self.d_tok, D_CTX)
        self.ctx_v = nn.Linear(self.d_tok, D_CTX)
        self.delta = mlp(h + h + m + tasks.TAU_DIM + D_CTX + m + 2, h, 1)
        nn.init.zeros_(self.delta[2].weight)                                      # Delta_self = 0 at initialisation
        nn.init.zeros_(self.delta[2].bias)
        self.q_head = nn.Sequential(nn.Linear(h + m + tasks.TAU_DIM + D_CTX, h), nn.ReLU(), nn.Linear(h, self.na))
        self.exchange_claims = bool(g.get('exchange_claims', True))   # false: arm noCons (own proposals only)
        self.lambda_map = float(g.get('lambda_map', 0.0))
        self.lmerge = LearnedMerge() if str(g.get('map_merge', 'freshest')) == 'learned' else None
        self.collect = False                       # set by the learner patch around the online unroll
        self._stash = []

    # ------------------------------------------------------------------ state
    def init_state(self, alive):
        st = super().init_state(alive)
        B, N = alive.shape
        st['L'] = torch.zeros(B, N, N, self.m + 2, device=alive.device)
        st['cpsi'] = torch.zeros(B, N, N, D_PSI_V42, device=alive.device)
        return st

    # ------------------------------------------------------------- helpers
    def job_mask(self, M, st, own, hold):
        """``[B, i, j, m]`` jobs holder i may claim for agent j (1 = allowed), or None (latent jobs: all allowed)."""
        return None

    @staticmethod
    def _masked(x, msk):
        return x if msk is None else x.masked_fill(msk <= 0, -1e9)

    def own_decode(self, M, own, hold, C=None, st=None):
        """Own jobs: ``(tau [B,N,m,5], w_st, w_soft [B,N,m,8], slot [B,N,m], target [B,N,m,2])``."""
        w_st, w, slot = self.pub(M, own.unsqueeze(2), hold.unsqueeze(2))
        w_st, w, slot = w_st[:, :, 0], w[:, :, 0], slot[:, :, 0]
        pos = M[..., tasks.F_X:tasks.F_Y + 1]
        target = w_st @ pos                                                                     # [B,N,m,2]
        known = (w_st * jobs.slot_present(M).unsqueeze(2)).sum(-1)
        age = (w_st * M[..., tasks.F_AGE].unsqueeze(2)).sum(-1)
        tau = jobs.tau_of(target, known, age, own.unsqueeze(2).expand_as(target))
        return tau, w_st, w, slot, target

    def mate_tokens(self, C, st, M, own, prio):
        """Teammate tokens ``[B, i, j, d_tok]`` + mask from holder i's claims (no gradient: received information)."""
        with torch.no_grad():
            B, N = own.shape[:2]
            m = self.m
            a, p, src, ver, valid = belief.decode(C, m)
            hold_j = st['cpsi'][..., 2:2 + tasks.N_HOLD]
            sl, tgt, known, age = self.mate_targets(a, st, M)
            tau = jobs.tau_of(tgt, known, age, own.unsqueeze(2).expand_as(tgt))
            prio_j = st['cpsi'][..., tasks.D_PSI]
            higher = (prio_j > prio.unsqueeze(-1)).float()
            tok = torch.cat([F.one_hot(a, m).float() * valid.unsqueeze(-1), p.unsqueeze(-1), tau,
                             F.one_hot(sl, self.N_SLOT).float(), higher.unsqueeze(-1), hold_j], -1)
            off = 1 - torch.eye(N, device=own.device).view(1, N, N)
            mask = valid.float() * off * st['hc']
            return tok * mask.unsqueeze(-1), mask, sl

    def mate_targets(self, a, st, M):
        """Holder i's decoding of j's claimed job ``a [B,i,j]``: ``(entry, target [..,2], known, age)`` per (i, j)."""
        B, N = a.shape[:2]
        p_j = st['cpsi'][..., :2]
        hold_j = st['cpsi'][..., 2:2 + tasks.N_HOLD]
        _, _, slot = self.pub(M, p_j, hold_j)                                                   # [B,i,j,m]
        sl = slot.gather(-1, a.unsqueeze(-1)).squeeze(-1)                                       # [B,i,j]
        pos = M[..., tasks.F_X:tasks.F_Y + 1]                                                   # [B,i,8,2]
        tgt = torch.gather(pos.unsqueeze(2).expand(B, N, N, tasks.N_LM, 2), 3,
                           sl.view(B, N, N, 1, 1).expand(B, N, N, 1, 2)).squeeze(3)
        known = jobs.slot_present(M).gather(-1, sl.view(B, N, N))
        age = M[..., tasks.F_AGE].gather(-1, sl.view(B, N, N))
        return sl, tgt, known, age

    def context(self, e, slot_own, tok, mask):
        """``ctx_i(t) [B, N, m, D_CTX]``: attention from (t, its entry, e_i) over the teammate tokens."""
        B, N = e.shape[:2]
        m = self.m
        q_in = torch.cat([torch.eye(m, device=e.device).view(1, 1, m, m).expand(B, N, m, m),
                          F.one_hot(slot_own, self.N_SLOT).float(), e.unsqueeze(2).expand(B, N, m, e.shape[-1])], -1)
        q = self.ctx_q(q_in)                                                                    # [B,N,m,d]
        k, v = self.ctx_k(tok), self.ctx_v(tok)                                                 # [B,N,N,d]
        s = torch.einsum('bntd,bnjd->bntj', q, k) / math.sqrt(D_CTX)
        mk = mask.unsqueeze(2)                                                                  # [B,N,1,N]
        w = F.softmax(torch.where(mk > 0, s, torch.full_like(s, -1e9)), -1) * mk
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
        return torch.einsum('bntj,bnjd->bntd', w, v)

    def pred_features(self, e, st, own, C_held):
        """``[B, i, j, F]`` inputs of pi_pred: e_i, p_j - p_i, hold_j, c_j (cached), previous claim, age."""
        B, N = own.shape[:2]
        a, p, src, ver, valid = belief.decode(C_held, self.m)
        rel = st['cpsi'][..., :2] - own.unsqueeze(2)
        hold_j = st['cpsi'][..., 2:2 + tasks.N_HOLD]
        prev = F.one_hot(a, self.m).float() * valid.unsqueeze(-1)
        return torch.cat([e.unsqueeze(2).expand(B, N, N, e.shape[-1]), rel, hold_j, st['cc'], prev, p.unsqueeze(-1),
                          (st['age'] / 10.0).unsqueeze(-1)], -1)

    def fuse_with(self, C, age, new_C, new_valid, prio_self):
        """Fuse every held claim with one new candidate table (same holder): ``(C, age)``."""
        m = self.m
        ha, hp, hs, hv, hval = belief.decode(C, m)
        na, np_, ns, nv, nval = belief.decode(new_C, m)
        nval = nval & new_valid
        tie = prio_self.unsqueeze(-1).expand_as(hp)
        st_ = lambda x, y: torch.stack([x, y], -1)   # noqa: E731
        a, p, src, ver, ag, val = belief.fuse(st_(hp, np_ * nval), st_(ha, na), st_(hs, torch.where(nval, ns, -1)),
                                              st_(hv, nv), st_(age, torch.zeros_like(age)), st_(hval, nval),
                                              st_(tie, tie), self.gamma_age)
        return belief.encode(a, p, src, ver, val, m), torch.where(val, ag, age * 0)

    # -------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step of every agent (see the module docstring)."""
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon v4.2 agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        a1 = alive.unsqueeze(-1)
        c = (obs['c'] - 0.5) * a1
        a_oh = F.one_hot(state['a'], self.na).float()
        enc_in = dict(obs, o=obs['o'] * a1)
        e = self.encoder(enc_in, c if self.c_in_encoder else torch.zeros_like(c), a_oh) * a1
        cons, prm, m = self.consensus, self.prm, self.m
        B, N = alive.shape
        dev = e.device
        idx = torch.arange(N, device=dev)
        eye = torch.eye(N, device=dev).view(1, N, N)
        inp = tasks.local_inputs(obs, self.mode, alive)
        own, hold = inp['own'], inp['hold']
        M = tasks.observe(state['map'], inp, prm, alive)
        jseed = state.get('jseed', torch.zeros(B, N, device=dev))
        jeps = state.get('jeps', torch.zeros(B, N, device=dev))
        tstep = state.get('tstep', torch.zeros(B, N, device=dev))
        prio = tasks.hash_uniform(jseed, PRIO_SALT) * alive
        psi = torch.cat([tasks.psi_from_map(own, hold, M, prm), prio.unsqueeze(-1)], -1)
        st, psi, join = cons.prepare(state, e, c, alive, extra=psi)
        keep = (1 - ((1 - alive) + join)).clamp(0, 1)
        st['age'] = (state['age'] + 1) * state['known'] * keep.unsqueeze(-1) * st['known']   # claim ages (own too)
        h_prev, z_prev = state['h'], state['z']
        # ---- round 0: own proposal + predictions of the teammates (local data only)
        C = st['L']
        jm = self.job_mask(M, st, own, hold)                                                   # None (latent) or [B,i,j,m]
        l_self = self._masked(self.pi_self(torch.cat([e, h_prev, z_prev], -1)), None if jm is None else jm[:, idx, idx])
        l_pred = self._masked(self.pi_pred(self.pred_features(e, st, own, C)), jm)            # [B,N,N,m]
        ell0 = torch.where(eye.unsqueeze(-1) > 0, l_self.unsqueeze(2).expand(B, N, N, m), l_pred)
        prob0 = F.softmax(ell0.detach(), -1)
        p0, a0 = prob0.max(-1)
        explored = torch.zeros(B, N, dtype=torch.bool, device=dev)
        if self.job_explore:
            av_own = torch.ones(B, N, m, device=dev) if jm is None else jm[:, idx, idx]
            a_own = jobs.explore(av_own, a0[:, idx, idx], jseed, jeps)
            explored = (tasks.hash_uniform(jseed, 0) < jeps) & (alive > 0)
            a0 = torch.where(eye > 0, a_own.unsqueeze(-1).expand(B, N, N), a0)
            p0 = torch.where((eye > 0) & explored.unsqueeze(-1), torch.ones_like(p0), p0)
        prop_valid = ((eye > 0) | ((st['hc'] * st['known']) > 0)) & (alive.unsqueeze(-1) > 0)
        src_i = idx.view(1, N, 1).expand(B, N, N)
        new_C = belief.encode(a0, p0, src_i, torch.zeros_like(p0), prop_valid, m)
        C, st['age'] = self.fuse_with(C, st['age'], new_C, prop_valid, prio)
        C0 = C                                                                                 # pre-consensus table
        own_p0 = p0[:, idx, idx]
        l_final = l_self
        # ---- rounds
        msgs, h0 = [], None
        sending = alive.clone()
        rounds_used = torch.zeros(B, device=dev)
        delay = obs['delay'].view(B, 1, 1).float()
        heard = torch.zeros(B, N, N, device=dev)                     # i heard j directly in some round of the step
        for k in range(self.K):
            msg = dict(L=C, known=st['known'], age=st['age'], c=c, psi=psi, alive=alive * sending)
            past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
            inbox = cons.select_inbox(msg, past, obs['delay'])
            link = obs['links'][:, k]
            if k == 0:
                h0 = cons.join_hidden(e, inbox, obs['links'][:, 0], alive, join, h_prev)
            rounds_used = rounds_used + (msg['alive'].sum(-1) > 0).float()
            direct = link * inbox['alive'].unsqueeze(1) * a1                                  # [B,i,l]
            heard = torch.maximum(heard, direct)
            C_old, age_old = C, st['age']
            # candidates: the held claim + the claims of every direct sender
            ha, hp, hs, hv, hval = belief.decode(C, m)                                         # [B,i,j]
            ra, rp, rs, rv, rval = belief.decode(inbox['L'], m)                               # [B,l,j]
            rval = rval.unsqueeze(1) & (direct.unsqueeze(-1) > 0)                              # [B,i,l,j]
            if not self.exchange_claims:
                rval = torch.zeros_like(rval)
            rage = inbox['age'].unsqueeze(1) + delay.unsqueeze(-1)
            tie_r = inbox['psi'][..., tasks.D_PSI].view(B, 1, N, 1).expand(B, N, N, N)
            cat = lambda h_, r_: torch.cat([h_.unsqueeze(-1), r_.transpose(2, 3)], -1)   # noqa: E731
            exp = lambda x: x.unsqueeze(1).expand(B, N, N, N)   # noqa: E731
            fa, fp, fs, fv, fage, fval = belief.fuse(
                cat(hp, exp(rp) * rval), cat(ha, exp(ra)), cat(hs, torch.where(rval, exp(rs), -1)), cat(hv, exp(rv)),
                cat(st['age'], rage.expand(B, N, N, N)), cat(hval, rval),
                cat(prio.unsqueeze(-1).expand(B, N, N), tie_r), self.gamma_age)
            C = belief.encode(fa, fp, fs, fv, fval, m)
            st['age'] = torch.where(fval, fage, torch.zeros_like(fage))
            # bookkeeping of the senders (as v4's round): caches, known rows, map merge
            d4 = direct.unsqueeze(-1)
            st['cc'] = d4 * inbox['c'].unsqueeze(1) + (1 - d4) * st['cc']
            st['cpsi'] = d4 * inbox['psi'].unsqueeze(1) + (1 - d4) * st['cpsi']
            st['hc'] = torch.clamp(st['hc'] + direct, 0, 1)
            st['known'] = torch.clamp(st['known'] + direct + fval.float(), 0, 1)
            if self.share_map:
                M = (self.lmerge or tasks.merge)(M, inbox['psi'][..., :tasks.D_PSI], direct, obs['delay'], prm, alive)
                psi = torch.cat([tasks.psi_from_map(own, hold, M, prm), prio.unsqueeze(-1)], -1)
            # response (rounds 1..K-2): own claim from l_self + Delta_self, competing with a teammate's directive
            if 1 <= k <= self.K - 2:
                l_final = self.respond(e, h_prev, C, st, M, own, hold, prio, l_self)
                pr, ar = F.softmax(l_final.detach(), -1).max(-1)
                diag = eye > 0
                # a new own claim only when it says something new: another job, or a certainty that moved by more
                # than P_EPS, or the held diagonal is a teammate's directive (then the own claim competes with it)
                ha_, hp_, hs_, _, hval_ = belief.decode(C, m)
                same = hval_[:, idx, idx] & (hs_[:, idx, idx] == idx.view(1, N)) & (ha_[:, idx, idx] == ar) & \
                    ((hp_[:, idx, idx] - pr).abs() <= P_EPS)
                resp_valid = diag & (alive.unsqueeze(-1) > 0) & ~explored.unsqueeze(-1) & ~same.unsqueeze(-1)
                rC = belief.encode(ar.unsqueeze(-1).expand(B, N, N), pr.unsqueeze(-1).expand(B, N, N), src_i,
                                   torch.full_like(p0, float(k + 1)), resp_valid, m)
                C, st['age'] = self.fuse_with(C, st['age'], rC, resp_valid, prio)
            if self.fixed_rounds:
                sending = alive
            else:
                sending = alive * belief.changed(C, st['age'], C_old, age_old).float()
            msgs.append(msg)
        if h0 is None:
            nobody = empty_message(B, N, m, self.d_c, D_PSI_V42, dev)
            h0 = cons.join_hidden(e, nobody, torch.zeros(B, N, N, device=dev), alive, join, h_prev)
        st['L'] = C
        st = cons.expire(st)
        C = st['L']
        if self.gru_reset_every > 0:
            cut = ((tstep > 0) & (torch.remainder(tstep, self.gru_reset_every) == 0)).float().unsqueeze(-1)
            h0 = h0 * (1 - cut)
        # ---- the committed job: the diagonal claim
        fa, fp, fs, fv, fval = belief.decode(C, m)
        own_ok = fval[:, idx, idx]
        job = torch.where(own_ok, fa[:, idx, idx], l_final.argmax(-1))
        h = self.rnn(torch.cat([e, a_oh, z_prev], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        z = F.one_hot(job, m).float() * a1
        tau_all, w_st, w_soft, slot_own, targets = self.own_decode(M, own, hold, C, st)        # [B,N,m,...]
        tok, tmask, _ = self.mate_tokens(C, st, M, own, prio)
        ctx = self.context(e, slot_own, tok, tmask)                                             # [B,N,m,d]
        pick = job.view(B, N, 1, 1)
        tau = tau_all.gather(2, pick.expand(B, N, 1, tau_all.shape[-1])).squeeze(2) * a1
        ctx_a = ctx.gather(2, pick.expand(B, N, 1, D_CTX)).squeeze(2)
        q = self.q_head(torch.cat([h, z, tau, ctx_a], -1))
        target = targets.gather(2, pick.expand(B, N, 1, 2)).squeeze(2)
        if self.collect and torch.is_grad_enabled():
            with torch.no_grad():
                eyem = torch.eye(m, device=dev).view(1, 1, m, m).expand(B, N, m, m)
                xin = torch.cat([h.unsqueeze(2).expand(B, N, m, h.shape[-1]), eyem, tau_all * a1.unsqueeze(-1), ctx], -1)
                V = self.q_head(xin).max(-1)[0]                                                 # [B,N,m]
                jm_end = self.job_mask(M, st, own, hold)
                V = self._masked(V, None if jm_end is None else jm_end[:, idx, idx])
                pi_star = F.softmax(V / self.beta, -1)
            pred_mask = (prop_valid & (eye == 0)).float() * heard * alive.unsqueeze(1) * alive.unsqueeze(-1)
            self._stash.append(dict(l_self=l_self, l_final=l_final, l_pred=l_pred, pred_mask=pred_mask,
                                    pi_star=pi_star, w_soft=w_soft, alive=alive,
                                    rounds_mean=rounds_used.mean().detach(),
                                    map_soft=self.lmerge.soft if self.lmerge is not None and self.share_map else None))
        # ---- aux (learner compatibility + v42 recording)
        P = F.one_hot(fa, m).float() * (fp * fval).unsqueeze(-1)
        aux = dict(P=P, z=z, own_logits=l_final, known=st['known'], e=e, h=h, target_logits=self.target_head(h, z, c),
                   L=P, target=target * a1, job=torch.where(alive > 0, job, torch.full_like(job, -1)), replan=alive,
                   rounds=rounds_used, explored=explored.float())
        with torch.no_grad():
            tables = []
            for CC in (C0, C):
                ta, tp, ts, tv, tval = belief.decode(CC, m)
                _, _, sl = self.mate_tokens(CC, st, M, own, prio)
                sl = torch.where(eye > 0, slot_own.gather(-1, ta[:, idx, idx].unsqueeze(-1)).expand(B, N, N), sl)
                sl = torch.where(sl >= tasks.N_LM, torch.full_like(sl, -1), sl)                # v42 scout: no entry
                tables.append((torch.where(tval, ta, -1), torch.where(eye > 0, torch.ones_like(tp), tp) * tval,
                               ts, torch.where(tval, sl, -1)))
            aux.update(claim_job=torch.stack([t[0] for t in tables], 1), claim_p=torch.stack([t[1] for t in tables], 1),
                       claim_src=torch.stack([t[2] for t in tables], 1), claim_slot=torch.stack([t[3] for t in tables], 1),
                       own_soft=torch.stack([own_p0, fp[:, idx, idx]], 1))
        new_state = dict(st, h=h, z=z, alive=alive, a=state['a'], map=M, jseed=tasks.next_seed(jseed), jeps=jeps,
                         tstep=tstep + 1)
        return q, new_state, msgs, aux

    def respond(self, e, h_prev, C, st, M, own, hold, prio, l_self):
        """``l_self + Delta_self(t)`` [B, N, m] from the current claims (not cumulative: idempotent)."""
        B, N = own.shape[:2]
        m = self.m
        idx = torch.arange(N, device=own.device)
        with torch.no_grad():
            tau_all, _, _, slot_own, _ = self.own_decode(M, own, hold, C, st)
        tok, mask, _ = self.mate_tokens(C, st, M, own, prio)
        ctx = self.context(e, slot_own, tok, mask)
        a, p, src, ver, valid = belief.decode(C, m)
        da, dp, ds = a[:, idx, idx], p[:, idx, idx], src[:, idx, idx]
        other = ((ds >= 0) & (ds != idx.view(1, N))).float()
        held = torch.cat([F.one_hot(da, m).float() * valid[:, idx, idx].unsqueeze(-1).float(), dp.unsqueeze(-1),
                          other.unsqueeze(-1)], -1)
        x = torch.cat([e.unsqueeze(2).expand(B, N, m, e.shape[-1]), h_prev.unsqueeze(2).expand(B, N, m, h_prev.shape[-1]),
                       torch.eye(m, device=own.device).view(1, 1, m, m).expand(B, N, m, m), tau_all, ctx,
                       held.unsqueeze(2).expand(B, N, m, held.shape[-1])], -1)
        jm = self.job_mask(M, st, own, hold)
        return self._masked(l_self + self.delta(x).squeeze(-1), None if jm is None else jm[:, idx, idx])


def v42_losses(agent, b):
    """``(L_job, L_pred, L_int, intent accuracy)`` from the stashed online steps and the window's intent labels."""
    stash = agent._stash
    zero = torch.zeros((), device=b['a'].device)
    if not stash:
        return zero, zero, zero, zero
    l_job, l_pred = zero, zero

    def ce_allowed(tg, lg):
        """CE restricted to the jobs allowed in ``lg`` (v42 masks unavailable jobs with -1e9; the target may come from
        another view of the map): target renormalised on them; ``(ce, ok)``, ok = some target mass is allowed."""
        allowed = (lg > -1e8).float()
        t = tg * allowed
        mass = t.sum(-1, keepdim=True)
        t = t / mass.clamp_min(1e-9)
        ce = -(t * F.log_softmax(lg, -1) * allowed).sum(-1)
        return ce, (mass.squeeze(-1) > 1e-6).float()

    for s in stash:
        al = s['alive']
        tgt = s['pi_star']
        for lg in (s['l_self'], s['l_final']):
            ce, ok = ce_allowed(tgt, lg)
            l_job = l_job + (ce * al * ok).sum() / (al * ok).sum().clamp_min(1.0)
        # pi*_j as received by i: [B,i,j,m]
        tj = tgt.unsqueeze(1).expand_as(s['l_pred'])
        ce, ok = ce_allowed(tj, s['l_pred'])
        msk = s['pred_mask'] * ok
        l_pred = l_pred + (ce * msk).sum() / msk.sum().clamp_min(1.0)
    T = len(stash)
    l_job, l_pred = l_job / (2 * T), l_pred / T
    label = b.get('intent_label')
    if label is None:
        return l_job, l_pred, zero, zero
    s0 = stash[0]
    alive0 = s0['alive']
    lab = label.clamp_min(0)
    ok = (label >= 0).float() * alive0
    pj = F.softmax(s0['l_final'], -1)                                                    # [B,N,m]
    w = s0['w_soft'].gather(-1, lab.view(*lab.shape, 1, 1).expand(*lab.shape, pj.shape[-1], 1)).squeeze(-1)
    lik = (pj * w).sum(-1)
    n = ok.sum().clamp_min(1.0)
    l_int = (-torch.log(lik + 1e-6) * ok).sum() / n
    acc = ((s0['w_soft'].argmax(-1).gather(-1, pj.argmax(-1, keepdim=True)).squeeze(-1) == lab).float() * ok).sum() / n
    return l_job, l_pred, l_int, acc


def check_config(cfg):
    """Refuse settings v42 does not implement."""
    if cfg.obs.mode != 'A':
        raise ValueError('DyCon v4.2 is implemented for observation mode A only')
    if str(cfg.v5.job_mode) != 'latent':
        raise ValueError('DyCon v4.2 needs v5.job_mode: latent (fully latent jobs)')
    if int(cfg.model.n_roles) < 2:
        raise ValueError('DyCon v4.2 needs model.n_roles >= 2 latent jobs')
    if str(cfg.v42.get('jobs', 'latent')) not in ('latent', 'explicit'):
        raise ValueError('v42.jobs must be latent or explicit')
    if str(cfg.v42.get('jobs', 'latent')) == 'explicit' and int(cfg.model.n_roles) != tasks.N_JOBS:
        raise ValueError('DyCon v4.2 (v42.jobs: explicit) needs model.n_roles = %d (the v4 jobs)' % tasks.N_JOBS)
    if float(cfg.v4.get('lambda_job', 0.0)) > 0:
        raise ValueError('DyCon v4.2: v4.lambda_job must be 0 (v42 has its own job loss, v42.lambda_job)')
    if int(cfg.v4.get('replan_every', 1)) != 1 or bool(cfg.v4.get('replan_on_events', False)):
        raise ValueError('DyCon v4.2: the v4 consensus-timing switches are not used (v42 has dynamic rounds)')
    if int(cfg.assumptions.d_psi) != D_PSI_V42:
        raise ValueError('DyCon v4.2 needs assumptions.d_psi = %d (v4 psi + the priority)' % D_PSI_V42)
    if int(cfg.v42.int_delay) % 4:
        raise ValueError('v42.int_delay must be a multiple of 4 (window - 1)')
