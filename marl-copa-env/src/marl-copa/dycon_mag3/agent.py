"""Magnet3 agent (user, 2026-12-16): the action comes ONLY from a learned field that must be correct.

Built on :class:`dycon_mag2.agent.Mag2Agent` (Mag2 itself stays frozen). The field keeps Mag2's structure in reward
units (options = 8 map slots + 8 search sectors; value ``gamma^T (A + gamma^T_home W) (1 - D) pres``; soft max over the
options). Changes, from the Mag2 failure analysis (r_evals/mag2_field_20261214/diag):

* **learned ingredients**, each with a calibration label (training only, from the simulator in hindsight):
  presence ``pres_hat = pres_map * sigmoid(f_P)`` (label: the landmark is still at the remembered position), arrival
  time ``T = T_physics * (1 + 0.5 tanh(f_T))`` (label: steps until the slot was actually reached), depletion ``D``
  (Mag2's consensus copies x learned rho; label: a teammate reached the slot first), continuation ``W`` and the sector
  search value (max-backup TD only);
* **gate floor**: ``A = R (floor + (2 - floor) sigmoid(f_A))``, so a rewarded option keeps at least ``floor * R``;
* the ingredients read the map, the **memory** (previous GRU state, projected), the **consensus** (claim-row copies,
  learned map merge :class:`dycon42.lmerge.LearnedMerge`, importance and coverage copies) and the agent's own skills;
* **stock Q-head on the field only**: ``Q_i = MLP(phi_i(a) for the 5 actions)`` -> 5 values; phi = field differences
  at the look-ahead points, the field slope along a, V(p)/10. No h: the memory acts only through the field;
* **losses** (:func:`mag3_losses`): QMIX L_TD + lambda_cal (L_pres + L_T + L_who) + lambda_fmax L_fmax + lambda_map
  L_map. NO intent loss on the field (the Mag2 collapse), no v4 plan losses on the own row (it IS the field).

``L_fmax``: ``V(p_t) <- max(r_t + gamma V_{t+1}(p_{t+1}), gamma max_a V_t(x_a^1))``: the realised step, or the best
one-step move under the same field, so the field does not learn the value of a near-random behaviour policy.
Mode A only.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import NEG, empty_message
from dycon4 import tasks
from dycon5 import jobs
from dycon_mag1 import field as field1
from dycon_mag1.agent import mlp
from dycon_mag2 import field2
from dycon_mag2.agent import BIGC, MAG2_STATE_KEYS, N_FA, N_TYPE, Mag2Agent
from dycon42.lmerge import LearnedMerge, map_loss

MAG3_STATE_KEYS = MAG2_STATE_KEYS
D_H = 8                    # memory features given to every ingredient head
T_SPAN = 0.5               # arrival-time correction factor in [1 - T_SPAN, 1 + T_SPAN]
PRES_TOL = 0.1             # a remembered landmark counts as still there within this distance of its true position


class Mag3Agent(Mag2Agent):
    """Parameter-shared Magnet3 policy (``cfg.mag3.enabled``); see the module docstring."""
    mag2 = False
    mag3 = True

    def __init__(self, cfg, dims):
        super().__init__(cfg, dims)
        check_config(cfg)
        g = cfg.mag3
        h = self.hidden
        self.floor = float(g.gate_floor)
        self.lambda_cal, self.lambda_fmax, self.lambda_map = float(g.lambda_cal), float(g.lambda_fmax), \
            float(g.lambda_map)
        nf = N_FA + D_H
        self.h_proj = nn.Linear(h, D_H)
        self.f_A = mlp(nf, 64, 1, zero_last=True)
        p0 = (1 - self.floor) / (2 - self.floor)                     # gate = 1 (A = R) at initialisation
        self.f_P = mlp(nf, 64, 1, zero_last=True)
        self.f_T = mlp(nf, 64, 1, zero_last=True)                     # physics travel time at initialisation
        with torch.no_grad():
            self.f_A[-1].bias.fill_(math.log(p0 / (1 - p0)))
            self.f_P[-1].bias.fill_(3.0)                              # trust the map at initialisation (0.95)
        self.lmerge = LearnedMerge()
        self.n_feat = len(self.look_ks) + 2
        del self.q_mlp
        self.q_head5 = mlp(5 * self.n_feat, h, 5)                     # stock head: field features only
        self._h_prev = None

    # ------------------------------------------------------------------ field
    def parts(self, st, M, u, cov, own, hold, c_raw, T_r):
        """Mag2's parts with the learned ingredients (memory from ``self._h_prev``, set by :meth:`forward_step`)."""
        B, N = own.shape[:2]
        dev = own.device
        pos = M[..., tasks.F_X:tasks.F_Y + 1]
        pres = jobs.slot_present(M)
        free = hold[..., 0]
        speed = c_raw[..., 3].clamp_min(0.05)
        R, R_sec = field2.rule_rewards(c_raw, free)
        R = R * pres
        cen = field2.sector_centres(self.sec_r, dev).view(1, 1, field2.N_SEC, 2).expand(B, N, -1, -1)
        d_ent = (pos - own.unsqueeze(2)).norm(dim=-1)
        reach = torch.full((tasks.N_LM,), field2.REACH_RES, device=dev)
        reach[tasks.HOME], reach[tasks.INVADER] = field2.REACH_HOME, field2.REACH_INV
        T_ent = field2.travel_steps(d_ent, reach, speed.unsqueeze(-1), self.ta, self.tb)
        d_sec = (cen - own.unsqueeze(2)).norm(dim=-1)
        T_sec = field2.travel_steps(d_sec, self.sec_reach, speed.unsqueeze(-1), self.ta, self.tb)
        typ = torch.zeros(tasks.N_LM + field2.N_SEC, N_TYPE, device=dev)
        for k, col in enumerate(field2.COLOUR_OF_SLOT):
            typ[k, 0 if k == tasks.HOME else 4 if k == tasks.INVADER else 1 + col] = 1
        typ[tasks.N_LM:, 5] = 1
        age = M[..., tasks.F_AGE] / self.prm.age_scale * M[..., tasks.F_INFO]
        opt = torch.stack([
            torch.cat([pres, torch.ones_like(cov)], -1),
            torch.cat([age, cov / self.cov_max], -1),
            torch.cat([d_ent, d_sec], -1),
            torch.cat([T_ent, T_sec], -1) / 50.0,
            torch.cat([R, R_sec], -1) / 10.0,
            torch.cat([u, torch.ones_like(cov)], -1)], -1)                          # [B,N,16,6]
        n_opt = opt.shape[2]
        agent = torch.cat([c_raw[..., :4], hold], -1).unsqueeze(2).expand(B, N, n_opt, -1)
        h_prev = self._h_prev if self._h_prev is not None else own.new_zeros(B, N, self.hidden)
        mem = self.h_proj(h_prev).unsqueeze(2).expand(B, N, n_opt, D_H)
        x = torch.cat([typ.view(1, 1, -1, N_TYPE).expand(B, N, -1, -1), opt, agent, mem], -1)
        gate = self.floor + (2 - self.floor) * torch.sigmoid(self.f_A(x).squeeze(-1))
        A, A_sec = R * gate[..., :tasks.N_LM], R_sec * gate[..., tasks.N_LM:]
        p_keep = torch.sigmoid(self.f_P(x[..., :tasks.N_LM, :]).squeeze(-1))         # [B,N,8]
        home1 = torch.zeros(tasks.N_LM, device=dev)
        home1[tasks.HOME] = 1
        pres_hat = home1 + (1 - home1) * pres * p_keep
        corr = 1 + T_SPAN * torch.tanh(self.f_T(x).squeeze(-1))                    # [B,N,16]
        n_res = pres[..., 1:7].sum(-1, keepdim=True) / 6.0
        W = F.softplus(self.f_W(torch.cat([c_raw[..., :4], hold, n_res, cov.mean(-1, keepdim=True) / self.cov_max],
                                          -1)).squeeze(-1))
        # depletion from i's consensus copy of the teammates' claim rows (Mag2)
        avail = jobs.availability(self.job_mode, M, N, self.m)
        logits = torch.where(avail > 0, st['L'] / T_r, torch.full_like(st['L'], NEG))
        P = F.softmax(logits, -1) * st['known'].unsqueeze(-1)
        p_j = st['cpsi'][..., :2]
        cj = st['cc'] + 0.5 * st['hc'].unsqueeze(-1)
        sp_j = cj[..., 3].clamp_min(0.05)
        d_je = (pos.unsqueeze(2) - p_j.unsqueeze(3)).norm(dim=-1)
        T_je = field2.travel_steps(d_je, reach, sp_j.unsqueeze(-1), self.ta, self.tb)
        dT = (T_je - T_ent.unsqueeze(2)) / 50.0
        xr = torch.cat([dT.unsqueeze(-1), (st['age'] / 3.0).view(B, N, N, 1, 1).expand(B, N, N, tasks.N_LM, 1),
                        c_raw.view(B, N, 1, 1, -1).expand(B, N, N, tasks.N_LM, -1),
                        cj.unsqueeze(3).expand(B, N, N, tasks.N_LM, -1)], -1)
        rho = torch.sigmoid(self.f_rho(xr).squeeze(-1))
        off = 1 - torch.eye(N, device=dev).view(1, N, N, 1)
        w = off * (st['known'] * st['hc']).unsqueeze(-1)
        D = (rho * P * w).sum(2).clamp(max=1.0)
        D = torch.cat([torch.zeros_like(D[..., :1]), D[..., 1:]], -1)                # home exempt
        return dict(pos=pos, pres=pres_hat, free=free, speed=speed, A=A, A_sec=A_sec, W=W, D=D, avail=avail,
                    cen=cen, reach=reach, corr=corr, T_own=T_ent * corr[..., :tasks.N_LM], p_keep=p_keep,
                    pres_map=pres)

    def option_values(self, X, p):
        """Mag2's option values with the learned arrival-time correction ``corr``."""
        g = self.gamma_f
        sp = p['speed'].view(*p['speed'].shape, 1, 1)
        free = p['free'].view(*p['free'].shape, 1, 1)
        corr_e, corr_s = p['corr'][..., :tasks.N_LM].unsqueeze(2), p['corr'][..., tasks.N_LM:].unsqueeze(2)
        d = (X.unsqueeze(3) - p['pos'].unsqueeze(2)).norm(dim=-1)
        T = field2.travel_steps(d, p['reach'], sp, self.ta, self.tb) * corr_e
        T_home = field2.travel_steps(p['pos'].norm(dim=-1), field2.REACH_HOME, p['speed'].unsqueeze(-1),
                                     self.ta, self.tb).unsqueeze(2)
        W = p['W'].view(*p['W'].shape, 1, 1)
        A, D, pres = p['A'].unsqueeze(2), p['D'].unsqueeze(2), p['pres'].unsqueeze(2)
        v = g ** T * (A + g ** T_home * W) * (1 - D) * free * pres
        home = g ** T[..., tasks.HOME] * (A[..., tasks.HOME] + W[..., 0]) * (1 - free[..., 0])
        tc = field2.intercept(X, p['pos'][..., tasks.INVADER, :], p['speed'], self.ta, self.tb)
        inv = torch.where(tc < field2.BIG, g ** tc, torch.zeros_like(tc)) * A[..., tasks.INVADER] * \
            (1 - D[..., tasks.INVADER]) * pres[..., tasks.INVADER]
        v = torch.cat([home.unsqueeze(-1), v[..., 1:7], inv.unsqueeze(-1)], -1)
        ds = (X.unsqueeze(3) - p['cen'].unsqueeze(2)).norm(dim=-1)
        Ts = field2.travel_steps(ds, self.sec_reach, sp, self.ta, self.tb) * corr_s
        Ts_home = field2.travel_steps(p['cen'].norm(dim=-1), field2.REACH_HOME, p['speed'].unsqueeze(-1),
                                      self.ta, self.tb).unsqueeze(2)
        vs = g ** Ts * (p['A_sec'].unsqueeze(2) + g ** Ts_home * W) * free
        return torch.cat([v, vs], -1)

    # -------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step: Mag2's consensus loop with the learned merge, the Mag3 field and the stock Q-head."""
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the Magnet3 agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        a1 = alive.unsqueeze(-1)
        c_raw = obs['c'] * a1
        c = (obs['c'] - 0.5) * a1
        a_oh = F.one_hot(state['a'], self.na).float()
        enc_in = dict(obs, o=obs['o'] * a1)
        e = self.encoder(enc_in, c if self.c_in_encoder else torch.zeros_like(c), a_oh) * a1
        cons, prm = self.consensus, self.prm
        inp = tasks.local_inputs(obs, self.mode, alive)
        own, hold = inp['own'], inp['hold']
        vel = obs['o'][..., 0:2] * a1
        self._h_prev = state['h']
        M_prev = state['map']
        M = tasks.observe(M_prev, inp, prm, alive)
        cov = self.cover_observe(state['cov'], own, alive)
        phi = field1.entity_features(M, own, prm)
        prop = self.importance_proposal(phi)
        known_before = M_prev[..., tasks.F_INFO]
        u = torch.where(known_before > 0, self.alpha * state['u'] + (1 - self.alpha) * prop, prop) * a1
        psi = self.psi_of(own, hold, M, u, cov)
        st, psi, join = cons.prepare(state, e, c, alive, extra=psi)
        B, N = alive.shape
        tstep = state.get('tstep', torch.zeros(B, N, device=e.device))
        st['L'] = cons.initial_plan(st, e, jobs.features(self.job_mode, M, st['cpsi'], self.m))
        p = self.parts(st, M, u, cov, own, hold, c_raw, T_r)
        st = self.set_own_row(st, self.own_row(own, p), alive)
        loc = torch.zeros(B, N, self.m, device=e.device)
        msgs, h0, seen = [], None, inp['seen']
        map_soft = None
        for k in range(self.K):
            msg = cons.message(st, c, psi, alive)
            past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
            inbox = cons.select_inbox(msg, past, obs['delay'])
            if k == 0:
                h0 = cons.join_hidden(e, inbox, obs['links'][:, 0], alive, join, state['h'])
            st = cons.round(st, e, alive, inbox, obs['links'][:, k], loc)
            direct = obs['links'][:, k] * inbox['alive'].unsqueeze(1) * a1
            u = self.importance_round(u, e, inbox, direct, prop, seen, alive)
            if self.share_map:
                M = self.lmerge(M, inbox['psi'][..., :tasks.D_PSI], direct, obs['delay'], prm, alive)
                map_soft = self.lmerge.soft
            cov = self.cover_merge(cov, inbox['psi'], direct, obs['delay']) * a1 + self.cov_max * (1 - a1)
            psi = self.psi_of(own, hold, M, u, cov)
            p = self.parts(st, M, u, cov, own, hold, c_raw, T_r)
            st = self.set_own_row(st, self.own_row(own, p), alive)
            msgs.append(msg)
        if h0 is None:
            nobody = empty_message(B, N, self.m, self.d_c, self.d_psi, e.device)
            h0 = cons.join_hidden(e, nobody, torch.zeros(B, N, N, device=e.device), alive, join, state['h'])
        st = cons.expire(st)
        st = self.set_own_row(st, self.own_row(own, p), alive)
        if self.gru_reset_every > 0:
            cut = ((tstep > 0) & (torch.remainder(tstep, self.gru_reset_every) == 0)).float().unsqueeze(-1)
            h0 = h0 * (1 - cut)
        h = self.rnn(torch.cat([e, a_oh, state['z']], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        avail = p['avail']
        P, z = cons.plan(st, T_r, avail)
        z = z * a1
        nk = len(self.look_ks)
        la = field2.look_ahead(own, vel, c_raw[..., 3], self.look_ks)               # [B,N,5,nk,2]
        dirs = field2.DIRS.to(own.device).view(1, 1, 5, 2)
        fd = torch.stack([own.unsqueeze(2) + self.fd * dirs, own.unsqueeze(2) - self.fd * dirs], 3)
        pts = torch.cat([la.reshape(B, N, 5 * nk, 2), fd.reshape(B, N, 10, 2), own.unsqueeze(2)], 2)
        Vp = self.field_at(pts, p)
        V_la = Vp[..., :5 * nk].view(B, N, 5, nk)
        V_fd = Vp[..., 5 * nk:5 * nk + 10].view(B, N, 5, 2)
        V_own = Vp[..., -1]
        dV = V_la - V_la[:, :, :1]
        grad = (V_fd[..., 0] - V_fd[..., 1]) / (2 * self.fd) * 0.1
        feat = torch.cat([dV, grad.unsqueeze(-1), (V_own / 10.0).view(B, N, 1, 1).expand(B, N, 5, 1)], -1)
        q = self.q_head5(feat.reshape(B, N, 5 * self.n_feat)) * a1
        idx = torch.arange(N, device=e.device)
        own_logits = st['L'][:, idx, idx]
        valid = avail[:, idx, idx]
        if self.collect and torch.is_grad_enabled():
            self._stash.append(dict(V_own=V_own, V_next1=V_la[..., 0].max(-1)[0], alive=alive,
                                    p_keep=p['p_keep'], pres_map=p['pres_map'], M=M, T_own=p['T_own'], D=p['D'],
                                    map_soft=map_soft))
        job = torch.where(valid > 0, own_logits, torch.full_like(own_logits, NEG)).argmax(-1)
        _, targets = jobs.slot_taus(M, own)
        target = targets.gather(2, job.view(B, N, 1, 1).expand(B, N, 1, 2)).squeeze(2)
        new_state = dict(st, h=h, z=z, alive=alive, a=state['a'], map=M, u=u, cov=cov,
                         jseed=tasks.next_seed(state.get('jseed', torch.zeros(B, N, device=e.device))),
                         jeps=state.get('jeps', torch.zeros(B, N, device=e.device)), tstep=tstep + 1)
        aux = dict(P=P, z=z, own_logits=own_logits, known=st['known'], e=e, h=h,
                   target_logits=self.target_head(h, z, c), L=st['L'], target=target * a1,
                   job=torch.where(alive > 0, job, torch.full_like(job, -1)), replan=alive,
                   V=V_own * alive, dV=dV, W=p['W'], tau_f=self.tau().detach())
        return q, new_state, msgs, aux


def _bce(p, y, msk):
    p = p.clamp(1e-4, 1 - 1e-4)
    return (F.binary_cross_entropy(p, y, reduction='none') * msk).sum() / msk.sum().clamp_min(1.0)


def mag3_losses(agent, b):
    """``dict`` of the Mag3 field losses from the stashed online steps and the window's labels.

    fmax: max-backup field TD with the per-agent reward ``r_ind``; pres: BCE of the presence head on remembered
    landmarks (label: still within PRES_TOL of the true position); T: Huber of the corrected arrival time (/10) of the
    slot reached first after the window start; who: BCE of the depletion D on slots some agent reached first;
    map: :func:`dycon42.lmerge.map_loss`.
    """
    S = agent._stash
    zero = torch.zeros((), device=b['alive'].device)
    out = dict(fmax=zero, pres=zero, T=zero, who=zero, map=zero)
    if not S:
        return out
    T = len(S)
    if 'r_ind' in b and T >= 2:
        g = agent.gamma_f
        tot, n = zero, zero
        for t in range(T - 1):
            realised = b['r_ind'][:, t] + g * S[t + 1]['V_own'].detach()
            greedy = g * S[t]['V_next1'].detach()
            target = torch.maximum(realised, greedy)
            al = S[t]['alive'] * S[t + 1]['alive']
            tot = tot + (F.smooth_l1_loss(S[t]['V_own'], target, reduction='none') * al).sum()
            n = n + al.sum()
        out['fmax'] = tot / n.clamp_min(1.0)
    if 'lm_alive' in b:
        tot, n = zero, zero
        for t, s in enumerate(S):
            Mi = s['M']
            true_pos = b['e'][:, t, :tasks.N_LM, :2].unsqueeze(1)                        # [B,1,8,2]
            near = ((Mi[..., tasks.F_X:tasks.F_Y + 1] - true_pos).norm(dim=-1) < PRES_TOL).float()
            y = (b['lm_alive'][:, t].unsqueeze(1) * near)[..., 1:]
            msk = (s['pres_map'][..., 1:] > 0).float() * s['alive'].unsqueeze(-1)
            p = s['p_keep'][..., 1:].clamp(1e-4, 1 - 1e-4)
            tot = tot + (F.binary_cross_entropy(p, y, reduction='none') * msk).sum()
            n = n + msk.sum()
        out['pres'] = tot / n.clamp_min(1.0)
        if S[-1]['map_soft'] is not None:
            out['map'] = map_loss([(s['map_soft'], s['alive']) for s in S], b['e'], b['lm_alive'])
    s0 = S[0]
    if 'arr_slot' in b:
        slot, tau = b['arr_slot'], b['arr_tau'].float()                                  # [B,N]
        ok = (slot > 0).float() * s0['alive']
        T_k = s0['T_own'].gather(-1, slot.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        out['T'] = (F.smooth_l1_loss(T_k / 10.0, tau / 10.0, reduction='none') * ok).sum() / ok.sum().clamp_min(1.0)
    if 'first_by' in b:
        fb = b['first_by']                                                               # [B,8]
        Nn = s0['alive'].shape[1]
        me = torch.arange(Nn, device=fb.device).view(1, Nn, 1)
        y = ((fb.unsqueeze(1) >= 0) & (fb.unsqueeze(1) != me)).float()[..., 1:]         # [B,N,7]
        msk = (fb.unsqueeze(1) >= 0).float()[..., 1:] * (s0['pres_map'][..., 1:] > 0).float() * \
            s0['alive'].unsqueeze(-1)
        out['who'] = _bce(s0['D'][..., 1:], y, msk)
    return out


def check_config(cfg):
    """Refuse settings Magnet3 does not implement (Mag2's checks ran in Mag2Agent.__init__)."""
    if float(cfg.mag2.get('lambda_int', 0.0)) > 0:
        raise ValueError('Magnet3: mag2.lambda_int must be 0 (the intent loss on the field caused the Mag2 collapse)')
    if float(cfg.mag2.get('lambda_field', 0.0)) > 0:
        raise ValueError('Magnet3: mag2.lambda_field must be 0 (on-policy field TD; Mag3 uses mag3.lambda_fmax)')
    if any(bool(cfg.loss.get(k, False)) for k in ('use_acc', 'use_mi', 'use_coh')):
        raise ValueError('Magnet3: the v4 plan losses (use_acc / use_mi / use_coh) act on the field: switch them off')
    if int(cfg.mag2.look_ks[0]) != 1:
        raise ValueError('Magnet3: mag2.look_ks must start with 1 (L_fmax uses the one-step look-ahead)')
    if not 0.0 < float(cfg.mag3.gate_floor) < 1.0:
        raise ValueError('mag3.gate_floor must be in (0, 1)')
