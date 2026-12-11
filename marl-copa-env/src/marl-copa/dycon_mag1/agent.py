"""DyCon_Mag1 agent: MAGNET on the v5 entity-based machinery (docs/MAGNET_IMPLEMENTATION.md, sections 5.2-5.7).

Identical to :class:`dycon5.agent.V5Agent` in mode ``entity`` (encoder, v4 map with observe / freshest-wins merge, claim
rows = the v5 EB plan over the 8 map slots with warm start and K rounds of attention averaging, GRU) except:

* **importance copies** ``u_i[e]`` (carried state): proposal ``f_u(phi_ie) = 1 + tanh(MLP)`` (1 at initialisation),
  warm start ``alpha u_prev + (1 - alpha) f_u``, and per round
  ``u <- (1 - eps) u + eps sum_l w_il,e u_l[e] + eps_loc [e in view] (f_u - u)`` over the senders l that hold e,
  with the round's attention weights. ``u`` travels in psi (``psi = [v4 psi (46); u (8)]``, ``assumptions.d_psi: 54``);
* **personal field** ``Phi_i(x) = sum_e (claim_ie - a_ie) kappa(|x - p_e|)``, amplitudes
  ``a_ie = (prior_ie + s tanh(f_A(c_i, hold_i, phi_ie, prior_ie))) u_ie`` (skip prior of :func:`field.skip_prior`,
  ``f_A`` last layer 0), claim mass ``claim_ie = eta sum_{j != i, held} rho_ij P_i[j, e]``,
  ``rho_ij = sigmoid(f_rho(c_i, c_j, p_j - p_i, age_ij))`` (or 1, ``claim_form: congestion``);
* **own claim row from the field**, at the start and after every round: ``L_i[i, e] = -Phi_i(p_e) / tau_f``;
* **readout** ``Q_i(a) = -beta [Phi_i(p~_i(a)) - Phi_i(p~_i(0))] + gamma rho([h_i; dPhi_i; c_i; hold_i; t_breach])_a``
  with the ballistic look-ahead ``p~ = p + v t + 1/2 a_max t^2 u_a`` (:func:`field.look_ahead`);
* GRU input ``[e_i; a_prev; softmax(own row)]`` (v5's ``z``); no ``L_job``, no job exploration (``mag1.yaml``).

Q reads no message, no cached psi and no other agent's row directly: teammates reach the action only through Phi.
Mode A only.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import NEG, empty_message
from dycon4 import tasks
from dycon4.agent import PLAN_KEYS, V4_STATE_KEYS
from dycon5 import jobs
from dycon5.agent import V5Agent
from dycon_mag1 import field

MAG1_STATE_KEYS = V4_STATE_KEYS + ('u',)
D_PSI_MAG1 = tasks.D_PSI + tasks.N_LM             # 54: v4 psi + the importance copy


def inv_softplus(x):
    """``y`` with ``softplus(y) = x``."""
    return math.log(math.expm1(float(x)))


def mlp(din, dh, dout, zero_last=False):
    net = nn.Sequential(nn.Linear(din, dh), nn.ReLU(), nn.Linear(dh, dout))
    if zero_last:
        nn.init.zeros_(net[2].weight)
        nn.init.zeros_(net[2].bias)
    return net


class Mag1Agent(V5Agent):
    """Parameter-shared Mag1 policy (``cfg.mag1.enabled``); see the module docstring."""
    mag1 = True

    def __init__(self, cfg, dims):
        check_config(cfg)
        sent = cfg.assumptions.d_psi                  # 54 = what is sent (message-bytes metric); v5 builds with 46
        cfg.assumptions.d_psi = tasks.D_PSI
        try:
            super().__init__(cfg, dims)
        finally:
            cfg.assumptions.d_psi = sent
        g = cfg.mag1
        h, d_c, E = self.hidden, self.d_c, tasks.N_LM
        self.d_psi = self.d_msg_psi = D_PSI_MAG1
        cons = self.consensus                         # attention key reads [c; psi(54)]
        cons.key = nn.Linear(d_c + D_PSI_MAG1, cons.n_head * cons.dk)
        cons.d_psi = D_PSI_MAG1
        self.s1, self.s2 = float(g.sigma1), float(g.sigma2)
        self.t_look = float(g.t_look)
        self.amp_scale = float(g.amp_scale)
        self.congestion = str(g.claim_form) == 'congestion'
        self.gamma = 1.0 if bool(g.residual) else 0.0
        self.alpha, self.eps = float(cfg.consensus.alpha), float(cfg.consensus.eps)
        self.eps_loc = float(cfg.assumptions.eps_loc)
        self.lambda_res, self.lambda_int = float(g.lambda_res), float(g.lambda_int)
        F_ = field.N_ENT_FEAT
        self.f_u = mlp(F_, 64, 1, zero_last=True)                                  # importance proposal
        self.f_A = mlp(d_c + tasks.N_HOLD + F_ + 1, 64, 1, zero_last=True)          # amplitude correction
        self.f_rho = mlp(2 * d_c + 2 + 1, 64, 1)                                    # repulsion gate
        self.theta_eta = nn.Parameter(torch.tensor(inv_softplus(g.eta_init)))
        self.theta_tau = nn.Parameter(torch.tensor(inv_softplus(g.tau_f_init)))
        self.theta_beta = nn.Parameter(torch.tensor(inv_softplus(g.beta_init)))
        self.residual = mlp(h + 5 + d_c + tasks.N_HOLD + 1, h, self.na, zero_last=True)
        del self.q_head                                                             # the field readout replaces it
        self.collect = False                       # set by the learner patch around the online unroll
        self._stash = []                           # (rho [B,N,A], own row logits [B,N,E], valid [B,N,E]) per step

    # ------------------------------------------------------------------ state
    def init_state(self, alive):
        st = super().init_state(alive)
        st['u'] = torch.zeros(alive.shape[0], alive.shape[1], tasks.N_LM, device=alive.device)
        return st

    # ------------------------------------------------------------- the field
    def importance_proposal(self, phi):
        """``f_u(phi) = 1 + tanh(MLP(phi))`` ``[B, N, E]`` (1 at initialisation)."""
        return 1 + torch.tanh(self.f_u(phi).squeeze(-1))

    def amplitudes(self, c_raw, hold, phi, prior, u):
        """``a_ie = (prior + s tanh(f_A(.))) u_ie`` ``[B, N, E]``."""
        B, N, E = prior.shape
        x = torch.cat([c_raw.unsqueeze(2).expand(B, N, E, -1), hold.unsqueeze(2).expand(B, N, E, -1), phi,
                       prior.unsqueeze(-1) / 10.0], -1)
        return (prior + self.amp_scale * torch.tanh(self.f_A(x).squeeze(-1))) * u

    def claim_mass(self, st, c_raw, own, avail, T_r):
        """``eta sum_{j != i, held} rho_ij P_i[j, e]`` ``[B, N, E]`` from i's copy of the others' rows."""
        B, N = own.shape[:2]
        logits = torch.where(avail > 0, st['L'] / T_r, torch.full_like(st['L'], NEG))
        P = F.softmax(logits, -1) * st['known'].unsqueeze(-1)                       # [B,i,j,E]
        off = 1 - torch.eye(N, device=own.device).view(1, N, N)
        if self.congestion:
            rho = torch.ones(B, N, N, device=own.device)
        else:
            cj = st['cc'] + 0.5 * st['hc'].unsqueeze(-1)                            # cached c_j - 0.5 -> raw
            pj = st['cpsi'][..., :2]
            x = torch.cat([c_raw.unsqueeze(2).expand(B, N, N, -1), cj, pj - own.unsqueeze(2),
                           (st['age'] / 3.0).unsqueeze(-1)], -1)
            rho = torch.sigmoid(self.f_rho(x).squeeze(-1))
        w = rho * off * st['known'] * st['hc']                                       # rows with a cached (c, psi)
        return F.softplus(self.theta_eta) * torch.einsum('bij,bije->bie', w, P)

    def own_row(self, M, amp, claim, valid):
        """``-Phi_i(p_e) / tau_f`` at every entity ``[B, N, E]`` (0 where not valid)."""
        pos = M[..., tasks.F_X:tasks.F_Y + 1]
        phi_e = field.field_at(pos, pos, amp, claim, valid, self.s1, self.s2)
        tau = F.softplus(self.theta_tau) + 1e-3
        return -phi_e / tau * valid

    def set_own_row(self, st, row, alive):
        N = row.shape[1]
        eye = torch.eye(N, device=row.device).view(1, N, N, 1) * alive.view(*alive.shape, 1, 1)
        return dict(st, L=st['L'] * (1 - eye) + eye * row.unsqueeze(2))

    def importance_round(self, u, e, inbox, direct, prop, seen, alive):
        """One importance-averaging round per entity, with the round's attention (senders that hold e)."""
        cons = self.consensus
        psi_in = inbox['psi']
        u_in = psi_in[..., tasks.D_PSI:]                                             # [B,l,E]
        info_in = tasks.map_from_psi(psi_in[..., :tasks.D_PSI], self.prm)[..., tasks.F_INFO]   # [B,l,E]
        mask = direct.unsqueeze(-1) * info_in.unsqueeze(1)                           # [B,i,l,E]
        s = cons.scores(e, inbox['c'], psi_in).unsqueeze(-1)                         # [B,H,i,l,1]
        w = cons.masked_weights(s, mask)                                             # [B,i,l,E]
        agg = torch.einsum('bile,ble->bie', w, u_in)
        has = (mask.sum(2) > 0).float()
        u = u + self.eps * has * (agg - u) + self.eps_loc * seen * (prop - u)
        return u * alive.unsqueeze(-1)

    # -------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step (v5 EB's, with importance, field, own row from the field and the field readout)."""
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon_Mag1 agent: ' + ', '.join(sorted(extra)))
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
        M_prev = state['map']
        M = tasks.observe(M_prev, inp, prm, alive)
        # importance: warm start from the carried copy (entities known before), else the proposal
        phi = field.entity_features(M, own, prm)
        prop = self.importance_proposal(phi)
        known_before = M_prev[..., tasks.F_INFO]
        u = torch.where(known_before > 0, self.alpha * state['u'] + (1 - self.alpha) * prop, prop) * a1
        psi = torch.cat([tasks.psi_from_map(own, hold, M, prm), u], -1)
        st, psi, join = cons.prepare(state, e, c, alive, extra=psi)
        B, N = alive.shape
        tstep = state.get('tstep', torch.zeros(B, N, device=e.device))
        st['L'] = cons.initial_plan(st, e, jobs.features(self.job_mode, M, st['cpsi'], self.m))

        def field_parts(st_, M_, u_):
            avail_ = jobs.availability(self.job_mode, M_, N, self.m)
            valid_ = avail_[:, torch.arange(N), torch.arange(N)]                    # own availability [B,N,E]
            phi_ = field.entity_features(M_, own, prm)
            prior_ = field.skip_prior(c_raw, hold, valid_)
            amp_ = self.amplitudes(c_raw, hold, phi_, prior_, u_)
            claim_ = self.claim_mass(st_, c_raw, own, avail_, T_r)
            return avail_, valid_, amp_, claim_

        avail, valid, amp, claim = field_parts(st, M, u)
        st = self.set_own_row(st, self.own_row(M, amp, claim, valid), alive)
        loc = torch.zeros(B, N, self.m, device=e.device)                             # own row is set from the field
        msgs = []
        h0 = None
        seen = inp['seen']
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
                M = tasks.merge(M, inbox['psi'][..., :tasks.D_PSI], direct, obs['delay'], prm, alive)
            psi = torch.cat([tasks.psi_from_map(own, hold, M, prm), u], -1)
            avail, valid, amp, claim = field_parts(st, M, u)
            st = self.set_own_row(st, self.own_row(M, amp, claim, valid), alive)
            msgs.append(msg)
        if h0 is None:
            nobody = empty_message(B, N, self.m, self.d_c, self.d_psi, e.device)
            h0 = cons.join_hidden(e, nobody, torch.zeros(B, N, N, device=e.device), alive, join, state['h'])
        st = cons.expire(st)
        st = self.set_own_row(st, self.own_row(M, amp, claim, valid), alive)          # expiry clears nothing own
        if self.gru_reset_every > 0:
            cut = ((tstep > 0) & (torch.remainder(tstep, self.gru_reset_every) == 0)).float().unsqueeze(-1)
            h0 = h0 * (1 - cut)
        h = self.rnn(torch.cat([e, a_oh, state['z']], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        P, z = cons.plan(st, T_r, avail)
        z = z * a1
        # readout: descent of the own field along each force
        pts = field.look_ahead(own, obs['o'][..., 0:2] * a1, c_raw, self.t_look)       # [B,N,A,2]
        pos = M[..., tasks.F_X:tasks.F_Y + 1]
        Phi = field.field_at(pts, pos, amp, claim, valid, self.s1, self.s2)          # [B,N,A]
        dPhi = (Phi - Phi[..., :1]) * a1
        tb = field.breach_time(M, prm).unsqueeze(-1) / 50.0
        rho = self.residual(torch.cat([h, dPhi, c_raw, hold, tb], -1)) * a1
        q = -F.softplus(self.theta_beta) * dPhi + self.gamma * rho
        idx = torch.arange(N, device=e.device)
        own_logits = st['L'][:, idx, idx]
        if self.collect and torch.is_grad_enabled():
            self._stash.append((rho, own_logits, valid))
        job = torch.where(valid > 0, own_logits, torch.full_like(own_logits, NEG)).argmax(-1)
        _, targets = jobs.slot_taus(M, own)
        target = targets.gather(2, job.view(B, N, 1, 1).expand(B, N, 1, 2)).squeeze(2)
        new_state = dict(st, h=h, z=z, alive=alive, a=state['a'], map=M, u=u,
                         jseed=tasks.next_seed(state.get('jseed', torch.zeros(B, N, device=e.device))),
                         jeps=state.get('jeps', torch.zeros(B, N, device=e.device)), tstep=tstep + 1)
        aux = dict(P=P, z=z, own_logits=own_logits, known=st['known'], e=e, h=h,
                   target_logits=self.target_head(h, z, c), L=st['L'], target=target * a1,
                   job=torch.where(alive > 0, job, torch.full_like(job, -1)), replan=alive,
                   dPhi=dPhi, u=u, eta=F.softplus(self.theta_eta).detach())
        return q, new_state, msgs, aux


def mag1_losses(agent, b):
    """``(L_res, L_int, intent accuracy)`` from the stashed online steps and the window's intent labels."""
    stash = agent._stash
    alive0 = b['alive'][:, 0]
    rho = torch.stack([s[0] for s in stash])                                         # [T,B,N,A]
    l_res = rho.pow(2).sum(-1).mean()
    logits, valid = stash[0][1], stash[0][2]
    label = b.get('intent_label')
    zero = torch.zeros((), device=rho.device)
    if label is None:
        return l_res, zero, zero
    lab = label.clamp_min(0)
    ok = (label >= 0).float() * alive0 * valid.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
    logp = torch.log_softmax(torch.where(valid > 0, logits, torch.full_like(logits, NEG)), -1)
    nll = -logp.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
    n = ok.sum().clamp_min(1.0)
    l_int = (nll * ok).sum() / n
    acc = ((logp.argmax(-1) == lab).float() * ok).sum() / n
    return l_res, l_int, acc


def check_config(cfg):
    """Refuse settings Mag1 does not implement."""
    if cfg.obs.mode != 'A':
        raise ValueError('DyCon_Mag1 is implemented for observation mode A only')
    if str(cfg.v5.job_mode) != 'entity' or int(cfg.model.n_roles) != tasks.N_LM:
        raise ValueError('DyCon_Mag1 needs v5.job_mode: entity and model.n_roles: 8 (claims over the map slots)')
    if float(cfg.v4.get('lambda_job', 0.0)) > 0:
        raise ValueError('DyCon_Mag1: v4.lambda_job must be 0 (the own claim row comes from the field)')
    if int(cfg.v4.get('replan_every', 1)) != 1 or bool(cfg.v4.get('replan_on_events', False)):
        raise ValueError('DyCon_Mag1: the consensus-timing switches are not implemented')
    if int(cfg.assumptions.d_psi) != D_PSI_MAG1:
        raise ValueError('DyCon_Mag1 needs assumptions.d_psi = %d (v4 psi + the importance copy)' % D_PSI_MAG1)
    if int(cfg.mag1.int_delay) % 4:
        raise ValueError('mag1.int_delay must be a multiple of 4 (window - 1)')
