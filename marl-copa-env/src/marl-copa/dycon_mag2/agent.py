"""Magnet2 agent (user 2026-12-14): a learned field grounded in the possible reward, no residual, an action-equivariant
A-QMIX head that reads only the field (plus the agent's memory).

Built on :class:`dycon_mag1.agent.Mag1Agent` (v5 entity machinery: encoder, v4 map with observe / freshest-wins merge,
claim rows over the 8 map slots with K = 3 rounds of attention averaging, importance copies u, GRU). Changes:

* **options** = the 8 map slots + 8 search sectors of the resource ring (:mod:`dycon_mag2.field2`);
* **learned value** ``A_io = R_io * 2 sigmoid(f_A(x_io))`` in ``[0, 2 R_io]``: ``R`` = the rule reward
  (:func:`field2.rule_rewards`), so an option the rules make worthless stays worthless (home for a free agent, a
  resource for a carrying one); ``f_A``'s last layer starts at 0 (A = R);
* **continuation** ``W_i = softplus(f_W(.)) >= 0`` (value after a delivery);
* **option value at point x**:
  resource ``g^T(x,e) (A + g^T(e,home) W) (1 - D) free``; home ``g^T(x,home) (A + W) carrying``;
  invader ``g^t_c(x) A (1 - D)`` if catchable before the breach; sector ``g^T(x,s) (A + g^T(s,home) W) free``;
  with ``g = gamma`` and the physics travel time T;
* **consensus = depletion**: ``D_ie = min(1, sum_{j != i} rho_ije P_i[j, e])`` over i's consensus copy of j's claim
  row, ``rho_ije = sigmoid(f_rho([T_je - T_ie, age_ij, c_i, c_j]))``; home exempt;
* **field** ``V_i(x) = tau log(1 + sum_o exp(v_io(x) / tau))`` (a zero "stay" option);
* **own claim row** (what teammates receive) ``= v_ie(p_i) / tau`` over the 8 slots;
* **coverage memory** ``cov_i [8]``: steps since each sector was seen (own disc, teammates' copies via psi);
  ``psi = [v4 psi (46); u (8); cov / cov_max (8)]`` (``assumptions.d_psi: 62``);
* **Q-head (no residual)**: ``Q_i(a) = MLP_q([h_i; phi_i(a)])``, one MLP shared over the 5 actions,
  ``phi_i(a) = [V(x_a^k) - V(x_0^k) for k in look_ks; (V(p + d u_a) - V(p - d u_a)) / (2 d) * 0.1; V(p) / 10]``:
  the action's identity enters only through the field, so actions differ only by the field.
Mode A only.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import NEG, empty_message
from dycon4 import tasks
from dycon5 import jobs
from dycon5.agent import V5Agent
from dycon_mag1 import field as field1
from dycon_mag1.agent import MAG1_STATE_KEYS, Mag1Agent, inv_softplus, mlp
from dycon_mag2 import field2

MAG2_STATE_KEYS = MAG1_STATE_KEYS + ('cov',)
D_PSI_MAG2 = tasks.D_PSI + tasks.N_LM + field2.N_SEC     # 62
N_TYPE = 6                                                # home, red, green, blue, invader, sector
N_FA = N_TYPE + 6 + 4 + tasks.N_HOLD                       # option features + skills/speed + held item


class Mag2Agent(Mag1Agent):
    """Parameter-shared Magnet2 policy (``cfg.mag2.enabled``); see the module docstring."""
    mag1 = False
    mag2 = True

    def __init__(self, cfg, dims):
        check_config(cfg)
        sent = cfg.assumptions.d_psi
        cfg.assumptions.d_psi = tasks.D_PSI
        try:
            V5Agent.__init__(self, cfg, dims)
        finally:
            cfg.assumptions.d_psi = sent
        g = cfg.mag2
        h, d_c = self.hidden, self.d_c
        self.d_psi = self.d_msg_psi = D_PSI_MAG2
        cons = self.consensus
        cons.key = nn.Linear(d_c + D_PSI_MAG2, cons.n_head * cons.dk)
        cons.d_psi = D_PSI_MAG2
        self.alpha, self.eps = float(cfg.consensus.alpha), float(cfg.consensus.eps)
        self.eps_loc = float(cfg.assumptions.eps_loc)
        self.gamma_f = float(g.gamma_field)
        self.look_ks = tuple(int(k) for k in g.look_ks)
        self.fd = float(g.fd_delta)
        self.ta, self.tb = float(g.travel_a), float(g.travel_b)
        self.sec_r, self.sec_reach = float(g.sector_r), float(g.sector_reach)
        self.cov_max = float(g.cov_max)
        from dycon.config import derived
        self.rho_o = float(derived(cfg).rho_o)
        self.lambda_field, self.lambda_int = float(g.lambda_field), float(g.lambda_int)
        self.q_detach_field = bool(g.get('q_detach_field', False))   # diagnostic: no Q-loss gradient into the field
        self.f_u = mlp(field1.N_ENT_FEAT, 64, 1, zero_last=True)                   # importance proposal (Mag1)
        self.f_A = mlp(N_FA, 64, 1, zero_last=True)                                 # value gate, A = R at start
        self.f_W = mlp(4 + tasks.N_HOLD + 2, 32, 1, zero_last=True)
        with torch.no_grad():
            self.f_W[-1].bias.fill_(inv_softplus(float(g.W_init)))
        self.f_rho = mlp(1 + 1 + 2 * d_c, 64, 1)                                   # depletion gate
        self.theta_tau = nn.Parameter(torch.tensor(inv_softplus(float(g.tau_f_init))))
        n_feat = len(self.look_ks) + 2
        self.q_mlp = mlp(h + n_feat, h, 1)                                          # shared over the actions
        del self.q_head
        self.collect = False
        self._stash = []                     # (own row logits [B,N,8], valid [B,N,8], V(p) [B,N]) per online step

    # ------------------------------------------------------------------ state
    def init_state(self, alive):
        st = super().init_state(alive)
        st['cov'] = torch.full((alive.shape[0], alive.shape[1], field2.N_SEC), self.cov_max, device=alive.device)
        return st

    def tau(self):
        return F.softplus(self.theta_tau) + 1e-3

    # -------------------------------------------------------------- coverage
    def cover_observe(self, cov, own, alive):
        """Ages + 1; sectors whose centre is within the observation radius (+ sector reach) of the agent reset."""
        cen = field2.sector_centres(self.sec_r, own.device)
        seen = ((own.unsqueeze(2) - cen).norm(dim=-1) < self.rho_o + self.sec_reach).float()
        cov = (cov + 1).clamp(max=self.cov_max) * (1 - seen)
        a = alive.unsqueeze(-1)
        return cov * a + self.cov_max * (1 - a)

    def cover_merge(self, cov, psi_in, direct, delay):
        """Freshest-wins merge of the senders' coverage copies (age + message delay)."""
        c_in = psi_in[..., tasks.D_PSI + tasks.N_LM:] * self.cov_max                 # [B,l,8]
        c_in = c_in + delay.view(-1, 1, 1).float()
        cand = torch.where(direct.unsqueeze(-1) > 0, c_in.unsqueeze(1), torch.full_like(c_in.unsqueeze(1), BIGC))
        return torch.minimum(cov, cand.amin(2)).clamp(max=self.cov_max)

    def importance_round(self, u, e, inbox, direct, prop, seen, alive):
        """Mag1's importance round, reading u from its slice of the longer psi."""
        cons = self.consensus
        psi_in = inbox['psi']
        u_in = psi_in[..., tasks.D_PSI:tasks.D_PSI + tasks.N_LM]
        info_in = tasks.map_from_psi(psi_in[..., :tasks.D_PSI], self.prm)[..., tasks.F_INFO]
        mask = direct.unsqueeze(-1) * info_in.unsqueeze(1)
        s = cons.scores(e, inbox['c'], psi_in).unsqueeze(-1)
        w = cons.masked_weights(s, mask)
        agg = torch.einsum('bile,ble->bie', w, u_in)
        has = (mask.sum(2) > 0).float()
        u = u + self.eps * has * (agg - u) + self.eps_loc * seen * (prop - u)
        return u * alive.unsqueeze(-1)

    def psi_of(self, own, hold, M, u, cov):
        return torch.cat([tasks.psi_from_map(own, hold, M, self.prm), u, cov / self.cov_max], -1)

    # ------------------------------------------------------------------ field
    def parts(self, st, M, u, cov, own, hold, c_raw, T_r):
        """Everything the field needs that does not depend on the evaluation point (agent i's knowledge)."""
        B, N = own.shape[:2]
        dev = own.device
        pos = M[..., tasks.F_X:tasks.F_Y + 1]                                        # [B,N,8,2]
        pres = jobs.slot_present(M)                                                  # [B,N,8] (home always)
        free = hold[..., 0]
        speed = c_raw[..., 3].clamp_min(0.05)
        R, R_sec = field2.rule_rewards(c_raw, free)
        R = R * pres
        cen = field2.sector_centres(self.sec_r, dev).view(1, 1, field2.N_SEC, 2).expand(B, N, -1, -1)
        # option features (8 slots + 8 sectors)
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
        agent = torch.cat([c_raw[..., :4], hold], -1).unsqueeze(2).expand(B, N, opt.shape[2], -1)
        x = torch.cat([typ.view(1, 1, -1, N_TYPE).expand(B, N, -1, -1), opt, agent], -1)
        gate = 2 * torch.sigmoid(self.f_A(x).squeeze(-1))                           # [B,N,16] in (0, 2)
        A, A_sec = R * gate[..., :tasks.N_LM], R_sec * gate[..., tasks.N_LM:]
        n_res = pres[..., 1:7].sum(-1, keepdim=True) / 6.0
        W = F.softplus(self.f_W(torch.cat([c_raw[..., :4], hold, n_res, cov.mean(-1, keepdim=True) / self.cov_max],
                                          -1)).squeeze(-1))                         # [B,N]
        # depletion from i's consensus copy of the teammates' claim rows
        avail = jobs.availability(self.job_mode, M, N, self.m)                       # [B,i,j,8]
        logits = torch.where(avail > 0, st['L'] / T_r, torch.full_like(st['L'], NEG))
        P = F.softmax(logits, -1) * st['known'].unsqueeze(-1)                       # [B,i,j,8]
        p_j = st['cpsi'][..., :2]
        cj = st['cc'] + 0.5 * st['hc'].unsqueeze(-1)
        sp_j = cj[..., 3].clamp_min(0.05)                                            # teammate's speed attribute
        d_je = (pos.unsqueeze(2) - p_j.unsqueeze(3)).norm(dim=-1)                   # [B,i,j,8]
        T_je = field2.travel_steps(d_je, reach, sp_j.unsqueeze(-1), self.ta, self.tb)
        dT = (T_je - T_ent.unsqueeze(2)) / 50.0
        xr = torch.cat([dT.unsqueeze(-1), (st['age'] / 3.0).view(B, N, N, 1, 1).expand(B, N, N, tasks.N_LM, 1),
                        c_raw.view(B, N, 1, 1, -1).expand(B, N, N, tasks.N_LM, -1),
                        cj.unsqueeze(3).expand(B, N, N, tasks.N_LM, -1)], -1)
        rho = torch.sigmoid(self.f_rho(xr).squeeze(-1))                             # [B,i,j,8]
        off = 1 - torch.eye(N, device=dev).view(1, N, N, 1)
        w = off * (st['known'] * st['hc']).unsqueeze(-1)
        D = (rho * P * w).sum(2).clamp(max=1.0)
        D = D.clone()
        D[..., tasks.HOME] = 0.0
        return dict(pos=pos, pres=pres, free=free, speed=speed, A=A, A_sec=A_sec, W=W, D=D, avail=avail,
                    cen=cen, reach=reach)

    def option_values(self, X, p):
        """``v [B,N,P,16]`` at points ``X [B,N,P,2]`` from the parts ``p`` of :meth:`parts`."""
        g = self.gamma_f
        sp = p['speed'].view(*p['speed'].shape, 1, 1)
        free = p['free'].view(*p['free'].shape, 1, 1)
        d = (X.unsqueeze(3) - p['pos'].unsqueeze(2)).norm(dim=-1)                   # [B,N,P,8]
        T = field2.travel_steps(d, p['reach'], sp, self.ta, self.tb)
        T_home = field2.travel_steps(p['pos'].norm(dim=-1), field2.REACH_HOME, p['speed'].unsqueeze(-1),
                                     self.ta, self.tb).unsqueeze(2)                  # [B,N,1,8]
        W = p['W'].view(*p['W'].shape, 1, 1)
        A, D, pres = p['A'].unsqueeze(2), p['D'].unsqueeze(2), p['pres'].unsqueeze(2)
        v = g ** T * (A + g ** T_home * W) * (1 - D) * free * pres                  # resources (free)
        home = g ** T[..., tasks.HOME] * (A[..., tasks.HOME] + W[..., 0]) * (1 - free[..., 0])
        tc = field2.intercept(X, p['pos'][..., tasks.INVADER, :], p['speed'], self.ta, self.tb)
        inv = torch.where(tc < field2.BIG, g ** tc, torch.zeros_like(tc)) * A[..., tasks.INVADER] * \
            (1 - D[..., tasks.INVADER]) * pres[..., tasks.INVADER]
        v = torch.cat([home.unsqueeze(-1), v[..., 1:7], inv.unsqueeze(-1)], -1)
        ds = (X.unsqueeze(3) - p['cen'].unsqueeze(2)).norm(dim=-1)
        Ts = field2.travel_steps(ds, self.sec_reach, sp, self.ta, self.tb)
        Ts_home = field2.travel_steps(p['cen'].norm(dim=-1), field2.REACH_HOME, p['speed'].unsqueeze(-1),
                                      self.ta, self.tb).unsqueeze(2)
        vs = g ** Ts * (p['A_sec'].unsqueeze(2) + g ** Ts_home * W) * free
        return torch.cat([v, vs], -1)

    def field_at(self, X, p):
        """``V [B,N,P]`` = tau log(1 + sum_o exp(v_o / tau))."""
        v = self.option_values(X, p)
        tau = self.tau()
        z = torch.cat([torch.zeros_like(v[..., :1]), v / tau], -1)
        return tau * torch.logsumexp(z, -1)

    def own_row(self, own, p):
        """Own claim row over the 8 slots: ``v_ie(p_i) / tau``."""
        v = self.option_values(own.unsqueeze(2), p)[:, :, 0, :tasks.N_LM]
        return v / self.tau()

    # -------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step: Mag1's consensus loop with the Mag2 field and the field-only Q-head."""
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the Magnet2 agent: ' + ', '.join(sorted(extra)))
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
        # field readout: look-ahead points, finite-difference points and the own position, in one evaluation
        nk = len(self.look_ks)
        la = field2.look_ahead(own, vel, c_raw[..., 3], self.look_ks)               # [B,N,5,nk,2]
        dirs = field2.DIRS.to(own.device).view(1, 1, 5, 2)
        fd = torch.stack([own.unsqueeze(2) + self.fd * dirs, own.unsqueeze(2) - self.fd * dirs], 3)   # [B,N,5,2,2]
        pts = torch.cat([la.reshape(B, N, 5 * nk, 2), fd.reshape(B, N, 10, 2), own.unsqueeze(2)], 2)
        Vp = self.field_at(pts, p)
        V_la = Vp[..., :5 * nk].view(B, N, 5, nk)
        V_fd = Vp[..., 5 * nk:5 * nk + 10].view(B, N, 5, 2)
        V_own = Vp[..., -1]
        dV = V_la - V_la[:, :, :1]                                                    # relative to "no force"
        grad = (V_fd[..., 0] - V_fd[..., 1]) / (2 * self.fd) * 0.1
        feat = torch.cat([dV, grad.unsqueeze(-1), (V_own / 10.0).view(B, N, 1, 1).expand(B, N, 5, 1)], -1)
        if self.q_detach_field:
            feat = feat.detach()
        q = self.q_mlp(torch.cat([h.unsqueeze(2).expand(B, N, 5, h.shape[-1]), feat], -1)).squeeze(-1) * a1
        idx = torch.arange(N, device=e.device)
        own_logits = st['L'][:, idx, idx]
        valid = avail[:, idx, idx]
        if self.collect and torch.is_grad_enabled():
            self._stash.append((own_logits, valid, V_own))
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


BIGC = 1e4


def mag2_losses(agent, b):
    """``(L_field, L_int, intent accuracy)`` from the stashed online steps.

    L_field: per-agent semi-gradient TD of the field at the own position, ``V(p_t) <- r_i,t + gamma V(p_t+1)``
    (Huber), with the per-agent reward ``r_ind`` of the window (pick-up 10 c, delivery 1, catch 4).
    """
    stash = agent._stash
    zero = torch.zeros((), device=b['alive'].device)
    V = torch.stack([s[2] for s in stash], 1)                                         # [B,T,N]
    T = V.shape[1]
    l_field = zero
    if 'r_ind' in b and T >= 2:
        r = b['r_ind'][:, :T - 1]
        al = b['alive'][:, :T - 1] * b['alive'][:, 1:T]
        target = r + agent.gamma_f * V[:, 1:].detach()
        err = F.smooth_l1_loss(V[:, :-1], target, reduction='none')
        l_field = (err * al).sum() / al.sum().clamp_min(1.0)
    logits, valid = stash[0][0], stash[0][1]
    label = b.get('intent_label')
    if label is None:
        return l_field, zero, zero
    alive0 = b['alive'][:, 0]
    lab = label.clamp_min(0)
    ok = (label >= 0).float() * alive0 * valid.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
    logp = torch.log_softmax(torch.where(valid > 0, logits, torch.full_like(logits, NEG)), -1)
    nll = -logp.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
    n = ok.sum().clamp_min(1.0)
    return l_field, (nll * ok).sum() / n, ((logp.argmax(-1) == lab).float() * ok).sum() / n


def check_config(cfg):
    """Refuse settings Magnet2 does not implement."""
    if cfg.obs.mode != 'A':
        raise ValueError('Magnet2 is implemented for observation mode A only')
    if str(cfg.v5.job_mode) != 'entity' or int(cfg.model.n_roles) != tasks.N_LM:
        raise ValueError('Magnet2 needs v5.job_mode: entity and model.n_roles: 8 (claims over the map slots)')
    if float(cfg.v4.get('lambda_job', 0.0)) > 0:
        raise ValueError('Magnet2: v4.lambda_job must be 0 (the own claim row comes from the field)')
    if int(cfg.assumptions.d_psi) != D_PSI_MAG2:
        raise ValueError('Magnet2 needs assumptions.d_psi = %d (v4 psi + importance + coverage)' % D_PSI_MAG2)
    if int(cfg.mag2.int_delay) % 4:
        raise ValueError('mag2.int_delay must be a multiple of 4 (window - 1)')
