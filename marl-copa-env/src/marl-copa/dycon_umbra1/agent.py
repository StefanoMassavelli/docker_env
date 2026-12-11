"""DyCon_Umbra1 agent: UMBRA-lite V0 (docs/UMBRA_IMPLEMENTATION.md sections 5, 7, 9).

Per step, for every agent i (local inputs only):

1. ``e_i`` = v4's local encoder; own map ``M_i`` updated from the own view (:func:`dycon4.tasks.observe`);
2. **Price-Student** ``lambda_i^(0)(k) = softplus(S([phi_ik; e_i]))`` for the priced map slots k = 1..7 known in M_i
   (0 elsewhere);
3. K radio rounds (v4's channel: links, drops, delay 0-2): every agent sends ``psi = [v4 psi (46); lambda (8)]``;
   maps are merged freshest-wins (v4), and per slot k the price is averaged over i and the senders heard in this round
   that hold k: ``lambda_i(k) <- (lambda_i(k) + sum_l lambda_l(k)) / (1 + |N_k(i)|)`` (equal weights: the senders'
   degrees are not in the message, so the design's Metropolis-Hastings weights are replaced by this row-stochastic
   average; it still contracts disagreement on a connected graph);
4. GRU ``h_i = GRU([e_i; onehot(previous target)], h_i)``;
5. 12 candidates (:mod:`dycon_umbra1.candidates`), entity-pointer
   ``Q_i(e) = <W_q [h_i; c_i], W_k f(phi_ie)> / sqrt(d) + b(phi_ie)``, price-adjusted ``u~_i(e) = Q_i(e) - lambda_i(e)``
   (masked to valid candidates). The learner may replace ``lambda`` by the teacher's prices (``price_override``).

The policy (install patch) takes epsilon-greedy over valid targets, runs the claim round, and the navigator turns the
post-claim target into one of the 5 forces. Mode A only.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import PlanConsensus
from dycon.modules.encoder import LocalEncoder
from dycon4 import tasks
from dycon_umbra1 import candidates as C
from dycon_umbra1.claim import resolve

NEG = -1e9
UMBRA_STATE_KEYS = ('h', 'a', 'alive', 'z', 'map', 'tstep')
D_PSI_UMBRA = tasks.D_PSI + tasks.N_LM
N_SLOT_FEAT = 5 + 4                               # Mag1's entity features (type, avail, age, distance, t_breach)


class Umbra1Agent(nn.Module):
    """Parameter-shared UMBRA-lite V0 policy (``cfg.umbra1.enabled``); see the module docstring."""
    umbra1 = True

    def __init__(self, cfg, dims):
        super().__init__()
        check_config(cfg)
        h = cfg.model.hidden
        self.cfg_u = cfg.umbra1
        self.mode = cfg.obs.mode
        self.na = C.E                               # options = candidate targets
        self.m = 1                                  # message placeholder column (no plan)
        self.d_c = dims['attribute_dim']
        self.d_psi = self.d_msg_psi = D_PSI_UMBRA
        self.K = cfg.consensus.K
        self.hidden = h
        self.share_map = bool(cfg.v4.get('share_map', True))
        self.prm = tasks.MapParams.from_cfg(cfg)
        self.claim_on = bool(self.cfg_u.claim)
        from dycon.env.sensing import self_dim
        self.encoder = LocalEncoder(self.mode, dims['observation_dim'], self.d_c, dims['entity_dim'],
                                    C.E, h, cfg.model.n_head, self_dim=self_dim(bool(cfg.obs.get('ego', False))))
        self.rnn = nn.GRUCell(h + C.E, h)
        d = int(self.cfg_u.pointer_dim)
        self.d = d
        self.W_q = nn.Linear(h + self.d_c, d)
        self.f_k = nn.Sequential(nn.Linear(C.N_FEAT, h), nn.ReLU(), nn.Linear(h, d))
        self.f_b = nn.Sequential(nn.Linear(C.N_FEAT, h), nn.ReLU(), nn.Linear(h, 1))
        self.student = nn.Sequential(nn.Linear(N_SLOT_FEAT + h, h), nn.ReLU(), nn.Linear(h, 1))
        from dycon_umbra1.teacher import Teacher
        self.teacher = Teacher(self.d_c)
        self.target_head = nn.Module()             # the learner expects one (diagnostic head): none here
        self.price_override = None                 # learner: [T, B, 8] teacher prices replacing the student's
        self.claim_in_q = False                    # learner target: Q masked to the post-claim choice
        self.collect = False
        self._stash = []                           # online steps: (student prices [B,N,8], fresh weights [B,N,8])
        self._step = 0
        self._last_valid = None

    # ------------------------------------------------------------------ state
    def init_state(self, alive):
        B, N = alive.shape
        dev = alive.device
        return dict(h=torch.zeros(B, N, self.hidden, device=dev), a=torch.zeros(B, N, dtype=torch.long, device=dev),
                    alive=alive.clone(), z=torch.zeros(B, N, 1, device=dev), map=tasks.init_map(B, N, dev),
                    tstep=torch.zeros(B, N, device=dev))

    @staticmethod
    def priced_known(M):
        """``[B,N,8]`` 1 for priced slots (1..7) known and present in the map."""
        k = M[..., tasks.F_INFO] * (M[..., tasks.F_PRES] > 0).float()
        k = k.clone()
        k[..., 0] = 0
        return k

    def student_prices(self, M, own, e):
        from dycon_mag1.field import entity_features
        phi = entity_features(M, own, self.prm)                                    # [B,N,8,9]
        x = torch.cat([phi, e.unsqueeze(2).expand(-1, -1, tasks.N_LM, -1)], -1)
        return F.softplus(self.student(x).squeeze(-1)) * self.priced_known(M)

    def price_round(self, lam, M, inbox, direct):
        """Equal-weight average of the price of each slot over i and the heard senders that hold it."""
        psi_in = inbox['psi']
        lam_in = psi_in[..., tasks.D_PSI:]                                          # [B,l,8]
        held_in = self.priced_known(tasks.map_from_psi(psi_in[..., :tasks.D_PSI], self.prm))     # [B,l,8]
        mine = self.priced_known(M)                                                  # [B,i,8]
        mask = direct.unsqueeze(-1) * held_in.unsqueeze(1) * mine.unsqueeze(2)      # [B,i,l,8]
        s = lam + torch.einsum('bilk,blk->bik', mask, lam_in)
        return s / (1 + mask.sum(2)) * mine

    # -------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon_Umbra1 agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        B, N = alive.shape
        a1 = alive.unsqueeze(-1)
        c_raw = obs['c'] * a1
        c = (obs['c'] - 0.5) * a1
        a_oh = F.one_hot(state['a'], C.E).float()
        e = self.encoder(dict(obs, o=obs['o'] * a1), torch.zeros_like(c), a_oh) * a1
        prm = self.prm
        inp = tasks.local_inputs(obs, self.mode, alive)
        own, hold = inp['own'], inp['hold']
        M = tasks.observe(state['map'], inp, prm, alive)
        lam = self.student_prices(M, own, e)
        join = alive * (1 - state['alive'])
        h0 = (1 - join.unsqueeze(-1)) * state['h'] * a1
        dev = e.device
        z0 = torch.zeros(B, N, N, device=dev)
        msgs = []
        for k in range(self.K):
            psi = torch.cat([tasks.psi_from_map(own, hold, M, prm), lam], -1)
            msg = dict(L=torch.zeros(B, N, N, 1, device=dev), known=z0, age=z0, c=c, psi=psi, alive=alive)
            past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
            inbox = PlanConsensus.select_inbox(msg, past, obs['delay'])
            direct = obs['links'][:, k] * inbox['alive'].unsqueeze(1) * a1
            lam = self.price_round(lam, M, inbox, direct)
            if self.share_map:
                M = tasks.merge(M, inbox['psi'][..., :tasks.D_PSI], direct, obs['delay'], prm, alive)
                lam = lam * self.priced_known(M)
            msgs.append(msg)
        h = self.rnn(torch.cat([e, a_oh], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        student = lam
        if self.price_override is not None:                                         # learner: teacher prices
            lam = self.price_override[self._step].unsqueeze(1).expand(B, N, -1) * self.priced_known(M)
        self._step += 1
        cand = C.build(M, own, hold, c_raw, lam, alive, prm, self.cfg_u)
        q_k = self.f_k(cand['feat'])                                                 # [B,N,12,d]
        qq = self.W_q(torch.cat([h, c], -1))                                         # [B,N,d]
        Q = torch.einsum('bnd,bned->bne', qq, q_k) / math.sqrt(self.d) + self.f_b(cand['feat']).squeeze(-1)
        valid = cand['valid']
        u = torch.where(valid > 0, Q - cand['price'], torch.full_like(Q, NEG)) * a1
        self._last_valid = valid
        if self.collect and torch.is_grad_enabled():
            age = M[..., tasks.F_AGE]
            fresh = torch.where((M[..., tasks.F_INFO] > 0) & (age < float(self.cfg_u.distill_fresh_age)),
                                torch.ones_like(age), torch.full_like(age, 0.1)) * self.priced_known(M)
            self._stash.append((student, fresh))
        q = u
        if self.claim_in_q:                                                          # TD target: post-claim choice
            greedy = u.argmax(-1)
            if self.claim_on:
                greedy = resolve(greedy, u, valid, obs['links'][:, -1], alive)
            q = torch.where(F.one_hot(greedy, C.E) > 0, u, torch.full_like(u, NEG))
        job = u.argmax(-1)
        target = cand['goal'].gather(2, job.view(B, N, 1, 1).expand(B, N, 1, 2)).squeeze(2)
        new_state = dict(h=h, a=state['a'], alive=alive, z=torch.zeros(B, N, 1, device=dev), map=M,
                         tstep=state.get('tstep', torch.zeros(B, N, device=dev)) + 1)
        aux = dict(z=new_state['z'], P=torch.zeros(B, N, N, 1, device=dev), known=z0, e=e, h=h,
                   own_logits=torch.zeros(B, N, 1, device=dev), target=target * a1,
                   job=torch.where(alive > 0, job, torch.full_like(job, -1)), replan=alive,
                   price=student, valid=valid, goal=cand['goal'], util=u)
        return q, new_state, msgs, aux

    def epsilon_greedy(self, q, alive, epsilon, generator=None):
        """Greedy target with probability 1 - epsilon, else a uniform VALID target (inactive agents: 0)."""
        valid = self._last_valid if self._last_valid is not None else torch.ones_like(q)
        greedy = q.argmax(-1)
        u = torch.rand(q.shape, device=q.device, generator=generator)
        rand = torch.where(valid > 0, u, torch.full_like(u, -1.0)).argmax(-1)
        explore = torch.rand(greedy.shape, device=q.device, generator=generator) < epsilon
        return torch.where(explore, rand, greedy) * alive.long()


def check_config(cfg):
    if cfg.obs.mode != 'A':
        raise ValueError('DyCon_Umbra1 is implemented for observation mode A only')
    if int(cfg.assumptions.d_psi) != D_PSI_UMBRA:
        raise ValueError('DyCon_Umbra1 needs assumptions.d_psi = %d (v4 psi + the price copy)' % D_PSI_UMBRA)
    if cfg.reconnect.mode == 'rule':
        raise ValueError('DyCon_Umbra1: reconnect.mode rule steers primitive actions; use off')
    if int(cfg.model.n_roles) != 1:
        raise ValueError('DyCon_Umbra1: model.n_roles must be 1 (no plan; message placeholder)')
