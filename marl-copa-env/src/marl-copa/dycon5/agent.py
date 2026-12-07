"""DyCon v5 agent: DyCon v4 without task-specific job rules (user, 2026-12-07).

Identical to :class:`dycon4.agent.V4Agent` (encoder, rule-based map, explicit psi, consensus with warm start and K
rounds, map merge, GRU, Q-head on ``[h; z; tau]``, the value-guided job loss, job exploration, the consensus-timing
and memory switches) except the job layer, which is :mod:`dycon5.jobs`:

* ``v5.job_mode: entity`` (EB): ``model.n_roles = 8`` jobs = the map slots; generic availability and features;
  target = the slot's position;
* ``v5.job_mode: latent`` (FL): ``model.n_roles`` unnamed jobs, always available; a learned pointer decoder gives the
  target.

The forward step is a copy of v4's with the four job-layer calls replaced (``dycon4/`` is not edited, so runs of v4
are never affected by v5 work).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import empty_message
from dycon.modules.encoder import LocalEncoder
from dycon.modules.losses import TargetHead
from dycon4 import tasks
from dycon4.agent import PLAN_KEYS, V4Agent
from dycon4.consensus import V4Consensus
from dycon5 import jobs

MODES = ('entity', 'latent')


class V5Consensus(V4Consensus):
    """v4 consensus whose per-job scorer reads the generic v5 features (``n_feat`` instead of v4's 12)."""
    def __init__(self, *args, n_feat=jobs.N_FEAT_EB, **kwargs):
        super().__init__(*args, **kwargs)
        self.prop_f = nn.Linear(n_feat, self.prop_e.out_features, bias=False)


class V5Agent(V4Agent):
    """Parameter-shared v5 policy (``cfg.v5.enabled``); see the module docstring."""
    def __init__(self, cfg, dims):
        """Build v4's modules with the v5 job layer (no v4 job-count check: EB has 8 jobs)."""
        nn.Module.__init__(self)
        check_config(cfg)
        h = cfg.model.hidden
        self.job_mode = str(cfg.v5.job_mode)
        self.mode = cfg.obs.mode
        self.na = dims['n_actions']
        self.m = int(cfg.model.n_roles)
        self.d_c = dims['attribute_dim']
        self.d_psi = self.d_msg_psi = tasks.D_PSI
        self.K = cfg.consensus.K
        self.hidden = h
        self.rc = False
        self.q_read = self.inv = False
        v4 = cfg.v4
        self.c_in_encoder = bool(v4.c_in_encoder)
        self.share_map = bool(v4.get('share_map', True))
        self.job_explore = bool(v4.get('job_explore', False))
        self.lambda_job = float(v4.get('lambda_job', 0.0))
        self.job_temp = float(v4.get('job_value_temp', 1.0))
        self.gru_reset_every = int(v4.get('gru_reset_every', 0))
        self.replan_every = int(v4.get('replan_every', 1))
        self.replan_on_events = bool(v4.get('replan_on_events', False))
        self.gated = self.replan_every != 1 or self.replan_on_events
        self._job_losses = []
        self.prm = tasks.MapParams.from_cfg(cfg)
        from dycon.env.sensing import self_dim
        self.encoder = LocalEncoder(self.mode, dims['observation_dim'], self.d_c, dims['entity_dim'],
                                    self.na, h, cfg.model.n_head, self_dim=self_dim(bool(cfg.obs.get('ego', False))))
        self.consensus = V5Consensus(h, self.d_c, self.m, cfg.model.n_head, cfg.consensus.K, cfg.consensus.alpha,
                                     cfg.consensus.eps, cfg.consensus.tau_exp, cfg.assumptions.eps_loc,
                                     cfg.assumptions.message_age_increment, bool(v4.joiner_from_psi),
                                     n_feat=jobs.n_feat(self.job_mode, self.m))
        self.decoder = jobs.LatentDecoder(h, self.m) if self.job_mode == 'latent' else None
        self.rnn = nn.GRUCell(h + self.na + self.m, h)
        self.q_head = nn.Sequential(nn.Linear(h + self.m + tasks.TAU_DIM, h), nn.ReLU(), nn.Linear(h, self.na))
        with torch.random.fork_rng(devices=[]):
            self.target_head = TargetHead(h, self.m, self.d_c)

    # ---------------------------------------------------------------- job layer
    def job_taus(self, e, M, own):
        """``(tau [B, N, m, 5], target [B, N, m, 2])`` of every job for every agent (EB: slots; FL: decoder)."""
        if self.job_mode == 'entity':
            return jobs.slot_taus(M, own)
        return self.decoder(e, M, own)

    # -------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step (v4's, with the v5 job layer)."""
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon v5 agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        a1 = alive.unsqueeze(-1)
        c = (obs['c'] - 0.5) * a1
        a_oh = F.one_hot(state['a'], self.na).float()
        enc_in = dict(obs)
        if self.mode == 'A':
            enc_in['o'] = obs['o'] * a1
        e = self.encoder(enc_in, c if self.c_in_encoder else torch.zeros_like(c), a_oh) * a1
        cons, prm = self.consensus, self.prm
        inp = tasks.local_inputs(obs, self.mode, alive)
        M = tasks.observe(state['map'], inp, prm, alive)
        psi = tasks.psi_from_map(inp['own'], inp['hold'], M, prm)
        st, psi, join = cons.prepare(state, e, c, alive, extra=psi)
        B, N = alive.shape
        tstep = state.get('tstep', torch.zeros(B, N, device=e.device))
        L_held = st['L']
        st['L'] = cons.initial_plan(st, e, jobs.features(self.job_mode, M, st['cpsi'], self.m))
        r = None
        if self.gated:
            r = self.replan_mask(state, inp, alive, join, tstep, obs['links'][:, 0])
            st['L'] = torch.where(r.view(B, N, 1, 1) > 0, st['L'], L_held)
            held = {k: st[k] for k in PLAN_KEYS}
        loc = cons.local(e)
        msgs = []
        h0 = None
        for k in range(self.K):
            msg = cons.message(st, c, psi, alive)
            if r is not None:
                msg = dict(msg, alive=msg['alive'] * r)
            past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
            inbox = cons.select_inbox(msg, past, obs['delay'])
            if k == 0:
                h0 = cons.join_hidden(e, inbox, obs['links'][:, 0], alive, join, state['h'])
            st = cons.round(st, e, alive, inbox, obs['links'][:, k], loc)
            direct = obs['links'][:, k] * inbox['alive'].unsqueeze(1) * a1
            if r is not None:
                direct = direct * r.unsqueeze(-1)
            if self.share_map:
                M = tasks.merge(M, inbox['psi'], direct, obs['delay'], prm, alive)
                psi = tasks.psi_from_map(inp['own'], inp['hold'], M, prm)
            msgs.append(msg)
        if r is not None:
            for key, old in held.items():
                rr = r.view(B, N, *([1] * (old.dim() - 2)))
                st[key] = torch.where(rr > 0, st[key], old)
        if h0 is None:
            nobody = empty_message(B, N, self.m, self.d_c, self.d_psi, e.device)
            h0 = cons.join_hidden(e, nobody, torch.zeros(B, N, N, device=e.device), alive, join, state['h'])
        st = cons.expire(st)
        if self.gru_reset_every > 0:
            cut = ((tstep > 0) & (torch.remainder(tstep, self.gru_reset_every) == 0)).float().unsqueeze(-1)
            h0 = h0 * (1 - cut)
        h = self.rnn(torch.cat([e, a_oh, state['z']], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        avail = jobs.availability(self.job_mode, M, N, self.m)
        P, z = cons.plan(st, T_r, avail)
        z = z * a1
        idx = torch.arange(N, device=e.device)
        jseed = state.get('jseed', torch.zeros(B, N, device=e.device))
        jeps = state.get('jeps', torch.zeros(B, N, device=e.device))
        own_avail = avail[:, idx, idx]
        job = torch.where(own_avail > 0, P[:, idx, idx], torch.full_like(z, -1.0)).argmax(-1)
        if self.job_explore:
            job = jobs.explore(own_avail, job, jseed, jeps)
        cand, targets = self.job_taus(e, M, inp['own'])                             # [B,N,m,5], [B,N,m,2]
        pick = job.view(B, N, 1, 1)
        tau = cand.gather(2, pick.expand(B, N, 1, cand.shape[-1])).squeeze(2) * a1
        target = targets.gather(2, pick.expand(B, N, 1, 2)).squeeze(2)
        q = self.q_head(torch.cat([h, z, tau], -1))
        if self.lambda_job > 0 and torch.is_grad_enabled():
            self._job_losses.append(self.job_loss(st['L'][:, idx, idx] / T_r, own_avail, h, z, alive, cand.detach()))
        new_state = dict(st, h=h, z=z, alive=alive, a=state['a'], map=M, jseed=tasks.next_seed(jseed), jeps=jeps,
                         tstep=tstep + 1)
        aux = dict(P=P, z=z, own_logits=st['L'][:, idx, idx], known=st['known'], e=e, h=h,
                   target_logits=self.target_head(h, z, c), L=st['L'], target=target * a1,
                   job=torch.where(alive > 0, job, torch.full_like(job, -1)),
                   replan=alive if r is None else r)
        return q, new_state, msgs, aux


def check_config(cfg):
    """Refuse configurations the v5 agent does not implement."""
    mode = str(cfg.v5.job_mode)
    if mode not in MODES:
        raise ValueError('v5.job_mode must be one of %s, got %r' % (MODES, mode))
    if mode == 'entity' and int(cfg.model.n_roles) != tasks.N_LM:
        raise ValueError('v5 entity jobs need model.n_roles = %d (the map slots), got %s' % (tasks.N_LM, cfg.model.n_roles))
    if mode == 'latent' and int(cfg.model.n_roles) < 2:
        raise ValueError('v5 latent jobs need model.n_roles >= 2')
    if int(cfg.assumptions.d_psi) != tasks.D_PSI:
        raise ValueError('DyCon v5 needs assumptions.d_psi = %d (explicit psi)' % tasks.D_PSI)
    if int(cfg.v4.get('replan_every', 1)) < 0 or (int(cfg.v4.get('replan_every', 1)) == 0
                                                  and not cfg.v4.get('replan_on_events', False)):
        raise ValueError('v4.replan_every must be >= 1, or 0 together with v4.replan_on_events: true')
    if cfg.obs.mode == 'B' and not cfg.obs.get('ego', False):
        raise ValueError('DyCon v5 in mode B needs --ego (positions in the common global frame), as v4')
