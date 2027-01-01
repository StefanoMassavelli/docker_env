"""DyCon v4 without the plan -> action channel: ``tr_A_v4_noplanQ`` (user, 2026-12-10, "Do it").

Question: does the plan help v4 as an input when it acts, or mainly as a training signal that shapes the shared
encoder / GRU? Test-time knockouts (tau = 0, z uniform) cost a trained v4 only ~5 %; this arm is the retrained test.

Identical to :class:`dycon4.agent.V4Agent` (map, psi, K consensus rounds, messages, plan, decoding, L_acc / L_MI /
L_coh, learner) except what reaches the action (``v4.plan_to_q: false``):

* Q-head ``Q = MLP(h)`` (128 -> 128 -> 5) instead of ``MLP([h; z; tau])``;
* GRU input ``[e; a_prev]`` instead of ``[e; a_prev; z_prev]``;
* the map reaches the action through the **encoder**: agent i's own map as 8 extra tokens
  ``[x, y, type one-hot (5), present, age / age_scale]`` (visible where ``info = 1``; as
  :meth:`dycon4.aqmix_comm.AQAgent.map_tokens`), the map after this step's own observation and before this step's
  radio merge (received facts reach the action one step later: the consensus needs ``e`` before its rounds, and the
  encoder is ONE module shared by the plan and the Q path, which is the point of the test);
* characteristics ``c`` in the encoder (``c_in_encoder: true``, set in ``v4_noplanq.yaml``): without the plan they
  would otherwise never reach the action;
* ``L_job`` off (``lambda_job: 0``): its critic target needs a Q-head that reads the job's target.

Mode A only. The plan is still computed, averaged and trained by its own losses (and logged / recorded), it just has
no path to the action.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import empty_message
from dycon.modules.encoder import LocalEncoder
from dycon4 import tasks
from dycon4.agent import PLAN_KEYS, V4Agent
from dycon4.aqmix_comm import LM_TYPE, MAP_TOKEN


class MapTokenEncoder(LocalEncoder):
    """v4's encoder plus 8 per-agent map tokens (one MHA over ``[own; agents; landmarks; map]``, own = query).

    Reuses ``agent_encode``, ``other_encode``, ``mha`` and ``personal`` of :class:`LocalEncoder`; adds ``map_encode``.
    """
    def __init__(self, *args, mode='A', **kwargs):
        super().__init__(mode, *args, **kwargs)
        self.map_encode = nn.Linear(MAP_TOKEN, self.personal[0].in_features)

    def forward(self, obs, c, a_prev_onehot, map_tok, map_vis):
        """``e [B, N, h]``; ``map_tok [B, N, 8, 9]``, ``map_vis [B, N, 8]`` (agent i's own map); ``obs['e']`` None: map only (v4.4)."""
        if self.mode == 'B':                                                           # own token, own tracks (v4.4: agents only), map
            B, N = c.shape[:2]
            own = self.agent_encode(torch.cat([obs['ob_self'], c, a_prev_onehot], -1)).unsqueeze(2)
            keep = obs['ob_tok'].shape[2] if obs.get('e', 0) is not None else N
            x = torch.cat([own, self.other_encode(obs['ob_tok'][:, :, :keep]), self.map_encode(map_tok)], 2)
            vis = torch.cat([torch.ones(B, N, 1, device=c.device), obs['ob_mask'][:, :, :keep], map_vis], -1)
            n = x.shape[2]
            return self.personal(self.mha(x.reshape(B * N, n, -1), vis.reshape(B * N, 1, n))).view(B, N, -1)
        ha = self.agent_encode(torch.cat([obs['o'], c, a_prev_onehot], -1))            # [B, N, h]
        he = ha[:, :0] if obs['e'] is None else self.other_encode(obs['e'])            # [B, L, h]
        hm = self.map_encode(map_tok)                                                  # [B, N, 8, h]
        B, N, h = ha.shape
        L = he.shape[1]
        m = obs['m']                                                                   # [B, N, N + L]
        eye = torch.eye(N, device=m.device).unsqueeze(0)
        x = torch.cat([ha.unsqueeze(2), ha.unsqueeze(1).expand(B, N, N, h), he.unsqueeze(1).expand(B, N, L, h), hm], 2)
        vis = torch.cat([torch.ones(B, N, 1, device=m.device), m[..., :N] * (1 - eye), m[..., N:N + L], map_vis], -1)
        n = x.shape[2]
        return self.personal(self.mha(x.reshape(B * N, n, h), vis.reshape(B * N, 1, n))).view(B, N, h)


def map_tokens(M, age_scale):
    """``([B, N, 8, 9] tokens, [B, N, 8] visibility)`` of the maps ``M`` (as AQAgent.map_tokens)."""
    B, N = M.shape[:2]
    typ = LM_TYPE.to(M.device).view(1, 1, tasks.N_LM, 5).expand(B, N, -1, -1)
    tok = torch.cat([M[..., tasks.F_X:tasks.F_Y + 1], typ, M[..., tasks.F_PRES:tasks.F_PRES + 1],
                     M[..., tasks.F_AGE:] / age_scale], -1)
    return tok * M[..., tasks.F_INFO:tasks.F_INFO + 1], M[..., tasks.F_INFO]


class V4NoPlanQAgent(V4Agent):
    """v4 with ``Q = MLP(h)``, GRU input ``[e; a_prev]`` and the own map as encoder tokens (see the module docstring)."""
    def __init__(self, cfg, dims):
        super().__init__(cfg, dims)
        check_config(cfg)
        h = self.hidden
        self.encoder = MapTokenEncoder(dims['observation_dim'], self.d_c, dims['entity_dim'], self.na, h,
                                       cfg.model.n_head)
        self.rnn = nn.GRUCell(h + self.na, h)                                   # input [e_i; a_prev]
        self.q_head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, self.na))

    def forward_step(self, obs, state, hist, T_r):
        """v4's step with the plan cut from the action (map tokens in the encoder, Q = MLP(h))."""
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon v4 noplanQ agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        a1 = alive.unsqueeze(-1)
        c = (obs['c'] - 0.5) * a1
        a_oh = F.one_hot(state['a'], self.na).float()
        cons, prm = self.consensus, self.prm
        inp = tasks.local_inputs(obs, self.mode, alive)
        M = tasks.observe(state['map'], inp, prm, alive)                       # own sightings first (map tokens)
        mt, mv = map_tokens(M, prm.age_scale)
        enc_in = dict(obs, o=obs['o'] * a1)
        e = self.encoder(enc_in, c if self.c_in_encoder else torch.zeros_like(c), a_oh, mt, mv * a1) * a1
        psi = tasks.psi_from_map(inp['own'], inp['hold'], M, prm)
        st, psi, join = cons.prepare(state, e, c, alive, extra=psi)
        B, N = alive.shape
        tstep = state.get('tstep', torch.zeros(B, N, device=e.device))
        L_held = st['L']
        st['L'] = cons.initial_plan(st, e, tasks.proposal_features(M, st['cpsi'], st['cc'], prm))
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
        h = self.rnn(torch.cat([e, a_oh], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        avail = tasks.availability(M, st['cpsi'])
        P, z = cons.plan(st, T_r, avail)
        z = z * a1
        idx = torch.arange(N, device=e.device)
        own_job = None
        jseed = state.get('jseed', torch.zeros(B, N, device=e.device))
        jeps = state.get('jeps', torch.zeros(B, N, device=e.device))
        if self.job_explore:
            own_avail = avail[:, idx, idx]
            greedy = torch.where(own_avail > 0, P[:, idx, idx], torch.full_like(z, -1.0)).argmax(-1)
            own_job = tasks.explore_jobs(own_avail, greedy, jseed, jeps)
        tau, target, job = tasks.decode_targets(P, st['known'], st['hc'], st['cpsi'], M, inp, prm, own_job=own_job)
        q = self.q_head(h)                                                      # the plan has no path to the action
        new_state = dict(st, h=h, z=z, alive=alive, a=state['a'], map=M, jseed=tasks.next_seed(jseed), jeps=jeps,
                         tstep=tstep + 1)
        aux = dict(P=P, z=z, own_logits=st['L'][:, idx, idx], known=st['known'], e=e, h=h,
                   target_logits=self.target_head(h, z, c), L=st['L'], target=target * a1,
                   job=torch.where(alive > 0, job, torch.full_like(job, -1)),
                   replan=alive if r is None else r, tau=tau * a1)   # tau: read by the auxQ arm only
        return q, new_state, msgs, aux


def check_config(cfg):
    """Refuse settings the noplanQ arm does not implement."""
    if cfg.obs.mode != 'A':
        raise ValueError('v4.plan_to_q: false (noplanQ arm) is implemented for observation mode A only')
    if float(cfg.v4.get('lambda_job', 0.0)) > 0 and not cfg.v4.get('aux_q', False):
        raise ValueError('v4.plan_to_q: false needs v4.lambda_job: 0 (L_job needs a Q-head that reads the job target)')
