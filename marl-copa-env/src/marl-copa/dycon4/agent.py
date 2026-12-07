"""DyCon v4 agent: shared landmark map in psi, consensus on 5 job types, Q-head on [h; z; tau].

One call of :meth:`V4Agent.forward_step` is one decision step of every agent:

  1. Encode   e_i = MHA(local tokens, mask M_i), with zeros in place of c (``v4.c_in_encoder: false``)
              map M_i <- observe(M_i): age, invader prediction, expiry, own sightings, seen-empty (mode A)
              psi_i = [p_i; held colour; M_i]                                   (explicit, 46 numbers)
  2. Init     L_i^(0)[j] = alpha L_i^(prev)[j] + (1 - alpha) s_ij  (per-job scorer on e_i, c_j, f_ijt)
  3. K rounds v2 logit averaging; after each round M_i <- freshest-wins merge of the maps received
              (each round sends the updated map: up to K hops per step)
  4. Plan     P_i[j] = masked softmax(L_i[j] / T_r) over the available jobs;  z_i = P_i[i, :]
  5. Decode   target_i from i's copy of the agreed plan and its map (deterministic, no averaging)
  6. Act      Q_i = MLP([h_i; z_i; tau_i]),  h_i = GRU(h_prev, [e_i; a_prev; z_prev])  (joiner: h_prev = 0)

Shared information (teammates' maps, positions) and every characteristic c reach the action only through
the plan z_i and the decoded target of the agreed job. No message is read by the Q-head.

Same interface as :class:`dycon.modules.agent.DyConAgent` (``init_state``, ``forward_step``,
``epsilon_greedy``, ``consensus``, ``target_head``, the same ``aux`` keys), plus the carried ``map``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS, STATE_KEYS, DyConAgent
from dycon.modules.consensus import empty_message
from dycon.modules.encoder import LocalEncoder
from dycon.modules.losses import TargetHead
from dycon4 import tasks
from dycon4.consensus import V4Consensus

V4_STATE_KEYS = STATE_KEYS + ('map', 'jseed', 'jeps', 'tstep')   # jseed / jeps: job exploration (v4.2); tstep: step counter (GRU reset)
PLAN_KEYS = ('L', 'known', 'age', 'cc', 'cpsi', 'hc')   # the plan copy and its bookkeeping, held by agents that do not replan


class V4Agent(nn.Module):
    """Parameter-shared v4 policy of all agents (``cfg.v4.enabled``).

    Args:
        cfg: DyCon configuration with the ``v4`` section (:mod:`dycon4.install`).
        dims: Dict with ``observation_dim``, ``attribute_dim``, ``entity_dim``, ``n_actions``.
    """
    def __init__(self, cfg, dims):
        """Build encoder, v4 consensus, GRU, Q-head and the diagnostic target head."""
        super().__init__()
        check_config(cfg)
        h = cfg.model.hidden
        self.mode = cfg.obs.mode
        self.na = dims['n_actions']
        self.m = cfg.model.n_roles
        self.d_c = dims['attribute_dim']
        self.d_psi = self.d_msg_psi = tasks.D_PSI
        self.K = cfg.consensus.K
        self.hidden = h
        self.rc = False
        self.q_read = self.inv = False
        v4 = cfg.v4
        self.c_in_encoder = bool(v4.c_in_encoder)
        self.share_map = bool(v4.get('share_map', True))   # false: received maps are not merged (knockout)
        self.job_explore = bool(v4.get('job_explore', False))   # v4.2: sample the own job with probability eps
        self.lambda_job = float(v4.get('lambda_job', 0.0))       # v4.2: weight of the value-guided job loss
        self.job_temp = float(v4.get('job_value_temp', 1.0))     # v4.2: temperature beta of the critic's job target
        self.gru_reset_every = int(v4.get('gru_reset_every', 0))   # memory ablation: zero h every k steps (0 = never)
        # Consensus timing ablation (2026-12-07): replan every T steps (1 = every step, v4) and / or on new observations.
        self.replan_every = int(v4.get('replan_every', 1))
        self.replan_on_events = bool(v4.get('replan_on_events', False))
        self.gated = self.replan_every != 1 or self.replan_on_events
        self._job_losses = []                                    # L_job of the steps run with gradients (learner)
        self.prm = tasks.MapParams.from_cfg(cfg)
        from dycon.env.sensing import self_dim
        self.encoder = LocalEncoder(self.mode, dims['observation_dim'], self.d_c, dims['entity_dim'],
                                    self.na, h, cfg.model.n_head, self_dim=self_dim(bool(cfg.obs.get('ego', False))))
        self.consensus = V4Consensus(h, self.d_c, self.m, cfg.model.n_head, cfg.consensus.K, cfg.consensus.alpha,
                                     cfg.consensus.eps, cfg.consensus.tau_exp, cfg.assumptions.eps_loc,
                                     cfg.assumptions.message_age_increment, bool(v4.joiner_from_psi))
        self.rnn = nn.GRUCell(h + self.na + self.m, h)                      # input [e_i; a_prev; z_prev]
        self.q_head = nn.Sequential(nn.Linear(h + self.m + tasks.TAU_DIM, h), nn.ReLU(), nn.Linear(h, self.na))
        with torch.random.fork_rng(devices=[]):
            self.target_head = TargetHead(h, self.m, self.d_c)             # diagnostic only (reads detached c)

    # ------------------------------------------------------------------ state
    def init_state(self, alive):
        """Carried state at the start of an episode (v2's fields + the empty ``map``)."""
        B, N = alive.shape
        dev = alive.device
        z = lambda *s: torch.zeros(*s, device=dev)   # noqa: E731
        return dict(L=z(B, N, N, self.m), known=z(B, N, N), age=z(B, N, N),
                    cc=z(B, N, N, self.d_c), cpsi=z(B, N, N, self.d_psi), hc=z(B, N, N),
                    h=z(B, N, self.hidden), z=z(B, N, self.m),
                    a=torch.zeros(B, N, dtype=torch.long, device=dev), alive=alive.clone(),
                    map=tasks.init_map(B, N, dev),
                    jseed=torch.randint(0, tasks.HASH_MOD, (B, N)).float().to(dev), jeps=z(B, N), tstep=z(B, N))

    # ------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step of every agent (see the module docstring).

        Returns:
            ``(q [B,N,n_actions], new_state, msgs, aux)`` as :meth:`DyConAgent.forward_step`; ``aux`` also
            has ``target [B,N,2]`` and ``job [B,N]`` (the decoded target and the own agreed job).
        """
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon v4 agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        a1 = alive.unsqueeze(-1)
        c = (obs['c'] - 0.5) * a1                       # centred as in COPA's tensorize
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
        st['L'] = cons.initial_plan(st, e, tasks.proposal_features(M, st['cpsi'], st['cc'], prm))
        r = None
        if self.gated:   # consensus timing ablation: only the agents that replan this step run the rounds
            r = self.replan_mask(state, inp, alive, join, tstep, obs['links'][:, 0])
            st['L'] = torch.where(r.view(B, N, 1, 1) > 0, st['L'], L_held)       # the others keep their plan
            held = {k: st[k] for k in PLAN_KEYS}
        loc = cons.local(e)
        msgs = []
        h0 = None
        for k in range(self.K):
            msg = cons.message(st, c, psi, alive)
            if r is not None:   # agents that do not replan send nothing (and M7 counts nothing for them)
                msg = dict(msg, alive=msg['alive'] * r)
            past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
            inbox = cons.select_inbox(msg, past, obs['delay'])
            if k == 0:
                h0 = cons.join_hidden(e, inbox, obs['links'][:, 0], alive, join, state['h'])
            st = cons.round(st, e, alive, inbox, obs['links'][:, k], loc)
            direct = obs['links'][:, k] * inbox['alive'].unsqueeze(1) * a1
            if r is not None:
                direct = direct * r.unsqueeze(-1)                                   # only replanning agents merge
            if self.share_map:
                M = tasks.merge(M, inbox['psi'], direct, obs['delay'], prm, alive)
                psi = tasks.psi_from_map(inp['own'], inp['hold'], M, prm)      # the next round sends the merged map
            msgs.append(msg)
        if r is not None:   # non-replanning agents: plan copy as before the rounds
            for key, old in held.items():
                rr = r.view(B, N, *([1] * (old.dim() - 2)))
                st[key] = torch.where(rr > 0, st[key], old)
        if h0 is None:   # K = 0: no messages at all
            nobody = empty_message(B, N, self.m, self.d_c, self.d_psi, e.device)
            h0 = cons.join_hidden(e, nobody, torch.zeros(B, N, N, device=e.device), alive, join, state['h'])
        st = cons.expire(st)
        if self.gru_reset_every > 0:   # memory ablation: the memory window is 1..k steps (h zeroed at multiples of k)
            cut = ((tstep > 0) & (torch.remainder(tstep, self.gru_reset_every) == 0)).float().unsqueeze(-1)
            h0 = h0 * (1 - cut)
        h = self.rnn(torch.cat([e, a_oh, state['z']], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        avail = tasks.availability(M, st['cpsi'])
        P, z = cons.plan(st, T_r, avail)
        z = z * a1
        idx = torch.arange(N, device=e.device)
        own_job = None
        jseed = state.get('jseed', torch.zeros(B, N, device=e.device))
        jeps = state.get('jeps', torch.zeros(B, N, device=e.device))
        if self.job_explore:   # v4.2: with probability jeps, a Gumbel-max sample of the own masked row
            own_avail = avail[:, idx, idx]
            greedy = torch.where(own_avail > 0, P[:, idx, idx], torch.full_like(z, -1.0)).argmax(-1)
            own_job = tasks.explore_jobs(own_avail, greedy, jseed, jeps)
        tau, target, job = tasks.decode_targets(P, st['known'], st['hc'], st['cpsi'], M, inp, prm, own_job=own_job)
        tau = tau * a1
        q = self.q_head(torch.cat([h, z, tau], -1))
        if self.lambda_job > 0 and torch.is_grad_enabled():
            self._job_losses.append(self.job_loss(st['L'][:, idx, idx] / T_r, avail[:, idx, idx], h, z, alive,
                                                  tasks.candidate_taus(P, st['known'], st['hc'], st['cpsi'], M, inp, prm)))
        new_state = dict(st, h=h, z=z, alive=alive, a=state['a'], map=M, jseed=tasks.next_seed(jseed), jeps=jeps,
                         tstep=tstep + 1)
        aux = dict(P=P, z=z, own_logits=st['L'][:, idx, idx], known=st['known'], e=e, h=h,
                   target_logits=self.target_head(h, z, c), L=st['L'], target=target * a1,
                   job=torch.where(alive > 0, job, torch.full_like(job, -1)),
                   replan=alive if r is None else r)
        return q, new_state, msgs, aux

    def replan_mask(self, state, inp, alive, join, tstep, link0):
        """Which agents run the K consensus rounds this step (consensus timing ablation, 2026-12-07).

        An agent replans at step 0, every ``replan_every`` steps (0 = never periodically) and, with
        ``replan_on_events``, when its own observation adds something new to its map:
          * a landmark seen now that its map did not hold as present (new or re-appeared, invader included);
          * a remembered present landmark within the view radius not seen any more (taken; mode A only);
          * a teammate whose plan row it holds joined or left, or itself (re)joining.
        An agent that receives, over a round-0 link, the trigger of a replanning agent also replans (one hop).

        Returns:
            ``r`` [B, N] in {0, 1} (0 for inactive agents).
        """
        B, N = alive.shape
        f = (tstep == 0).float()
        if self.replan_every > 0:
            f = torch.maximum(f, (torch.remainder(tstep, self.replan_every) == 0).float())
        if self.replan_on_events:
            Mp = state['map']
            had = Mp[..., tasks.F_INFO] * (Mp[..., tasks.F_PRES] > 0).float()        # [B,N,8] known present before
            other = torch.ones(tasks.N_LM, device=alive.device)
            other[tasks.HOME] = 0                                                        # home never changes
            new_sight = (inp['seen'] * (1 - had) * other).amax(-1)
            gone = torch.zeros_like(new_sight)
            if self.prm.view is not None:
                pos = Mp[..., tasks.F_X:tasks.F_Y + 1]
                near = ((pos - inp['own'].unsqueeze(-2)).norm(dim=-1) <= self.prm.view).float()
                gone = (had * (1 - inp['seen']) * near * other).amax(-1)
            changed = (alive != state['alive']).float()                                  # [B,j]
            team = (state['known'] * changed.unsqueeze(1)).amax(-1)                      # [B,i] a held teammate changed
            f = torch.maximum(f, torch.maximum(torch.maximum(new_sight, gone), torch.maximum(team, join)))
        f = f * alive
        heard = (link0 * f.unsqueeze(1)).amax(-1)                                        # i hears a trigger from l
        return torch.clamp(f + heard, 0, 1) * alive

    def job_loss(self, logits_own, avail_own, h, z, alive, cand):
        """v4.2 value-guided job loss: cross-entropy of the own plan row towards the critic's soft-best job.

        ``V_i(t) = max_a Q_i([h; z; tau_t])`` with the candidate target of job t (detached);
        target ``q_i = softmax(V_i / beta)`` over the available jobs (``v4.job_value_temp``);
        ``L_job = -sum_t q_i(t) log P_i[i, t]``. Its gradient ``P - q`` does not vanish when the row is saturated
        (the first pilot's expected-advantage form did). Only the plan is trained: the critic is detached.

        Args:
            logits_own: Own-row logits ``L_i[i] / T_r`` ``[B, N, 5]`` (with gradient).
            avail_own: Own availability ``[B, N, 5]``; h, z: ``[B, N, .]``; alive ``[B, N]``.
            cand: Candidate targets ``[B, N, 5, 5]`` (:func:`dycon4.tasks.candidate_taus`).
        """
        neg = torch.full_like(logits_own, -1e9)
        with torch.no_grad():
            B, N, m = logits_own.shape
            x = torch.cat([h.unsqueeze(2).expand(B, N, m, h.shape[-1]), z.unsqueeze(2).expand(B, N, m, m),
                           cand * alive.view(B, N, 1, 1)], -1)
            v = self.q_head(x).max(-1)[0]                                          # [B,N,5]
            target = torch.softmax(torch.where(avail_own > 0, v / self.job_temp, neg), -1)
        logp = torch.log_softmax(torch.where(avail_own > 0, logits_own, neg), -1)
        per = -(target * torch.where(avail_own > 0, logp, torch.zeros_like(logp))).sum(-1)   # [B,N]
        return (per * alive).sum() / alive.sum().clamp_min(1.0)

    epsilon_greedy = staticmethod(DyConAgent.epsilon_greedy)


def check_config(cfg):
    """Refuse configurations the v4 agent does not implement (instead of failing deep inside a run)."""
    if int(cfg.v4.get('replan_every', 1)) < 0 or (int(cfg.v4.get('replan_every', 1)) == 0
                                                  and not cfg.v4.get('replan_on_events', False)):
        raise ValueError('v4.replan_every must be >= 1, or 0 together with v4.replan_on_events: true')
    if int(cfg.model.n_roles) != tasks.N_JOBS:
        raise ValueError('DyCon v4 needs model.n_roles = %d (job types), got %s' % (tasks.N_JOBS, cfg.model.n_roles))
    if int(cfg.assumptions.d_psi) != tasks.D_PSI:
        raise ValueError('DyCon v4 needs assumptions.d_psi = %d (explicit psi), got %s' % (tasks.D_PSI, cfg.assumptions.d_psi))
    if cfg.obs.mode == 'B' and not cfg.obs.get('ego', False):
        raise ValueError('DyCon v4 in observation mode B needs --ego: the map is shared in a common frame')
    for key in ('q_read_psi', 'invader_psi', 'agent_id_embed'):
        if cfg.model.get(key):
            raise ValueError('DyCon v4 does not use model.%s (the Q-head reads only [h; z; tau])' % key)
    if cfg.reconnect.mode == 'obs':
        raise ValueError('DyCon v4 does not implement the reconnect "obs" option (ghost token)')
