"""DyCon agent: local encoder + plan consensus + GRU + role-conditioned Q-head.

One call of :meth:`DyConAgent.forward_step` is one decision step of every agent
(brief, per-step algorithm, steps 1-5):

  1. Encode    e_i = MHA(local tokens, mask M_i);  psi_i = W_psi e_i
               h_i = GRU(h_prev, [e_i; a_prev; z_prev])   (joiner: h_prev = phi_w(sum_l w_l psi_l))
  2. Init      L_i^(0) = alpha L_i^(K,prev) + (1 - alpha) g_theta(e_i, c_j, psi_j)
  3. K rounds  of message passing over the received links (with loss / delay)
  4. Plan      P_i = softmax_row(L_i^(K) / T_r),  z_i = P_i[i, :]
  5. Act       Q^i(tau, a | z_i; c_i) = MLP([h_i; z_i; c_i])
               --q-read-psi (user option): the first layer also gets W_ctx * read_i, where read_i is an
               attention of h_i over the (c_l, psi_l) received this step (dycon/modules/inbox_read.py)
               --invader-psi (user option): psi_i = [W_psi e_i; r_i] with the invader report
               r_i = (seen, x, y, age / scale): the own sighting, else the freshest report received in
               this step's rounds (relayed round by round; age + message delay). The first Q layer also
               gets W_inv [seen; position - own position; age] (no bias: no report = the plain Q-head)

Read-only extra: the diagnostic colour head ``g_target(stopgrad([h_i; z_i; c_i]))``
(:class:`~dycon.modules.losses.TargetHead`) is evaluated after step 5 and
returned in ``aux['target_logits']``. It does not influence the action.

**No global state enters this module.** The observation dict passed to
:meth:`forward_step` must only contain *local* keys (:data:`LOCAL_KEYS`); the
method refuses any other key, so the full mask ``ms``, positions, the graph
``G`` and the global state cannot leak into the action choice
(``tests/test_dycon_leak.py``). ``links`` and ``delay`` describe which messages
reach each agent; they are the output of the simulated radio, not knowledge
held by the agents.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.consensus import PlanConsensus, empty_message
from dycon.modules.encoder import LocalEncoder
from dycon.modules.inbox_read import PsiReader
from dycon.modules.losses import TargetHead

INVADER_LANDMARK = 7      # landmark order: home, 6 resources, invader (mask / token column N + 7)
NO_REPORT_AGE = 1e6       # age of "no report" in the freshest-report selection

# Keys allowed in the observation dict of the agent (per observation mode).
# ``rc`` = reconnect ``obs`` option (ghost-teammate features built from the agent's own
# mask / observation / received links; dycon/reconnect.py), present only when that option is on.
LOCAL_KEYS = {
    'A': {'o', 'e', 'm', 'c', 'alive', 'links', 'delay', 'rc'},
    'B': {'ob_self', 'ob_tok', 'ob_mask', 'c', 'alive', 'links', 'delay', 'rc'},
}
# Keys of the carried (recurrent) state.
STATE_KEYS = ('L', 'known', 'age', 'cc', 'cpsi', 'hc', 'h', 'z', 'a', 'alive')


class DyConAgent(nn.Module):
    """Parameter-shared DyCon policy of all agents.

    Args:
        cfg: DyCon configuration.
        dims: Dict with ``observation_dim``, ``attribute_dim``, ``entity_dim``, ``n_actions``.
    """
    def __init__(self, cfg, dims):
        """Build encoder, consensus, GRU and Q-head from the configuration."""
        super().__init__()
        h = cfg.model.hidden
        self.mode = cfg.obs.mode
        self.na = dims['n_actions']
        self.m = cfg.model.n_roles
        self.d_c = dims['attribute_dim']
        self.d_psi = cfg.assumptions.d_psi
        self.K = cfg.consensus.K
        self.hidden = h
        from dycon.reconnect import RC_DIM
        self.rc = cfg.reconnect.mode == 'obs'
        from dycon.env.sensing import self_dim
        self.encoder = LocalEncoder(self.mode, dims['observation_dim'], self.d_c, dims['entity_dim'],
                                    self.na, h, cfg.model.n_head, rc_dim=RC_DIM if self.rc else 0,
                                    self_dim=self_dim(bool(cfg.obs.get('ego', False))))
        # --invader-psi: 4 numbers (seen, x, y, age) appended to psi; mode B needs the --ego global frame.
        from dycon.config import INVADER_REPORT_DIM
        self.inv = bool(cfg.model.get('invader_psi', False))
        self.inv_scale = float(cfg.assumptions.get('invader_age_scale', 10))
        self.consensus = PlanConsensus(h, self.d_c, self.d_psi, self.m, cfg.model.n_head,
                                       cfg.consensus.K, cfg.consensus.alpha, cfg.consensus.eps,
                                       cfg.consensus.tau_exp, cfg.assumptions.eps_loc,
                                       cfg.assumptions.message_age_increment,
                                       **(dict(id_slots=cfg.assumptions.agent_id_slots, id_dim=cfg.assumptions.agent_id_dim)
                                          if cfg.model.get('agent_id_embed') else {}),
                                       **(dict(d_extra=INVADER_REPORT_DIM) if self.inv else {}))
        self.d_msg_psi = self.consensus.d_psi                # psi as sent (d_psi, + 4 under --invader-psi)
        self.rnn = nn.GRUCell(h + self.na + self.m, h)       # input [e_i; a_prev; z_prev]
        self.q_head = nn.Sequential(nn.Linear(h + self.m + self.d_c, h), nn.ReLU(), nn.Linear(h, self.na))
        # Initialised inside a forked RNG: the random stream seen by every other network
        # (this agent, the mixer, the posterior) is exactly the one it was without the head.
        with torch.random.fork_rng(devices=[]):
            self.target_head = TargetHead(h, self.m, self.d_c)
        # --q-read-psi: created only when on, in a forked RNG, so every other module starts from the same weights
        # as without it; q_ctx has no bias, so an agent that heard nobody has exactly the plain Q-head.
        self.q_read = bool(cfg.model.get('q_read_psi', False))
        if self.q_read:
            d_ctx = int(cfg.assumptions.q_read_dim)
            with torch.random.fork_rng(devices=[]):
                self.psi_reader = PsiReader(h, self.d_c, self.d_msg_psi, d_ctx, cfg.model.n_head)
                self.q_ctx = nn.Linear(d_ctx, h, bias=False)
        if self.inv:   # same pattern: forked RNG, no bias (an agent without a report gets the plain Q-head input)
            with torch.random.fork_rng(devices=[]):
                self.q_inv = nn.Linear(INVADER_REPORT_DIM, h, bias=False)

    # ------------------------------------------------------------------ state
    def init_state(self, alive):
        """Carried state at the start of an episode.

        Agents active at step 0 are *not* treated as joiners (their previous
        activity is set to the current one); each starts holding only its own row.

        Args:
            alive: [B, N] activity at step 0.
        """
        B, N = alive.shape
        dev = alive.device
        z = lambda *s: torch.zeros(*s, device=dev)   # noqa: E731
        return dict(L=z(B, N, N, self.m), known=z(B, N, N), age=z(B, N, N),
                    cc=z(B, N, N, self.d_c), cpsi=z(B, N, N, self.d_msg_psi), hc=z(B, N, N),
                    h=z(B, N, self.hidden), z=z(B, N, self.m),
                    a=torch.zeros(B, N, dtype=torch.long, device=dev), alive=alive.clone())

    # ------------------------------------------------------- invader report
    def sighting(self, obs, alive):
        """``--invader-psi``: own invader report ``[B, N, 4]`` and own position ``[B, N, 2]`` (common frame).

        Only agent i's own observation is used: mode A its mask column ``m[i, N+7]`` (COPA's mask is 0 for an
        inactive invader), the invader entry of ``e`` (multiplied by that mask) and its own position ``o[i, 2:4]``
        (sim units); mode B + ``--ego`` its invader track ``ob_tok[i, N+7]`` ([p / L, type, q, age]) and
        ``ob_self[i, 12:14]`` (own p / L).
        """
        N = alive.shape[1]
        col = N + INVADER_LANDMARK
        if self.mode == 'A':
            seen = obs['m'][:, :, col] * alive
            pos = obs['e'][:, INVADER_LANDMARK, :2].unsqueeze(1) * seen.unsqueeze(-1)
            age = torch.zeros_like(seen)
            own = obs['o'][..., 2:4]
        else:
            seen = obs['ob_mask'][:, :, col] * alive
            tok = obs['ob_tok'][:, :, col]
            pos = tok[..., :2] * seen.unsqueeze(-1)
            age = tok[..., -1] * seen
            own = obs['ob_self'][..., 12:14]
        rep = torch.cat([seen.unsqueeze(-1), pos, (age / self.inv_scale * seen).unsqueeze(-1)], -1)
        return rep, own

    def merge_report(self, rep, inbox, link, alive, delay):
        """Adopt the freshest invader report received directly in this round (if fresher than the own one).

        The sender's report is the tail of its psi; a message delayed by ``d`` steps is ``d`` steps older.
        """
        inv_in = inbox['psi'][..., -rep.shape[-1]:]                                   # [B,l,4]
        direct = link * inbox['alive'].unsqueeze(1) * alive.unsqueeze(-1)             # [B,i,l]
        valid = direct * inv_in[..., 0].unsqueeze(1)                                  # [B,i,l]
        age_l = inv_in[..., 3] + delay.to(inv_in.dtype).unsqueeze(-1) / self.inv_scale  # [B,l]
        cand = torch.where(valid > 0, age_l.unsqueeze(1).expand_as(valid), torch.full_like(valid, NO_REPORT_AGE))
        best_age, idx = cand.min(-1)                                                  # [B,i]
        best = torch.gather(inv_in, 1, idx.unsqueeze(-1).expand(-1, -1, inv_in.shape[-1]))
        best = torch.cat([best[..., :3], best_age.unsqueeze(-1)], -1)
        own_age = torch.where(rep[..., 0] > 0, rep[..., 3], torch.full_like(rep[..., 3], NO_REPORT_AGE))
        take = ((valid.sum(-1) > 0) & (best_age < own_age)).unsqueeze(-1)
        return torch.where(take, best, rep) * alive.unsqueeze(-1)

    # ------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step of every agent.

        Args:
            obs: Local observation tensors (keys in :data:`LOCAL_KEYS`). ``c`` is the
                raw characteristic vector; ``links [B, K, N, N]``; ``delay [B]`` long.
            state: Carried state (see :meth:`init_state`); ``state['a']`` must hold
                the previous action.
            hist: List of the messages of previous steps (most recent last); each
                entry is the list of the K round messages of that step.
            T_r: Role temperature.

        Returns:
            ``(q [B,N,n_actions], new_state, msgs, aux)`` where ``msgs`` are this
            step's K round messages (append them to ``hist``) and ``aux`` holds
            ``P [B,N,N,m]``, ``z [B,N,m]``, ``own_logits [B,N,m]`` (L_i^(K)[i]),
            ``known [B,N,N]``, ``e``, ``h``, the read-only ``target_logits [B,N,4]`` and the plan
            logits ``L [B,N,N,m]`` (learner only: ``loss.div_temp``; not copied to the host by the policy).
        """
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon agent: ' + ', '.join(sorted(extra)))
        if self.rc and 'rc' not in obs:
            raise ValueError('reconnect obs option: the observation has no "rc" features')
        alive = obs['alive']
        a1 = alive.unsqueeze(-1)
        c = (obs['c'] - 0.5) * a1                     # centred as in COPA's tensorize
        a_oh = F.one_hot(state['a'], self.na).float()
        enc_in = dict(obs)
        if self.mode == 'A':
            enc_in['o'] = obs['o'] * a1
        e = self.encoder(enc_in, c, a_oh) * a1
        cons = self.consensus
        rep = own_pos = None
        if self.inv:
            rep, own_pos = self.sighting(obs, alive)
        st, psi, join = cons.prepare(state, e, c, alive, extra=rep)
        st['L'] = cons.initial_plan(st, e)
        loc = cons.local(e)
        B, N = alive.shape
        msgs = []
        inboxes = []
        h0 = None
        for k in range(self.K):
            if self.inv and k > 0:                      # send the report as updated by the previous rounds
                psi = torch.cat([psi[..., :-rep.shape[-1]], rep], -1)
            msg = cons.message(st, c, psi, alive)
            past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
            inbox = cons.select_inbox(msg, past, obs['delay'])
            inboxes.append(inbox)
            if k == 0:
                h0 = cons.join_hidden(e, inbox, obs['links'][:, 0], alive, join, state['h'])
            st = cons.round(st, e, alive, inbox, obs['links'][:, k], loc)
            if self.inv:
                rep = self.merge_report(rep, inbox, obs['links'][:, k], alive, obs['delay'])
            msgs.append(msg)
        if h0 is None:   # K = 0: no messages at all, a joiner starts from phi_w(0)
            nobody = empty_message(B, N, self.m, self.d_c, self.d_msg_psi, e.device)
            h0 = cons.join_hidden(e, nobody, torch.zeros(B, N, N, device=e.device), alive, join, state['h'])
        st = cons.expire(st)
        h = self.rnn(torch.cat([e, a_oh, state['z']], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        P, z = cons.plan(st, T_r)
        z = z * a1
        x = torch.cat([h, z, c], -1)
        heard = None
        if (self.q_read and inboxes) or self.inv:
            pre = self.q_head[0](x)
            if self.q_read and inboxes:
                ctx, heard = self.psi_reader(h, inboxes, obs['links'], alive)
                pre = pre + self.q_ctx(ctx)
            if self.inv:
                seen = rep[..., :1]
                pre = pre + self.q_inv(torch.cat([seen, (rep[..., 1:3] - own_pos) * seen, rep[..., 3:]], -1))
            q = self.q_head[2](F.relu(pre))
        else:
            q = self.q_head(x)
        idx = torch.arange(N, device=e.device)
        new_state = dict(st, h=h, z=z, alive=alive, a=state['a'])
        aux = dict(P=P, z=z, own_logits=st['L'][:, idx, idx], known=st['known'], e=e, h=h,
                   target_logits=self.target_head(h, z, c), L=st['L'])
        if heard is not None:
            aux['psi_heard'] = heard                    # senders heard this step (--q-read-psi; logging only)
        if self.inv:
            aux['inv_report'] = rep                     # final invader report (--invader-psi; logging only)
        return q, new_state, msgs, aux

    @staticmethod
    def epsilon_greedy(q, alive, epsilon, generator=None):
        """Greedy actions with probability 1 - epsilon, uniform random otherwise (per agent).

        Inactive agents always get action 0.
        """
        greedy = q.argmax(-1)
        rand = torch.randint(0, q.shape[-1], greedy.shape, device=q.device, generator=generator)
        explore = torch.rand(greedy.shape, device=q.device, generator=generator) < epsilon
        return torch.where(explore, rand, greedy) * alive.long()
