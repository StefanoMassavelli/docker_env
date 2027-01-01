"""A-QMIX with a carried memory and DyCon v4's communication, as extra observation tokens (fair baselines, 2026-11-27).

Same paradigm as A-QMIX: one parameter-shared Q-network per agent, COPA's monotonic mixer, TD only. No plan, no
consensus, no jobs, no target decoding. What is added, each switchable (``v4`` section of the config):

* **carried memory** (default): ``h_i = GRUCell(128 -> 128)(e_i, h_i^prev)`` kept for the whole episode (stock
  A-QMIX only remembers one step and restarts every training window from 0). The DyCon learner stores the state
  at the window start, so training replays the real memory.
* ``v4.aq_map``: agent i's own **map** (:mod:`dycon4.tasks`: remembered resources, predicted invader, "taken"
  facts) as 8 extra tokens ``[x, y, type one-hot (5), present, age / 10]``, visible to agent i only.
* ``v4.aq_comm``: v4's **radio** (K rounds, range, loss, delay): every agent sends ``(id, c, psi)`` with
  ``psi = [position; held colour; map]`` (46 numbers, no plan rows); after each round the receiver merges the maps
  it received (freshest wins) and gets one **teammate token** ``[position, held colour, c - 0.5]`` per sender it
  heard this step.
* ``v4.aq_share_map: false`` (ladder steps 2 to 4, 2027-01-01): the radio carries only ``(id, c, position, held colour)``;
  no map is sent or merged.
* ``v4.aq_gru: false`` (ladder step 2): no carried memory; as in stock A-QMIX the GRU reads the encoder output of the
  previous step instead of its own state.
* ``v4.full_mask``: the observation tokens use the global mask ``M*`` (A-QMIX-full) instead of ``M_i``.

Per agent i the attention runs over its own token set (own token first = the only query):
``[own agent token; 6 agent tokens; 8 landmark tokens; 8 map tokens; 6 teammate tokens]`` with COPA's masked MHA,
then the ``personal`` MLP -> e_i (128); GRU -> h_i; ``Q_i = MLP(128 -> 128 -> 5)(h_i)``.

The DyCon learner reads plan outputs (``P``, ``z``, ...) for its statistics; this agent returns constant dummies
(2 uniform "roles", no gradient) and the configs switch every DyCon loss off (``training.legacy``, ``use_*: false``).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS, DyConAgent
from dycon.modules.consensus import PlanConsensus
from dycon.modules.encoder import MHA
from dycon.modules.losses import TargetHead
from dycon4 import tasks

AQ_STATE_KEYS = ('h', 'z', 'a', 'alive', 'map')
M_DUMMY = 2                                     # dummy "roles" for the learner's plan statistics
LM_TYPE = torch.tensor([[1, 0, 0, 0, 0]] + [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]] * 2 + [[0, 0, 0, 0, 1]],
                       dtype=torch.float32)     # [8, 5]: home, r, g, b, r, g, b, invader (as COPA's entity types)
MAP_TOKEN = 2 + 5 + 2                           # x, y, type, present, age
MATE_PSI = 2 + tasks.N_HOLD                     # position, held colour: all that is sent without map sharing
MATE_TOKEN = MATE_PSI + 4                       # + c


class AQAgent(nn.Module):
    """A-QMIX network with carried memory (+ own map, + v4 communication, + full mask), DyCon-agent interface.

    Args:
        cfg: Configuration with ``v4.baseline: aq`` and the switches ``aq_map``, ``aq_comm``, ``full_mask``.
        dims: ``observation_dim``, ``attribute_dim``, ``entity_dim``, ``n_actions``.
    """
    def __init__(self, cfg, dims):
        """Token encoders, COPA's MHA, personal MLP, GRU, Q-head (+ an unused diagnostic head for the learner)."""
        super().__init__()
        check_config(cfg)
        v4 = cfg.v4
        h = cfg.model.hidden
        self.mode = cfg.obs.mode
        self.na = dims['n_actions']
        self.d_c = dims['attribute_dim']
        self.hidden = h
        self.m = M_DUMMY
        self.use_map = bool(v4.get('aq_map', False))
        self.use_comm = bool(v4.get('aq_comm', False))
        self.full = bool(v4.get('full_mask', False))
        self.needs_full_mask = self.full
        self.share_map = self.use_comm and bool(v4.get('aq_share_map', True))
        self.carry = bool(v4.get('aq_gru', True))
        self.K = int(cfg.consensus.K) if self.use_comm else 0
        self.d_psi = self.d_msg_psi = int(cfg.assumptions.d_psi)
        self.prm = tasks.MapParams.from_cfg(cfg)
        d_own, d_other = dims['observation_dim'], dims['entity_dim']
        if self.mode == 'B':                       # onboard sensor: own features and one token per tracked entity
            from dycon.env.sensing import TOKEN_DIM, self_dim
            d_own, d_other = self_dim(True), TOKEN_DIM
        self.agent_encode = nn.Linear(d_own + self.d_c + self.na, h)
        self.other_encode = nn.Linear(d_other, h)
        if self.use_map:
            self.map_encode = nn.Linear(MAP_TOKEN, h)
        if self.use_comm:
            self.mate_encode = nn.Linear(MATE_TOKEN, h)
        self.mha = MHA(input_dim=h, hidden_dim=h, n_heads=cfg.model.n_head)
        self.personal = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.rnn = nn.GRUCell(h, h)
        self.q_head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, self.na))
        with torch.random.fork_rng(devices=[]):
            self.target_head = TargetHead(h, self.m, self.d_c)     # required by the learner; unused (use_target off)

    # ------------------------------------------------------------------ state
    def init_state(self, alive):
        """Carried state: memory h, previous action, activity, map (+ dummy z for the learner)."""
        B, N = alive.shape
        dev = alive.device
        return dict(h=torch.zeros(B, N, self.hidden, device=dev), z=torch.zeros(B, N, self.m, device=dev),
                    a=torch.zeros(B, N, dtype=torch.long, device=dev), alive=alive.clone(),
                    map=tasks.init_map(B, N, dev))

    # ----------------------------------------------------------------- tokens
    def map_tokens(self, M):
        """``[B, N, 8, 9]`` map tokens and their visibility ``[B, N, 8]`` (info = 1)."""
        B, N = M.shape[:2]
        typ = LM_TYPE.to(M.device)
        typ = torch.cat([typ, typ[-1:].expand(M.shape[2] - tasks.N_LM, -1)], 0)       # one slot per invader
        typ = typ.view(1, 1, -1, 5).expand(B, N, -1, -1)
        tok = torch.cat([M[..., tasks.F_X:tasks.F_Y + 1], typ, M[..., tasks.F_PRES:tasks.F_PRES + 1],
                         M[..., tasks.F_AGE:] / self.prm.age_scale], -1)
        return tok * M[..., tasks.F_INFO:tasks.F_INFO + 1], M[..., tasks.F_INFO]

    def encode_tokens(self, obs, c, a_oh, M, mate_feat, heard):
        """``e_i [B, N, h]``: own token = query over [agents; landmarks; map; teammates] (each part if switched on)."""
        alive = obs['alive']
        B, N = alive.shape
        a1 = alive.unsqueeze(-1)
        eye = torch.eye(N, device=alive.device).unsqueeze(0)
        if self.mode == 'B':                                                           # egocentric tokens, one set per agent
            ha = self.agent_encode(torch.cat([obs['ob_self'] * a1, c, a_oh], -1))
            parts, vis = [self.other_encode(obs['ob_tok'])], [obs['ob_mask']]
        else:
            mask = obs['ms'] if self.full else obs['m']                                # [B, N, N + 8]
            ha = self.agent_encode(torch.cat([obs['o'] * a1, c, a_oh], -1))             # [B, N, h]
            he = self.other_encode(obs['e'])                                           # [B, 8, h]
            parts = [ha.unsqueeze(1).expand(B, N, N, -1), he.unsqueeze(1).expand(B, N, -1, -1)]
            vis = [mask[..., :N] * (1 - eye), mask[..., N:]]                           # own token only as the query
        if self.use_map:
            mt, mv = self.map_tokens(M)
            parts.append(self.map_encode(mt))
            vis.append(mv)
        if self.use_comm:
            if mate_feat is None:
                mate_feat = torch.zeros(B, N, MATE_TOKEN, device=alive.device)
            parts.append(self.mate_encode(mate_feat).unsqueeze(1).expand(B, N, N, -1))
            vis.append(heard)
        x = torch.cat([ha.unsqueeze(2)] + parts, 2)                                    # [B, N, n, h]
        vm = torch.cat([alive.unsqueeze(-1)] + vis, -1) * a1                           # [B, N, n]
        n = x.shape[2]
        return self.personal(self.mha(x.reshape(B * N, n, -1), vm.reshape(B * N, 1, n))).view(B, N, -1) * a1

    # ------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step of every agent (DyCon-agent interface; ``T_r`` unused).

        Returns:
            ``(q [B,N,5], new_state, msgs, aux)``; ``msgs`` = this step's K messages (``aq_comm``), ``aux`` the dummy
            plan outputs the learner logs plus ``e``, ``h`` and ``heard`` (teammate tokens visible, [B, N, N]).
        """
        allowed = LOCAL_KEYS[self.mode] | ({'ms'} if self.full else set())
        extra = set(obs) - allowed
        if extra:
            raise ValueError('Non-local inputs passed to the A-QMIX+comm agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        B, N = alive.shape
        dev = alive.device
        a1 = alive.unsqueeze(-1)
        c = (obs['c'] - 0.5) * a1
        a_oh = F.one_hot(state['a'], self.na).float()
        # --- map (own sightings, then the radio rounds)
        M = state['map']
        msgs, heard = [], torch.zeros(B, N, N, device=dev)
        mate_feat = None
        if self.use_map or self.use_comm:
            inp = tasks.local_inputs(obs, self.mode, alive, all_invaders=True)
            M = tasks.fit_map(M, inp['seen'].shape[-1])
            M = tasks.observe(M, inp, self.prm, alive)
            psi = tasks.psi_from_map(inp['own'], inp['hold'], M, self.prm) if self.share_map else \
                torch.cat([inp['own'], inp['hold']], -1)
            zeros_known = torch.zeros(B, N, N, device=dev)
            for k in range(self.K):
                msg = dict(L=torch.zeros(B, N, N, self.m, device=dev), known=zeros_known, age=zeros_known,
                           c=c, psi=psi, alive=alive)                               # no plan rows are sent
                past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
                inbox = PlanConsensus.select_inbox(msg, past, obs['delay'])
                direct = obs['links'][:, k] * inbox['alive'].unsqueeze(1) * a1         # [B, i, l]
                if k == 0:
                    mate_feat = torch.cat([inbox['psi'][..., :2 + tasks.N_HOLD], inbox['c']], -1)   # [B, l, 10]
                heard = torch.maximum(heard, direct)
                if self.share_map:
                    M = tasks.merge(M, inbox['psi'], direct, obs['delay'], self.prm, alive)
                    psi = tasks.psi_from_map(inp['own'], inp['hold'], M, self.prm)
                msgs.append(msg)
        e = self.encode_tokens(obs, c, a_oh, M, mate_feat, heard)
        eye = torch.eye(N, device=dev).unsqueeze(0)
        # --- memory and action (a joiner starts from h = 0)
        join = alive * (1 - state['alive'])
        h_prev = state['h'] * (1 - join).unsqueeze(-1) * a1
        h = self.rnn(e.reshape(B * N, -1), h_prev.reshape(B * N, -1)).view(B, N, -1) * a1
        q = self.q_head(h)
        # --- dummy plan outputs for the learner's logging (uniform, constant, no gradient)
        known = (eye * alive.unsqueeze(-1)).expand(B, N, N)
        P = known.unsqueeze(-1) * (1.0 / self.m)
        z = a1.expand(B, N, self.m) * (1.0 / self.m)
        new_state = dict(h=h if self.carry else e, z=z, a=state['a'], alive=alive, map=M)
        aux = dict(P=P, z=z, own_logits=torch.zeros(B, N, self.m, device=dev), known=known, e=e, h=h,
                   target_logits=torch.zeros(B, N, TargetHead.N_CLASSES, device=dev),
                   L=torch.zeros(B, N, N, self.m, device=dev), heard=heard)
        return q, new_state, msgs, aux

    epsilon_greedy = staticmethod(DyConAgent.epsilon_greedy)


def check_config(cfg):
    """Refuse configurations this baseline does not implement."""
    if cfg.obs.mode == 'B' and (not cfg.obs.get('ego', False) or cfg.v4.get('full_mask')):
        raise ValueError('the A-QMIX+comm baseline in observation mode B needs --ego (maps in a common frame) and a local mask')
    plan = bool((cfg.get('v45') or {}).get('enabled'))         # DyCon v4.5 / v4.6 build on this agent and add a plan
    if int(cfg.model.n_roles) != (tasks.N_JOBS if plan else M_DUMMY):
        raise ValueError('the A-QMIX+comm baseline needs model.n_roles = %d (dummy plan outputs); v4.5 and v4.6 need the %d jobs'
                         % (M_DUMMY, tasks.N_JOBS))
    share = bool(cfg.v4.get('aq_share_map', True))
    want = tasks.D_PSI if share or not cfg.v4.get('aq_comm') else MATE_PSI
    if plan:
        want = MATE_PSI + 10 * tasks.MAP_FIELDS                # the map with three invader slots
    if int(cfg.assumptions.d_psi) != want:
        raise ValueError('the A-QMIX+comm baseline needs assumptions.d_psi = %d here' % want)
    if cfg.reconnect.mode != 'off':
        raise ValueError('the A-QMIX+comm baseline needs reconnect.mode = off (no steering of isolated agents)')
    if not cfg.training.get('legacy'):
        raise ValueError('the A-QMIX+comm baseline needs training.legacy = true (no DyCon plan losses / statistics)')
    lo = cfg.loss
    on = [k for k in ('use_acc', 'use_mi', 'use_coh', 'use_balance', 'use_target') if lo.get(k)]
    if on:
        raise ValueError('the A-QMIX+comm baseline trains with TD only; switch off: ' + ', '.join(on))
    if not bool(cfg.v4.get('aq_comm')) and int(cfg.consensus.K) != 0:
        raise ValueError('without v4.aq_comm the baseline sends nothing: set consensus.K = 0')
