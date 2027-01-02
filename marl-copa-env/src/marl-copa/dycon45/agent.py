"""DyCon v4.5: shared learned values "robot x task", the same exact solver on every robot (user, 2027-01-01).

The agent is ladder step 5 (:class:`dycon4.aqmix_comm.AQAgent`: A-QMIX, GRU, own map, shared map, teammate tokens, own
skills as an input) plus a plan. One step of robot i:

1. **Map.** Own sightings enter the own map (one slot per invader).
2. **Own row.** One shared network scores every task k of the own map from the memory ``h_i`` and the task features
   (distance, travel time, own skill for that colour, load, ...): ``g_i[k]`` = gain for the TEAM over the private option
   (scout, or bring the load home). Tasks robot i does not know of, or cannot do, are marked :data:`NO`.
3. **Radio, K = 3 rounds.** Every robot sends its map and its table of rows (own row and relayed ones). Per row the newest
   version wins. So a row reaches every robot within 3 hops.
4. **Plan.** Every robot runs the same exact solver (:mod:`dycon45.solver`) on its table: one robot per target, home is the
   only shared one. A robot that was not heard for a while is filled in by a learned predictor.
   With message delay d the own row of d steps ago is used, the version the others hold (``sync_delay``).
5. **Action.** ``Q_i(h_i, job, target)``, job and target of the own task, as in v4.

Theorem (tests): no loss, no delay, every component of the radio graph of diameter <= K: all robots of a component hold the
same rows, so they compute the same plan, and no two of them share an exclusive target.

Arms: ``exchange: false`` (twin, ladder step 6): the gains are not sent; the teammates' rows always come from the predictor.
``values: hand`` (ladder step 7): :func:`dycon45.tasks45.hand_values` in place of both networks.
``encoder: local``: map and teammates are not tokens of the encoder (v4.2's information flow), own skills still are.
``encoder: goal`` (user 2027-01-02): values and memory as ``tokens``, but the action network reads only the robot itself, the
teammates in sight and its task (:meth:`V45Agent.act_state`). Resources and invaders reach the action only through the plan.

Training (:func:`value_losses`): the value's target is ``dQ_tot/dQ_i (max_a Q_i(task k) - max_a Q_i(private)) / UNIT``, which
makes the gains of different robots comparable. Exploration: with probability eps a robot claims one random task.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.encoder import MHA
from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import PlanConsensus
from dycon.modules.losses import TargetHead
from dycon4 import tasks
from dycon4.aqmix_comm import AQAgent
from dycon45 import solver, tasks45
from dycon45.tasks45 import N_LM, N_TASK

V45_STATE_KEYS = ('h', 'z', 'a', 'alive', 'map', 'jseed', 'jeps', 'L', 'known', 'age', 'rows')
D_PSI_V45 = 2 + tasks.N_HOLD + N_LM * tasks.MAP_FIELDS      # 56: own position, held colour, map with 3 invader slots
META = 1 + 2 + tasks.N_HOLD + 4                              # a row: [valid; position; held colour; skills and speed; gains]
D_ROW = META + N_TASK                                        # 20 (v4.6 appends more)
GAINS = slice(META, D_ROW)
NO = -1000.0                                                 # "cannot do this task"
CLAIM = 100.0                                                # gain of an explored task: wins the assignment
G_MAX = 50.0                                                 # learned gains are clipped to +-G_MAX
UNIT = 0.05                                                  # a learned gain of 1 = 0.05 of Q_tot: the usual gap between two
                                                             # jobs in trained v4.2 agents (median 0.03, 2026-12 seeds)
N_FEAT = 10


def task_inputs(f, hold, c):
    """Inputs of the value networks per (robot, task): ``[..., J, K, N_FEAT + 8]`` (``f``: :func:`tasks45.features`)."""
    K = f['dist'].shape[-1]
    res = f['is_res'].expand_as(f['dist'])
    x = torch.stack([res, 1 - res, f['dist'], f['age'], f['skill'], f['steps'] / 10.0, f['in_time'],
                     f['skill'] * f['valid']], -1)
    own = torch.cat([hold, c], -1).unsqueeze(-2)
    return torch.cat([x, f['rel'], own.expand(*own.shape[:-2], K, -1)], -1)


class TaskNet(nn.Module):
    """One score per (robot, task); the same weights for every task, so the number of tasks is free."""

    def __init__(self, h, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h + N_FEAT + 8, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.out = nn.Linear(h, n_out)

    def forward(self, mem, x):
        """``mem [..., J, h]``, ``x [..., J, K, F]`` -> ``[..., J, K, n_out]``."""
        mem = mem.unsqueeze(-2).expand(*x.shape[:-1], mem.shape[-1])
        return self.out(self.net(torch.cat([mem, x], -1)))


class V45Agent(AQAgent):
    """See the module docstring. Config section ``v45`` (``dycon45/config/defaults.yaml``)."""
    v45 = True
    d_row = D_ROW

    def __init__(self, cfg, dims):
        super().__init__(cfg, dims)
        check_config(cfg)
        g, h = cfg.v45, self.hidden
        self.m = tasks.N_JOBS
        self.job_explore = True
        self.exchange = bool(g.exchange)
        self.sync_delay = bool(g.sync_delay)
        self.hand = str(g['values']) == 'hand'
        self.row_ttl, self.forget = float(g.row_ttl), float(g.forget)
        self.lambda_val, self.lambda_pred5, self.lambda_int5 = float(g.lambda_val), float(g.lambda_pred), float(g.lambda_int)
        if str(g.encoder) == 'local':                       # the map and the teammates reach the action through the plan only
            self.use_map = self.use_comm = False
            del self.map_encode, self.mate_encode
        self.goal = str(g.encoder) == 'goal'
        if self.goal:                                       # the action network's own, narrow encoder
            d_own = self.agent_encode.in_features
            self.act_encode = nn.Linear(d_own, h)
            self.act_mate = nn.Linear(self.other_encode.in_features if self.mode == 'B' else d_own, h)
            self.act_mha = MHA(input_dim=h, hidden_dim=h, n_heads=cfg.model.n_head)
            self.act_mlp = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.value = TaskNet(h, 2)                          # [gain; score of the intent loss]
        self.private = nn.Linear(h, 1)                      # intent score of the private option
        self.predict = TaskNet(h, 1)                        # a teammate's gains as holder i estimates them
        self.q_head = nn.Sequential(nn.Linear(h + self.m + tasks.TAU_DIM, h), nn.ReLU(), nn.Linear(h, self.na))
        with torch.random.fork_rng(devices=[]):
            self.target_head = TargetHead(h, self.m, self.d_c)
        self.collect = False                                # set by the learner patch around the online unroll
        self._stash = []

    # ------------------------------------------------------------------ state
    def init_state(self, alive):
        B, N = alive.shape
        dev = alive.device
        z = lambda *s: torch.zeros(*s, device=dev)   # noqa: E731
        return dict(h=z(B, N, self.hidden), z=z(B, N, self.m), a=torch.zeros(B, N, dtype=torch.long, device=dev),
                    alive=alive.clone(), map=tasks.init_map(B, N, dev, N_LM),
                    jseed=torch.randint(0, tasks.HASH_MOD, (B, N)).float().to(dev), jeps=z(B, N),
                    L=z(B, N, N, self.d_row), known=z(B, N, N), age=z(B, N, N), rows=z(B, N, 2, self.d_row))

    def act_state(self, obs, c, a_oh):
        """``[B, N, h]``: what the action network knows besides its task: own state and skills, teammates in sight.

        No memory, no map, no resource and no invader (``encoder: goal``)."""
        alive = obs['alive']
        B, N = alive.shape
        if self.mode == 'B':
            own = torch.cat([obs['ob_self'] * alive.unsqueeze(-1), c, a_oh], -1)
            mates, seen = self.act_mate(obs['ob_tok'][..., :N, :]), obs['ob_mask'][..., :N]
        else:
            own = torch.cat([obs['o'] * alive.unsqueeze(-1), c, a_oh], -1)
            mates, seen = self.act_mate(own).unsqueeze(1).expand(B, N, N, -1), obs['m'][..., :N]
        seen = seen * (1 - torch.eye(N, device=alive.device))
        x = torch.cat([self.act_encode(own).unsqueeze(2), mates], 2)                    # [B, N, 1 + N, h]
        vis = torch.cat([alive.unsqueeze(-1), seen], -1) * alive.unsqueeze(-1)
        e = self.act_mha(x.reshape(B * N, N + 1, -1), vis.reshape(B * N, 1, N + 1))
        return self.act_mlp(e).view(B, N, -1) * alive.unsqueeze(-1)

    # -------------------------------------------------------------------- rows
    def own_row(self, M, own, hold, c, h_prev, jseed, jeps, alive):
        """The own row ``[B, N, D_ROW]`` and what the losses need (gains with gradient, intent scores, valid tasks)."""
        f = tasks45.features(M, own.unsqueeze(2), hold.unsqueeze(2), c.unsqueeze(2), self.prm)
        valid = f['valid'].squeeze(2)
        if self.hand:
            gain, valid = (x.squeeze(2) for x in tasks45.hand_values(f, own.unsqueeze(2), hold.unsqueeze(2), c.unsqueeze(2), self.prm))
            intent = torch.zeros_like(gain)
        else:
            out = self.value(h_prev.unsqueeze(2), task_inputs(f, hold.unsqueeze(2), c.unsqueeze(2))).squeeze(2)
            gain, intent = out[..., 0], out[..., 1]
        sent = torch.where(valid > 0, gain.detach().clamp(-G_MAX, G_MAX), torch.full_like(gain, NO))
        # exploration: one option drawn uniformly among the valid tasks and the private one, claimed in the row
        explored = (tasks.hash_uniform(jseed, 0) < jeps) & (alive > 0)
        u = torch.stack([(tasks._mix(jseed.long() * 64 + 32 + k) & (tasks.HASH_MOD - 1)).float() for k in range(N_TASK + 1)], -1)
        ok = torch.cat([valid, torch.ones_like(valid[..., :1])], -1)
        pick = torch.where(ok > 0, u, torch.full_like(u, -1.0)).argmax(-1)
        claim = torch.where(F.one_hot(pick, N_TASK + 1)[..., :N_TASK] > 0, torch.full_like(sent, CLAIM), torch.full_like(sent, NO))
        sent = torch.where(explored.unsqueeze(-1), claim, sent)
        row = torch.cat([torch.ones_like(own[..., :1]), own, hold, c, sent], -1) * alive.unsqueeze(-1)
        return row, gain, intent, valid, explored

    def mate_gains(self, M, T, h_prev):
        """Predicted gains ``[B, i, j, K]`` of every row's robot from holder i's map, and their valid tasks."""
        p, hold, c = T[..., 1:3], T[..., 3:3 + tasks.N_HOLD], T[..., 3 + tasks.N_HOLD:META]
        f = tasks45.features(M, p, hold, c, self.prm)
        if self.hand:
            return tasks45.hand_values(f, p, hold, c, self.prm)
        N = T.shape[2]
        mem = h_prev.unsqueeze(2).expand(-1, -1, N, -1)
        return self.predict(mem, task_inputs(f, hold, c)).squeeze(-1), f['valid']

    @staticmethod
    def newest(T, known, age, inbox, direct, delay):
        """Table after one round: per row the newest version among the held one and those received (own row never replaced)."""
        B, N = age.shape[:2]
        valid = direct.unsqueeze(-1) * inbox['known'].unsqueeze(1)                       # [B, i, l, j]
        r_age = (inbox['age'] + delay.view(B, 1, 1).to(age.dtype)).unsqueeze(1).expand_as(valid)
        cand = torch.where(valid > 0, r_age, torch.full_like(valid, tasks.BIG))
        best, l = cand.min(2)                                                           # [B, i, j]
        held = torch.where(known > 0, age, torch.full_like(age, tasks.BIG))
        take = (best < held) & ~torch.eye(N, dtype=torch.bool, device=age.device)
        row = inbox['L'][torch.arange(B, device=age.device).view(B, 1, 1), l,
                         torch.arange(N, device=age.device).view(1, 1, N)]                # [B, i, j, D]
        return (torch.where(take.unsqueeze(-1), row, T), torch.where(take, torch.ones_like(known), known),
                torch.where(take, best, age))

    # -------------------------------------------------------------------- step
    def forward_step(self, obs, state, hist, T_r):
        """One decision step of every robot (see the module docstring)."""
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon v4.5 agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        B, N = alive.shape
        dev = alive.device
        a1 = alive.unsqueeze(-1)
        c_raw = obs['c'] * a1
        c = (obs['c'] - 0.5) * a1
        a_oh = F.one_hot(state['a'], self.na).float()
        idx = torch.arange(N, device=dev)
        eye = torch.eye(N, device=dev).unsqueeze(0)
        delay = obs['delay']
        inp = tasks.local_inputs(obs, self.mode, alive, all_invaders=True)
        pad = N_LM - inp['seen'].shape[-1]
        if pad:                                                                        # unused invader slots stay empty
            inp.update(seen=F.pad(inp['seen'], (0, pad)), age=F.pad(inp['age'], (0, pad)), pos=F.pad(inp['pos'], (0, 0, 0, pad)))
        own, hold = inp['own'], inp['hold']
        join = alive * (1 - state['alive'])
        keep = (alive * (1 - join)).unsqueeze(-1)
        h_prev = state['h'] * keep
        M = tasks.observe(state['map'], inp, self.prm, alive)
        # ---- the own row, then the table of the last step (older by one step)
        row, gain, intent, valid, explored = self.own_row(M, own, hold, c_raw, h_prev, state['jseed'], state['jeps'], alive)
        known = state['known'] * keep * (state['age'] + 1 <= self.forget).float() * (1 - eye) + eye * a1
        age = (state['age'] + 1) * known * (1 - eye)
        T = torch.where(eye.unsqueeze(-1) > 0, row.unsqueeze(2).expand(B, N, N, -1), state['L'] * known.unsqueeze(-1))
        # ---- radio
        psi = tasks.psi_from_map(own, hold, M, self.prm)
        msgs, heard, mate_feat = [], torch.zeros(B, N, N, device=dev), None
        T, talk = self.start_rounds(T, h_prev, gain, valid, explored, alive)
        for k in range(self.K):
            sent = T if self.exchange else torch.cat([T[..., :META], torch.zeros_like(T[..., META:])], -1)
            msg = dict(L=sent, known=known, age=age, c=c, psi=psi, alive=alive)
            past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
            inbox = PlanConsensus.select_inbox(msg, past, delay)
            direct = obs['links'][:, k] * inbox['alive'].unsqueeze(1) * a1
            if k == 0:
                mate_feat = torch.cat([inbox['psi'][..., :2 + tasks.N_HOLD], inbox['c']], -1)
            heard = torch.maximum(heard, direct)
            M = tasks.merge(M, inbox['psi'], direct, delay, self.prm, alive)
            psi = tasks.psi_from_map(own, hold, M, self.prm)
            T, known, age = self.newest(T, known, age, inbox, direct, delay)
            T = self.after_round(k, talk, T, inbox, direct)
            msgs.append(msg)
        row = T[:, idx, idx]                                                           # as sent in the last round
        # ---- encoder and memory (ladder step 5)
        e = self.encode_tokens(obs, c, a_oh, M, mate_feat, heard)
        h = self.rnn(e.reshape(B * N, -1), h_prev.reshape(B * N, -1)).view(B, N, -1) * a1
        # ---- the plan
        g_pred, v_pred = self.mate_gains(M, T, h_prev)                                  # [B, i, j, K]
        plan = self.plan(T, known, age, g_pred.detach(), v_pred, row, state['rows'], delay)
        task, free_j = plan['task'], plan['free']                                       # [B, i, j]
        w = self.soft_choice(talk) if torch.is_grad_enabled() else None                # [B, N, 1 + K], v4.6 only
        mine = task[:, idx, idx]
        here = (M[..., 1:, tasks.F_INFO] * M[..., 1:, tasks.F_PRES])                   # [B, N, K] still there, as far as i knows
        can = here * torch.cat([hold[..., :1].expand(-1, -1, tasks.INVADER - 1), torch.ones_like(here[..., tasks.INVADER - 1:])], -1)
        ok = can.gather(-1, mine.clamp_min(0).unsqueeze(-1)).squeeze(-1) > 0
        mine = torch.where((mine >= 0) & ok, mine, torch.full_like(mine, -1))
        scouts = ((task < 0) & free_j & (known > 0)).float() * (1 - eye)               # the other scouts in i's plan
        before = (scouts * (idx.view(1, N) < idx.view(N, 1)).float()).sum(-1)
        n_scouts = scouts.sum(-1) + 1

        def option(t):
            """(job one-hot, tau, target) of own task ``t [B, N]``."""
            tau, tgt, lm = tasks45.targets(M, own, hold, t, before, n_scouts, self.prm)
            return F.one_hot(tasks45.job_of(lm, hold), self.m).float(), tau, tgt
        z, tau, target = option(mine)
        z_in, tau_in = z, tau
        need_all = w is not None or (self.collect and torch.is_grad_enabled())
        if need_all:                                                                   # every option of the own robot
            opts = [option(torch.full_like(mine, k)) for k in range(-1, N_TASK)]
            z_all, tau_all = torch.stack([o[0] for o in opts], 2), torch.stack([o[1] for o in opts], 2)   # [B, N, 1 + K, .]
        if w is not None:                                                              # v4.6: straight-through choice
            hard = F.one_hot(mine + 1, N_TASK + 1).float()
            st = (hard + w - w.detach()).unsqueeze(-1)
            z_in, tau_in = (st * z_all).sum(2), (st * tau_all).sum(2)
        h_act = self.act_state(obs, c, a_oh) if self.goal else h
        q = self.q_head(torch.cat([h_act, z_in * a1, tau_in * a1], -1))
        if self.collect and torch.is_grad_enabled():
            with torch.no_grad():
                x = torch.cat([h_act.unsqueeze(2).expand(B, N, N_TASK + 1, -1), z_all, tau_all], -1)
                V = self.q_head(x).max(-1)[0]                                          # [B, N, 1 + K]
            self._stash.append(dict(gain=gain, intent=intent, private=self.private(h_prev).squeeze(-1), valid=valid, can=can,
                                    diff=V[..., 1:] - V[..., :1], q=q.detach(), alive=alive, g_pred=g_pred, v_pred=v_pred,
                                    known=known, **self.stash_extra(talk)))
        # ---- carried state and outputs
        rows = torch.stack([row, state['rows'][:, :, 0] * keep], 2)
        new_state = dict(h=h, z=z * a1, a=state['a'], alive=alive, map=M, jseed=tasks.next_seed(state['jseed']),
                         jeps=state['jeps'], L=T, known=known, age=age, rows=rows)
        with torch.no_grad():
            lm = torch.where(task >= 0, task + 1, torch.where(free_j, torch.full_like(task, -1), torch.zeros_like(task)))
            P = F.one_hot(tasks45.job_of(lm, T[..., 3:3 + tasks.N_HOLD]), self.m).float() * known.unsqueeze(-1)
            P = torch.where(eye.unsqueeze(-1) > 0, z.unsqueeze(2).expand(B, N, N, -1), P) * known.unsqueeze(-1)
            disagree = plan_disagreement(task, heard, alive)
        job = torch.where(alive > 0, z.argmax(-1), torch.full_like(mine, -1))
        aux = dict(P=P, z=z * a1, own_logits=torch.zeros(B, N, self.m, device=dev), known=known, e=e, h=h, L=P,
                   target_logits=self.target_head(h, z * a1, c), target=target * a1, job=job, heard=heard,
                   task=torch.where(alive > 0, mine, torch.full_like(mine, -2)), plan=task, explored=explored.float(),
                   stat_cons_disagree=disagree)
        return q, new_state, msgs, aux

    # ------------------------------------------------------------ hooks of v4.6, and the plan
    def start_rounds(self, T, h_prev, gain, valid, explored, alive):
        """(table, state of the negotiation)."""
        return T, None

    def after_round(self, k, talk, T, inbox, direct):
        return T

    def soft_choice(self, talk):
        return None

    def stash_extra(self, talk):
        return {}

    def step_loss(self, s, target, ok):
        """Extra loss of one stashed step (``target``: value targets, ``ok``: the tasks they hold for)."""
        return None

    def solve(self, gain, ok):
        return solver.assign(gain, ok)

    def table_gains(self, T, known, age, g_pred, v_pred):
        """Gains per row: received ones while they are fresh, else the predictor's ``(gain, valid) [B, i, j, K]``."""
        got = T[..., GAINS]
        fresh = ((age <= self.row_ttl) & (known > 0)).unsqueeze(-1) if self.exchange else torch.zeros_like(got, dtype=torch.bool)
        gain = torch.where(fresh, got, g_pred.clamp(-G_MAX, G_MAX))
        ok = torch.where(fresh, got > NO / 2, v_pred > 0) & (known > 0).unsqueeze(-1)
        return gain, ok

    def plan(self, T, known, age, g_pred, v_pred, row, old_rows, delay):
        """Assignment on every robot's own table: ``task [B, i, j]`` (-1 = private option) and who is free."""
        B, N = age.shape[:2]
        mine = row
        if self.exchange and self.sync_delay:                                          # the version the teammates hold now
            past = torch.cat([row.unsqueeze(2), old_rows], 2)                          # [B, N, 3, D]: 0, 1, 2 steps ago
            then = past.gather(2, delay.view(B, 1, 1, 1).expand(B, N, 1, past.shape[-1])).squeeze(2)
            mine = torch.where(then[..., :1] > 0, then, row)
        eye = torch.eye(N, dtype=torch.bool, device=age.device).view(1, N, N, 1)
        T = torch.where(eye, mine.unsqueeze(2).expand_as(T), T)
        gain, ok = self.table_gains(T, known, age, g_pred, v_pred)
        gain = torch.where(eye, mine[..., GAINS].unsqueeze(2).expand_as(gain), gain)
        ok = torch.where(eye, (mine[..., GAINS] > NO / 2).unsqueeze(2).expand_as(ok), ok) & (known > 0).unsqueeze(-1)
        return dict(task=self.solve(gain, ok), free=T[..., 3] > 0.5)


def plan_disagreement(task, heard, alive):
    """``[B]`` share of the pairs (i, l) of one radio component where i's plan for l is not l's own plan (NaN: no pair)."""
    from dycon43.consensus import reach
    N = alive.shape[1]
    idx = torch.arange(N, device=alive.device)
    pair = (alive.unsqueeze(-1) * alive.unsqueeze(-2)) > 0
    comp = reach((heard > 0) & pair, N - 1) & pair & ~torch.eye(N, dtype=torch.bool, device=alive.device)
    wrong = comp & (task != task[:, idx, idx].unsqueeze(1))
    n = comp.flatten(1).sum(-1).float()
    return torch.where(n > 0, wrong.flatten(1).sum(-1).float() / n.clamp_min(1), torch.full_like(n, float('nan')))


def value_losses(agent, learner, b):
    """``(named losses, statistics)`` of the stashed online steps of one batch of windows.

    * ``L_val``: own gains vs ``dQ_tot/dQ_i (max_a Q_i(task) - max_a Q_i(private)) / UNIT``, MSE over the tasks the robot can do;
    * ``L_pred``: predicted gains of a teammate vs that teammate's own gains (stop-gradient), MSE;
    * ``L_int``: cross-entropy of the second output vs the first landmark the robot really used in the next 12 steps.
    """
    zero = torch.zeros((), device=b['a'].device)
    l_val, l_pred, l_step, size, hit = zero, zero, None, zero, zero
    steps = agent._stash
    for t, s in enumerate(steps):
        al = s['alive'].unsqueeze(-1)
        qa = s['q'].gather(-1, b['a'][:, t].unsqueeze(-1)).squeeze(-1).requires_grad_(True)
        w = torch.autograd.grad(learner._mix(learner.mixer, b, t, qa).sum(), qa)[0].detach()          # dQ_tot / dQ_i
        target = (w.unsqueeze(-1) * s['diff'] / UNIT).clamp(-G_MAX, G_MAX)
        ok = s['valid'] * s['can'] * al
        l_val = l_val + (((s['gain'] - target) ** 2) * ok).sum() / ok.sum().clamp_min(1)
        size = size + (target.abs() * ok).sum() / ok.sum().clamp_min(1)
        more = agent.step_loss(s, target, ok)
        if more is not None:
            l_step = more if l_step is None else l_step + more
        N = s['alive'].shape[1]
        off = 1 - torch.eye(N, device=al.device)
        both = s['v_pred'] * s['valid'].unsqueeze(1) * (s['known'] * off).unsqueeze(-1) * al.unsqueeze(1) * al.unsqueeze(2)
        said = s.get('shown', s['gain']).detach().unsqueeze(1)
        n_both = both.sum().clamp_min(1)
        scale = ((said ** 2 * both).sum() / n_both).clamp_min(1)                       # v4.6's scores are larger than v4.5's gains
        l_pred = l_pred + (((s['g_pred'] - said) ** 2) * both).sum() / n_both / scale
    n = max(1, len(steps))
    l_int = zero
    if 'intent_label' in b and steps:
        s, lab = steps[0], b['intent_label']                                          # -1 none, 0 home, k = landmark k
        score = torch.cat([s['private'].unsqueeze(-1), torch.where(s['valid'] > 0, s['intent'], torch.full_like(s['intent'], -1e9))], -1)
        at = lab.clamp_min(0)
        ok = ((lab >= 0) & (score.gather(-1, at.unsqueeze(-1)).squeeze(-1) > -1e8)).float() * s['alive']
        ce = F.cross_entropy(score.flatten(0, 1), at.flatten(), reduction='none').view_as(ok)
        l_int = (torch.where(ok > 0, ce, torch.zeros_like(ce))).sum() / ok.sum().clamp_min(1)
        hit = ((score.argmax(-1) == at).float() * ok).sum() / ok.sum().clamp_min(1)
        labelled = ok.sum() / s['alive'].sum().clamp_min(1)
    else:
        labelled = zero
    losses = dict(val_loss=l_val / n, pred_loss=l_pred / n, int_loss=l_int)
    if l_step is not None:
        losses['neg_loss'] = l_step / n
    return losses, \
        dict(value_target_abs=size / n, int_acc=hit, int_labelled=labelled)


def check_config(cfg):
    """Refuse settings v4.5 does not implement."""
    g = cfg.v45
    if str(g['values']) not in ('learned', 'hand') or str(g.encoder) not in ('tokens', 'local', 'goal'):
        raise ValueError('v45.values must be learned or hand, v45.encoder tokens, local or goal')
    if not (cfg.v4.get('aq_map') and cfg.v4.get('aq_comm') and cfg.v4.get('aq_share_map', True) and cfg.v4.get('aq_gru', True)):
        raise ValueError('DyCon v4.5 is ladder step 5 plus a plan: v4.aq_map, aq_comm, aq_share_map and aq_gru must be true')
    if str(g['values']) == 'hand' and max(float(g.lambda_val), float(g.lambda_pred), float(g.lambda_int)) > 0:
        raise ValueError('hand-written values have no value, prediction or intent loss: set the three v45.lambda_* to 0')
