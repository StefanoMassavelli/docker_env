"""DyCon v4.6: DyCon v4.5 (:class:`dycon45.agent.V45Agent`) with a LEARNED negotiation in place of the exact solver.

Map, encoder, tasks, own values and losses are v4.5's. What differs, per step of robot i:

1. Start: scores ``s_i[k]`` = own learned gains, and a hidden message ``m_i`` (16 numbers) from the memory.
2. Three radio rounds (a score moves by at most :data:`MOVE`); every message carries the robot's current scores and ``m_i``. After rounds 1 and 2 each robot reads
   the messages of that round with attention (one query per task) and changes its own scores and ``m_i``. Round 3 carries
   the final scores. No robot ever changes the scores of another robot.
3. Last check (:func:`claim_check`, no parameters): a robot takes its best task, unless a known teammate claims that task
   with a higher score; then its next best one.

Training: gradients flow through the messages, in two ways.
* TD loss: the chosen job and target enter Q as a straight-through choice over the softmax of the final scores.
* ``L_neg``: minus the expected team pay-off of the soft choices under the last check, where a target claimed twice goes to
  the higher score: ``sum_k sum_i w_i[k] v_i[k] prod_{j ahead of i} (1 - w_j[k])``, ``v`` = the value targets of L_val. A robot
  learns to leave a task to a teammate that gains more, and to look for another one when a teammate is ahead. Plus the
  entropy of the choice: the best score is then the own gain times the chance that nobody ahead takes the task, minus
  what the teammates behind lose. Without it every score ran to the limit :data:`MOVE` and the tasks looked alike.
  (First version: a target claimed twice paid nobody. Similar robots then all scored below 0 and nobody went.)
  The TD loss alone only makes Q more accurate, it does not prefer better choices.

Twin (``v45.exchange: false``): no scores and no ``m`` are sent; teammates' final scores come from the predictor.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon4 import tasks
from dycon45.agent import D_ROW, G_MAX, GAINS, NO, V45Agent
from dycon45.solver import SCALE

VER = D_ROW                 # row index of the version: how often the scores changed in this step
D_MSG = 16                  # hidden numbers per message
MOVE = 5.0                  # the negotiation moves a score by at most this much (unbounded, L_neg makes the scores grow for ever)


def claim_check(score, ok):
    """Everybody takes the best task it can keep: ``task [..., N]``, -1 = private option.

    The highest positive score of the table wins its task, then the next highest among the robots and tasks left: the
    result of "take the next best if a teammate claims it with a higher score", repeated until nobody has to move.
    Scores are compared with 5 decimals, ties go to the lower robot, then the lower task.
    """
    N, K = score.shape[-2:]
    s = score.double().mul(SCALE).round().long()
    s = torch.where((ok > 0) & (s > 0), s, torch.zeros_like(s)).reshape(-1, N, K)
    out = torch.full(s.shape[:2], -1, dtype=torch.long, device=s.device)
    row = torch.arange(s.shape[0], device=s.device)
    order = torch.arange(N * K, device=s.device)
    for _ in range(min(N, K)):
        at = (s.flatten(1) * (N * K) - order).argmax(-1)
        j, k = at // K, at % K
        won = s[row, j, k] > 0
        out[row, j] = torch.where(won, k, out[row, j])
        s = s.clone()
        s[row, j] = 0
        s[row, :, k] = 0
    return out.view(*score.shape[:-1])


class Negotiator(nn.Module):
    """Attention over the messages of one round: change of the own scores and new hidden message (shared by the rounds and the tasks)."""

    def __init__(self, h, d=32):
        super().__init__()
        self.first = nn.Linear(h, D_MSG)
        self.query = nn.Linear(h + D_MSG + 2, d)
        self.key, self.val = nn.Linear(D_MSG + 2, d), nn.Linear(D_MSG + 2, d)
        self.null = nn.Parameter(torch.zeros(d))                        # "no message": always there
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.hidden = nn.Linear(D_MSG + d, D_MSG)
        nn.init.zeros_(self.score[-1].weight)                           # start: scores = own values, as in v4.5
        nn.init.zeros_(self.score[-1].bias)
        self.d = d

    @staticmethod
    def per_task(s, m):
        """``[..., K, D_MSG + 2]``: hidden message, scaled score and validity of each task."""
        ok = (s > NO / 2).to(s.dtype)
        return torch.cat([m.unsqueeze(-2).expand(*s.shape, D_MSG), (ok * s / 10).unsqueeze(-1), ok.unsqueeze(-1)], -1)

    def forward(self, h, s, m, s_in, m_in, direct):
        """``h [B,N,h]``, own ``s [B,N,K]``, ``m [B,N,16]``; received ``s_in, m_in [B,N,.]`` of every sender; ``direct [B,i,l]``."""
        q = self.query(torch.cat([h.unsqueeze(2).expand(*s.shape, h.shape[-1]), self.per_task(s, m)], -1))      # [B,i,K,d]
        x = self.per_task(s_in, m_in)                                                                           # [B,l,K,.]
        att = torch.einsum('bikd,blkd->bikl', q, self.key(x)) / self.d ** 0.5
        att = att.masked_fill(direct.unsqueeze(2) <= 0, float('-inf'))
        none = (q * self.null).sum(-1, keepdim=True) / self.d ** 0.5
        w = torch.softmax(torch.cat([none, att], -1), -1)[..., 1:]
        got = torch.einsum('bikl,blkd->bikd', w, self.val(x))
        return self.score(torch.cat([q, got], -1)).squeeze(-1), torch.tanh(self.hidden(torch.cat([m, got.mean(2)], -1)))


class V46Agent(V45Agent):
    """See the module docstring. Config sections ``v45`` and ``v46``."""
    d_row = D_ROW + 1 + D_MSG

    def __init__(self, cfg, dims):
        super().__init__(cfg, dims)
        if self.hand:
            raise ValueError('DyCon v4.6 needs learned values: v45.values must be learned')
        self.lambda_neg, self.td_choice = float(cfg.v46.lambda_neg), bool(cfg.v46.td_choice)
        self.talk = Negotiator(self.hidden)

    def own_row(self, *args):
        row, gain, intent, valid, explored = super().own_row(*args)
        return F.pad(row, (0, 1 + D_MSG)), gain, intent, valid, explored

    @staticmethod
    def newest(T, known, age, inbox, direct, delay):
        """v4.5's rule; rows of the same step are ordered by their version (scores change between the rounds)."""
        part = lambda x: x[..., VER] / 8.0   # noqa: E731
        T, known, a = V45Agent.newest(T, known, age - part(T), dict(inbox, age=inbox['age'] - part(inbox['L'])), direct, delay)
        return T, known, torch.round(a + part(T))

    # -------------------------------------------------------------- negotiation
    def put(self, T, talk, ver):
        """The table with the own row's scores, version and hidden message replaced."""
        s = torch.where(talk['valid'] > 0, talk['s'].clamp(-G_MAX, G_MAX), torch.full_like(talk['s'], NO))
        s = torch.where(talk['explored'].unsqueeze(-1), talk['claim'], s)              # an explored task stays claimed
        N = T.shape[1]
        idx = torch.arange(N, device=T.device)
        own = T[:, idx, idx]
        row = torch.cat([own[..., :GAINS.start], s, torch.full_like(own[..., :1], float(ver)), talk['m']], -1)
        eye = torch.eye(N, dtype=torch.bool, device=T.device).view(1, N, N, 1)
        return torch.where(eye, (row * talk['alive']).unsqueeze(2), T)

    def start_rounds(self, T, h_prev, gain, valid, explored, alive):
        idx = torch.arange(T.shape[1], device=T.device)
        talk = dict(s=gain.detach(), start=gain.detach(), raw=torch.zeros_like(gain), m=torch.tanh(self.talk.first(h_prev)), h=h_prev, valid=valid, explored=explored,
                    claim=T[:, idx, idx][..., GAINS], alive=alive.unsqueeze(-1))
        return self.put(T, talk, 0), talk

    def after_round(self, k, talk, T, inbox, direct):
        if k == self.K - 1:                                                            # the last round carries the final scores
            return T
        idx = torch.arange(T.shape[1], device=T.device)
        heard = inbox['L'][:, idx, idx]                                                # the senders' own rows
        s = torch.where(talk['valid'] > 0, talk['s'], torch.full_like(talk['s'], NO))
        change, talk['m'] = self.talk(talk['h'], s, talk['m'], heard[..., GAINS], heard[..., VER + 1:],
                                 direct if self.exchange else torch.zeros_like(direct))
        talk['raw'] = talk['raw'] + change * talk['valid']
        talk['s'] = talk['start'] + MOVE * torch.tanh(talk['raw'] / MOVE)
        return self.put(T, talk, k + 1)

    def solve(self, gain, ok):
        return claim_check(gain, ok)

    # ----------------------------------------------------------------- training
    def soft_choice(self, talk):
        """Softmax over [private option; tasks] of the final scores ``[B, N, 1 + K]``; an explored choice has no gradient."""
        s = torch.where(talk['valid'] > 0, talk['s'].clamp(-G_MAX, G_MAX), torch.full_like(talk['s'], -1e9))
        talk['w'] = torch.softmax(torch.cat([torch.zeros_like(s[..., :1]), s], -1), -1)
        return torch.where(talk['explored'].unsqueeze(-1), talk['w'].detach(), talk['w']) if self.td_choice else None

    def stash_extra(self, talk):
        return dict(shown=talk['s'].clamp(-G_MAX, G_MAX), w=talk['w'])

    def step_loss(self, s, target, ok):
        """``L_neg`` of one step: minus the expected team pay-off per robot; a target claimed twice goes to the higher score."""
        w = s['w'][..., 1:] * s['alive'].unsqueeze(-1)                                 # [B, N, K]
        N = w.shape[1]
        sc, idx = s['shown'].detach(), torch.arange(N, device=w.device)
        mine, other = sc.unsqueeze(2), sc.unsqueeze(1)                                 # [B, i, 1, K], [B, 1, j, K]
        ahead = (other > mine) | ((other == mine) & (idx.view(1, 1, N, 1) < idx.view(1, N, 1, 1)))
        free = torch.where(ahead, 1 - w.unsqueeze(1), torch.ones_like(w).unsqueeze(1)).prod(2)      # nobody ahead takes it
        entropy = -(s['w'] * s['w'].clamp_min(1e-9).log()).sum(-1) * s['alive']
        return -((w * target * ok * free).sum() + entropy.sum()) / s['alive'].sum().clamp_min(1)
