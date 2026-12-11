"""DyCon v4 with an auxiliary plan-aware critic: ``tr_A_v4_auxQ`` (user, 2026-12-11, problem 1).

Question (open after ``tr_A_v4_noplanQ``): v4 without a working plan falls from 134 to 115 on S5, yet a trained v4
loses only ~5 % when the plan is knocked out at test time. Does the plan help training because the agents SEE the
targets while they learn (input to the acting Q-head), or because of the training signal (``L_job`` and a critic that
reads the plan)? noplanQ cannot tell: without ``L_job`` its plan collapsed to "scout".

This arm acts exactly like noplanQ (:class:`dycon4.agent_noplan.V4NoPlanQAgent`: ``Q = MLP(h)``, GRU input
``[e; a_prev]``, own map as encoder tokens, ``c`` in the encoder) and adds:

* ``q_aux = MLP([h; z; tau])``: v4's Q-head, trained by TD through its own COPA A-QMIX mixer (``aux_mixer``, part of
  this module, so the learner's target copy, optimiser and checkpoints include it), **never used for acting**;
* v4's value-guided job loss ``L_job`` computed on ``q_aux`` (``lambda_job`` as v4, 0.1), so the plan keeps a value
  signal and the shared encoder / GRU are shaped by a critic that reads the plan.

The aux TD gradient reaches the shared core (a standard auxiliary task). Reading: auxQ ~ v4 -> the training signal is
enough; auxQ ~ noplanQ (114.7) -> the agents must see the targets as input while they learn.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon4 import tasks
from dycon4.agent_noplan import V4NoPlanQAgent


class V4AuxQAgent(V4NoPlanQAgent):
    """noplanQ acting path + auxiliary plan-aware critic ``q_aux([h; z; tau])`` with its own mixer and ``L_job``."""
    aux_q = True

    def __init__(self, cfg, dims):
        super().__init__(cfg, dims)
        h = self.hidden
        self.q_aux = nn.Sequential(nn.Linear(h + self.m + tasks.TAU_DIM, h), nn.ReLU(), nn.Linear(h, self.na))
        from dycon.learner import Mixer, copa_namespace
        self.aux_mixer = Mixer(copa_namespace(cfg, dims, 'aqmix'))
        self.lambda_aux = float(cfg.v4.get('lambda_aux_td', 1.0))
        self.collect_aux = False      # set by the learner patch around its online / target unrolls
        self._aux_q = []              # q_aux [B, N, na] of every unrolled step (online: with gradients)

    def forward_step(self, obs, state, hist, T_r):
        """noplanQ's step (the action never reads the plan) + q_aux / L_job for the learner."""
        q, new_state, msgs, aux = super().forward_step(obs, state, hist, T_r)
        if not self.collect_aux:
            return q, new_state, msgs, aux
        h, z, tau = aux['h'], aux['z'], aux['tau']
        self._aux_q.append(self.q_aux(torch.cat([h, z, tau], -1)))
        if self.lambda_job > 0 and torch.is_grad_enabled():
            alive = obs['alive']
            B, N = alive.shape
            idx = torch.arange(N, device=h.device)
            M, cpsi = new_state['map'], new_state['cpsi']
            inp = tasks.local_inputs(obs, self.mode, alive)
            avail = tasks.availability(M, cpsi)
            cand = tasks.candidate_taus(aux['P'], aux['known'], new_state['hc'], cpsi, M, inp, self.prm)
            self._job_losses.append(self.job_loss(aux['own_logits'] / T_r, avail[:, idx, idx], h, z, alive, cand))
        return q, new_state, msgs, aux

    def job_loss(self, logits_own, avail_own, h, z, alive, cand):
        """v4's ``L_job`` with the auxiliary critic ``q_aux`` as the critic (the acting head cannot read targets)."""
        acting = self.q_head
        self.q_head = self.q_aux
        try:
            return super().job_loss(logits_own, avail_own, h, z, alive, cand)
        finally:
            self.q_head = acting


def aux_td_loss(learner, b):
    """TD loss of the auxiliary critic from the stashed online / target ``q_aux`` (call after the unrolls).

    ``Q_aux_tot(t) = aux_mixer(q_aux_t[a_t])``, target ``r_t + gamma * target_aux_mixer(max_a q_aux'_{t+1})``.
    """
    agent, target = learner.agent, learner.target_agent
    on, tg = agent._aux_q, target._aux_q
    T = b['a'].shape[1] - 1
    if len(on) != T or len(tg) != T + 1:
        raise RuntimeError('auxQ: expected %d online / %d target steps, got %d / %d' % (T, T + 1, len(on), len(tg)))
    Q = torch.stack([learner._mix(agent.aux_mixer, b, t, on[t].gather(-1, b['a'][:, t].unsqueeze(-1)).squeeze(-1))
                     for t in range(T)], -1)
    with torch.no_grad():
        NQ = torch.stack([learner._mix(target.aux_mixer, b, t, tg[t].max(-1)[0]) for t in range(T + 1)], -1)
        r = b['r'][:, :-1]
        cfg = learner.cfg
        if cfg.reconnect.mode == 'shaping':
            from dycon.reconnect import shaped_rewards
            r = shaped_rewards(r, b['pos'], b['alive'], cfg.training.gamma, cfg.assumptions.reconnect_shaping_weight)
        y = r + cfg.training.gamma * NQ[:, 1:]
    return F.mse_loss(Q, y)
