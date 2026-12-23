"""The build of DyCon v5's agent that DyCon v4.2 starts from (``archive/v5/dycon5/agent.py``, user 2026-12-17).

v4.2 subclasses this and replaces the forward step, so only the constructor is kept: v4's modules with the v5 latent
job layer (consensus scorer on the v5 latent features, the latent pointer decoder that v4.2 then deletes). The module
order is the archived one, so a seeded v4.2 agent gets the same initial weights and checkpoint keys as before.
"""
import torch
import torch.nn as nn

from dycon.modules.encoder import LocalEncoder
from dycon.modules.losses import TargetHead
from dycon4 import tasks
from dycon4.agent import V4Agent
from dycon4.consensus import V4Consensus
from dycon42 import jobs


class V5Consensus(V4Consensus):
    """v4 consensus whose per-job scorer reads the generic v5 features (``n_feat`` instead of v4's 12)."""
    def __init__(self, *args, n_feat, **kwargs):
        super().__init__(*args, **kwargs)
        self.prop_f = nn.Linear(n_feat, self.prop_e.out_features, bias=False)


class V5Agent(V4Agent):
    """v4's modules with the v5 latent job layer (constructor only; v4.2 provides the forward step)."""
    def __init__(self, cfg, dims):
        nn.Module.__init__(self)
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
                                     n_feat=jobs.n_feat(self.m))
        self.decoder = jobs.LatentDecoder(h, self.m)
        self.rnn = nn.GRUCell(h + self.na + self.m, h)
        self.q_head = nn.Sequential(nn.Linear(h + self.m + tasks.TAU_DIM, h), nn.ReLU(), nn.Linear(h, self.na))
        with torch.random.fork_rng(devices=[]):
            self.target_head = TargetHead(h, self.m, self.d_c)

    # ------------------------------------------------- map / message hooks (overridden by dycon44, user 2026-12-23)
    def encode(self, enc_in, c, a_oh):
        """``e_i`` from the local observation."""
        return self.encoder(enc_in, c, a_oh)

    def own_map(self, state, inp, alive):
        """The agent's map at the start of the step: memory + own sightings."""
        return tasks.observe(state['map'], inp, self.prm, alive)

    def own_psi(self, own, hold, M, prio):
        """The psi sent with the claims: own position, held colour, map, per-step priority."""
        return torch.cat([tasks.psi_from_map(own, hold, M, self.prm), prio.unsqueeze(-1)], -1)
