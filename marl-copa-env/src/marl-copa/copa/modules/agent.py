"""Agent (player) network shared by all agents: attention encoder + GRU + Q-head.

Each agent embeds its own observation, attributes and previous action, attends
over all entities it can observe (multi-head attention with a visibility
mask), updates a GRU memory and outputs one Q-value per action. With a coach
(COPA) or with decentralised consensus, a team strategy vector ``z`` is
concatenated to the GRU state before the Q-head.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.attention import MHA
from modules.consensus import WirelessGraphAttentionConsensus

class Agent(nn.Module):
    """Parameter-shared Q-network for all agents.

    Args (fields of the config object):
        attribute_dim, observation_dim, entity_dim: Input sizes (set by update_config).
        agent_hidden_dim: Hidden size ``dh``.
        n_heads: Attention heads.
        n_actions: Number of discrete actions.
        has_coach / method: Select the strategy input (coach, consensus or none).
        coach_hidden_dim / consensus_hidden_dim: Strategy size.
        comm_range, consensus_rounds: Consensus communication settings.
    """
    def __init__(self, args):
        """Build all layers from the config ``args`` (see class docstring)."""
        super(Agent, self).__init__()
        self.args = args
        dc = args.attribute_dim
        do = args.observation_dim
        de = args.entity_dim

        dh = args.agent_hidden_dim
        self.has_consensus = getattr(args, 'has_consensus', False) or ("consensus" in getattr(args, 'method', ''))
        # Decentralised consensus: agents negotiate a strategy among themselves.
        if self.has_consensus:
            self.consensus_dim = getattr(args, 'consensus_hidden_dim', getattr(args, 'coach_hidden_dim', 32))
            comm_range = getattr(args, 'comm_range', 0.5)
            consensus_rounds = getattr(args, 'consensus_rounds', 2)
            # Use the largest head count (<= n_heads) that divides the strategy size.
            n_heads = min(args.n_heads, self.consensus_dim)
            while self.consensus_dim % n_heads != 0 and n_heads > 1:
                n_heads -= 1
            self.consensus_net = WirelessGraphAttentionConsensus(
                observation_dim=do,
                attribute_dim=dc,
                hidden_dim=dh,
                strategy_dim=self.consensus_dim,
                comm_range=comm_range,
                consensus_rounds=consensus_rounds,
                n_heads=n_heads
            )
            dh_strategy = self.consensus_dim
        elif self.args.has_coach:
            dh_strategy = args.coach_hidden_dim
        else:
            dh_strategy = 0

        n_heads = args.n_heads

        self.na = args.n_actions

        self.mha = MHA(input_dim=dh, hidden_dim=dh, n_heads=args.n_heads)

        self.personal = nn.Sequential(
            nn.Linear(dh, dh),
            nn.ReLU(),
            nn.Linear(dh, dh)
        )

        # Fixed one-hot embedding of the previous action (identity matrix, not trained).
        self.action_embedding = nn.Embedding(self.na, self.na)
        self.action_embedding.weight.data = torch.eye(self.na).to(args.device)
        for p in self.action_embedding.parameters():
            p.requires_grad = False

        # Agent tokens see [observation, attributes, previous action]; other entities their features.
        self.agent_encode = nn.Linear(do+dc+self.na, dh)
        self.other_encode = nn.Linear(de, dh)

        self.fc1 = nn.Linear(dh, dh)
        self.rnn = nn.GRUCell(dh, dh)
        self.rnn_dh = dh

        self.q_head = nn.Sequential(
            nn.Linear(dh+dh_strategy, dh),
            nn.ReLU(),
            nn.Linear(dh, self.na)
        )
        if self.args.has_coach or self.has_consensus:
            self.z_team = None

    def init_hidden(self, n, n_agents):
        """Return a zero GRU state of shape [n, n_agents, agent_hidden_dim]."""
        return self.fc1.weight.new(n, n_agents, self.rnn_dh).zero_()

    def personal_hidden(self, x, m):
        """Attend over all tokens ``x`` with visibility mask ``m``, then apply an MLP.

        Returns:
            Per-agent features of shape [batch, n_agents, dh].
        """
        h = self.mha(x, m)
        return self.personal(h)

    def tensorize(self, o, e, c, m, ms):
        """Convert numpy inputs to float tensors on the configured device.

        Attributes are shifted by -0.5 so that they are centred around zero.

        Returns:
            ``(o, e, c, m, ms)`` as tensors.
        """
        bs, n_agents = c.shape[:2]
        device = self.args.device
        o  = torch.Tensor(o).to(device)
        e  = torch.Tensor(e).to(device)
        c  = torch.Tensor(c).to(device) - 0.5
        m  = torch.Tensor(m).to(device)
        ms = torch.Tensor(ms).to(device)
        return o, e, c, m, ms

    def set_team_strategy(self, z_team):
        """Set the team strategy used by the Q-head, shape [batch, n_agents, dz]."""
        self.z_team = z_team

    def set_part_team_strategy(self, z_team, indices):
        """Update the strategy only for agents where ``indices`` is 1 (partial broadcast)."""
        prev = self.z_team
        self.z_team = z_team * indices.unsqueeze(-1) + \
                prev * (1-indices.unsqueeze(-1))

    def q(self, h, rnn_hidden, z_consensus=None):
        """
        h: [batch, n_agents, dz]
        """
        # Returns (q [batch, n_agents, n_actions], h [batch * n_agents, dh]). Note: the
        # second value is the attention feature ``h``, not the GRU output; callers pass
        # it back as the next "hidden state", so the GRU output only feeds this step's
        # Q-head. The fc1 output ``x`` is computed but unused.
        bs, n_agents = h.shape[:2]

        h = h.view(bs*n_agents, -1)
        x = F.relu(self.fc1(h))

        rnn_hidden = rnn_hidden.view(-1, self.rnn_dh)
        rnn_hidden = self.rnn(h, rnn_hidden).view(bs, n_agents, -1)

        if self.has_consensus:
            z_ = z_consensus if z_consensus is not None else self.z_team
            assert z_ is not None, "have to compute consensus strategy first"
            # Imaginary (doubled) batches reuse the same strategy for both halves.
            if bs == z_.shape[0] * 2:
                z_ = z_.repeat(2, 1, 1)
            h_ = torch.cat([rnn_hidden, z_], -1)
        elif self.args.has_coach:
            assert self.z_team is not None, "have to form team strategy first"
            if bs == self.z_team.shape[0] * 2: # imaginary
                z_ = self.z_team.repeat(2,1,1)
            else:
                z_ = self.z_team
            h_ = torch.cat([rnn_hidden, z_], -1)
        else:
            h_ = rnn_hidden

        q = self.q_head(h_)
        return q, h

    def forward(self, o, e, c, m, ms, rnn_hidden, prev_a, a=None):
        """
        o: [batch, n_agents, observation_dim]
        e: [batch, n_others, other_dim]
        c: [batch, n_agents, attribute_dim]
        m: [batch, n_agents, n_all]
        a: [batch, n_agents]
        """
        # Returns (q, h, h_full, rnn_hidden): Q-values (or the Q of action ``a``),
        # partially observed features, fully observed features (non-coach methods
        # only, for the imaginary loss) and the value used as the next hidden state
        # (attention features [batch * n_agents, dh], see q()).
        bs, n_agents = o.shape[:2]

        prev_a = self.action_embedding(prev_a) # [batch, n_agents, na]
        o_aug = torch.cat([o, c, prev_a], -1)

        ha = self.agent_encode(o_aug) # [batch, n_agents, dh]
        he = self.other_encode(e) # [batch, n_others, dh]

        n_others = he.shape[1]

        # Token sequence: N agent tokens followed by the entity tokens.
        x = torch.cat([ha, he], 1) # [batch, n_all, dh]

        h_full = None
        if not self.args.has_coach:
            h_full = self.personal_hidden(x, ms)

        h = self.personal_hidden(x, m)

        # Consensus is recomputed from local observations at every forward pass.
        z_consensus = None
        if self.has_consensus:
            alive_mask = ms.sum(-1).gt(0).float()
            z_consensus = self.consensus_net(o, c, alive_mask=alive_mask)
            self.z_team = z_consensus

        qa, rnn_hidden = self.q(h, rnn_hidden, z_consensus=z_consensus)

        if a is not None:
            qa = qa.gather(dim=-1, index=a.unsqueeze(-1)).squeeze(-1)

        return qa, h, h_full, rnn_hidden

    def im_forward(self, o, e, c, m, ms, rnn_hidden, prev_a, mi, mo, a=None):
        """
        rnn_hidden: [2*batch, n_agents] because we have within-group/betw-group
        """
        # Imaginary forward of AQMIX/COPA: every token is computed twice, once
        # attending only within its imagined group (mask mi) and once only to the
        # other group (mask mo); both halves are stacked along the batch axis.
        bs, n_agents = o.shape[:2]

        prev_a = self.action_embedding(prev_a) # [batch, n_agents, na]
        o = torch.cat([o, c, prev_a], -1)

        ha = self.agent_encode(o) # [batch, n_agents, dh]
        he = self.other_encode(e) # [batch, n_others, dh]
        n_others = he.shape[1]

        x = torch.cat([ha, he], 1) # [batch, n_all, dh]
        x = torch.cat([x, x], 0) # [batch*2, n_all, dh]

        #ma = m.sum(-1).gt(0).float() # [batch, n_agent, 1]
        #me = F.pad(ma, (0, n_others), "constant", 1)
        #mm = torch.rand_like(me).le(np.random.rand()).float()
        #mi = ma.unsqueeze(-1).bmm(mm.unsqueeze(1)) + (1-ma).unsqueeze(-1).bmm(1-mm.unsqueeze(1))
        #mo = 1 - mi
        h = self.personal_hidden(x, torch.cat([mi*m, mo*m], 0))
        fmi, fmo = mi*ms, mo*ms

        qa, rnn_hidden = self.q(h, rnn_hidden)

        if a is not None:
            a = torch.cat([a, a], 0)
            qa = qa.gather(dim=-1, index=a.unsqueeze(-1)).squeeze(-1) # [2*batch, n_agents]

        return qa, h, fmi, fmo, rnn_hidden

    def step(self, o, e, c, m, ms, rnn_hidden, prev_a, epsilon=0.1):
        """Choose epsilon-greedy actions for all agents (no gradients).

        Args:
            o, e, c, m, ms: Tensorised inputs (see :meth:`tensorize`).
            rnn_hidden: GRU state [batch, n_agents, dh].
            prev_a: Previous actions [batch, n_agents].
            epsilon: Probability of a uniformly random action per agent.

        Returns:
            ``(actions, rnn_hidden)``: numpy int array [batch, n_agents] and the new state.
        """
        bs, n_agents = o.shape[:2]
        with torch.no_grad():
            q, _, _, rnn_hidden = self.forward(o, e, c, m, ms, rnn_hidden, prev_a)
            a = torch.argmax(q, -1).cpu().numpy()
            prob = np.random.rand(*a.shape)
            rand_a = np.random.randint(low=0, high=self.na, size=(bs, n_agents))
            a = a * (prob > epsilon) + rand_a * (prob <= epsilon)
            return a, rnn_hidden
