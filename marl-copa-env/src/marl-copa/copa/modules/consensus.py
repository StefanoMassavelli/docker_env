"""Decentralised strategy consensus over a wireless communication graph.

A project extension (not part of the original COPA): instead of a central coach,
every agent proposes a strategy from its own observation, then agents within
``comm_range`` of each other refine their strategies with a few rounds of
graph-attention message passing. The result replaces the coach strategy as the
agents' strategy input.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalStrategyProposal(nn.Module):
    """Encodes local observations and attributes into an initial strategy proposal.
    Completely decentralized: depends only on the agent's own local features.
    """
    def __init__(self, observation_dim, attribute_dim, hidden_dim, strategy_dim):
        """Build the proposal MLP.

        Args:
            observation_dim: Size of an agent observation.
            attribute_dim: Size of an agent's attribute vector.
            hidden_dim: Hidden layer size.
            strategy_dim: Size of the strategy vector.
        """
        super(LocalStrategyProposal, self).__init__()
        in_dim = observation_dim + attribute_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, strategy_dim),
        )

    def forward(self, o, c):
        """
        o: [batch, n_agents, observation_dim]
        c: [batch, n_agents, attribute_dim]
        returns: [batch, n_agents, strategy_dim]
        """
        x = torch.cat([o, c], dim=-1)
        return self.net(x)


class WirelessGraphAttentionConsensus(nn.Module):
    """Multi-round peer-to-peer Graph Attention Consensus over wireless range.
    Agents exchange continuous strategy messages with neighbors within wireless
    distance limit (comm_range) to iteratively reach a shared consensus strategy.
    """
    def __init__(self, observation_dim, attribute_dim, hidden_dim=128, strategy_dim=32,
                 comm_range=0.5, consensus_rounds=2, n_heads=4):
        """Build the proposal network and the shared message-passing layers.

        Args:
            observation_dim: Size of an agent observation.
            attribute_dim: Size of an agent's attribute vector.
            hidden_dim: Hidden size of the proposal network.
            strategy_dim: Size of the strategy vector (must divide by n_heads).
            comm_range: Maximum distance (world units) for two agents to talk.
            consensus_rounds: Number of message-passing rounds.
            n_heads: Attention heads per round.
        """
        super(WirelessGraphAttentionConsensus, self).__init__()
        self.strategy_dim = strategy_dim
        self.comm_range = float(comm_range)
        self.consensus_rounds = int(consensus_rounds)
        self.n_heads = int(n_heads)
        self.head_dim = strategy_dim // n_heads

        self.proposal_net = LocalStrategyProposal(
            observation_dim=observation_dim,
            attribute_dim=attribute_dim,
            hidden_dim=hidden_dim,
            strategy_dim=strategy_dim
        )

        # Multi-head attention projections for consensus message exchange
        self.q_proj = nn.Linear(strategy_dim, strategy_dim, bias=False)
        self.k_proj = nn.Linear(strategy_dim, strategy_dim, bias=False)
        self.v_proj = nn.Linear(strategy_dim, strategy_dim, bias=False)
        self.out_proj = nn.Linear(strategy_dim, strategy_dim)

        # Update layer for consensus rounds
        self.update_mlp = nn.Sequential(
            nn.Linear(strategy_dim, strategy_dim * 2),
            nn.GELU(),
            nn.Linear(strategy_dim * 2, strategy_dim)
        )
        self.norm = nn.LayerNorm(strategy_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def compute_wireless_mask(self, pos, alive_mask=None):
        """
        pos: [batch, n_agents, 2]
        alive_mask: [batch, n_agents] (1 if agent is active, 0 otherwise)
        returns: adj_mask [batch, n_agents, n_agents] (1 if in range, 0 otherwise)
        """
        # Pairwise Euclidean distance
        diff = pos.unsqueeze(2) - pos.unsqueeze(1) # [batch, n_agents, n_agents, 2]
        dist = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-8) # [batch, n_agents, n_agents]

        in_range = (dist <= self.comm_range).float()

        if alive_mask is not None:
            # Alive mask: [batch, n_agents]
            if alive_mask.dim() == 3:
                alive_mask = alive_mask.squeeze(-1)
            pair_alive = alive_mask.unsqueeze(2) * alive_mask.unsqueeze(1)
            adj_mask = in_range * pair_alive
        else:
            adj_mask = in_range

        # Ensure active agent always connects to itself
        eye = torch.eye(pos.shape[1], device=pos.device).unsqueeze(0)
        if alive_mask is not None:
            eye = eye * alive_mask.unsqueeze(2)
        adj_mask = torch.clamp(adj_mask + eye, 0.0, 1.0)
        return adj_mask

    def message_passing_round(self, z, adj_mask):
        """
        z: [batch, n_agents, strategy_dim]
        adj_mask: [batch, n_agents, n_agents]
        """
        # One round: every agent attends over the strategies of its neighbours
        # (multi-head), and adds the aggregated message to its own strategy
        # through an MLP with a residual connection and LayerNorm.
        # Returns the updated strategies [batch, n_agents, strategy_dim].
        bs, n_agents, d = z.shape
        # Projections
        q = self.q_proj(z).view(bs, n_agents, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(z).view(bs, n_agents, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(z).view(bs, n_agents, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale # [bs, n_heads, n_agents, n_agents]

        # Expand mask for multi-head: [bs, 1, n_agents, n_agents]
        mask = adj_mask.unsqueeze(1)
        scores = scores.masked_fill(mask == 0, -1e9)

        # Attention weights
        attn = F.softmax(scores, dim=-1)
        # Avoid NaN for agents with zero neighbors (e.g. inactive agents)
        attn = torch.nan_to_num(attn, nan=0.0)

        # Aggregate neighbor messages
        agg = torch.matmul(attn, v) # [bs, n_heads, n_agents, head_dim]
        agg = agg.transpose(1, 2).contiguous().view(bs, n_agents, d)
        agg = self.out_proj(agg)

        # Residual update and normalization
        z_next = self.norm(z + self.update_mlp(agg))
        return z_next

    def forward(self, o, c, pos=None, alive_mask=None):
        """
        o: [batch, n_agents, observation_dim]
        c: [batch, n_agents, attribute_dim]
        pos: [batch, n_agents, 2] (optional, extracted from o[:, :, 2:4] if None)
        alive_mask: [batch, n_agents] (optional)
        returns: z_consensus [batch, n_agents, strategy_dim]
        """
        if pos is None:
            pos = o[..., 2:4]
            # In MPE84 observations, features 2:4 are the agent's (x, y) position.

        # 1. Compute initial local strategy proposal independently for each agent
        z = self.proposal_net(o, c)

        # 2. Compute wireless communication adjacency mask
        adj_mask = self.compute_wireless_mask(pos, alive_mask)

        # 3. Multi-round consensus message passing
        for _ in range(self.consensus_rounds):
            # The same layers are reused in every round (weight sharing).
            z = self.message_passing_round(z, adj_mask)

        # Zero out inactive agents if mask provided
        if alive_mask is not None:
            if alive_mask.dim() == 2:
                alive_mask = alive_mask.unsqueeze(-1)
            z = z * alive_mask

        return z

