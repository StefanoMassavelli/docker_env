"""Unit tests of the decentralised consensus module and its use inside the Agent (needs PyTorch)."""
import unittest
from types import SimpleNamespace

try:
    import torch
    from copa.modules.consensus import LocalStrategyProposal, WirelessGraphAttentionConsensus
    from copa.modules.agent import Agent
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestConsensusModule(unittest.TestCase):
    """Shape, masking, gradient and integration checks for consensus.py."""
    def setUp(self):
        """Common small sizes; the tests are skipped when PyTorch is unavailable."""
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed in current environment; run inside container")
        self.bs = 4
        self.n_agents = 4
        self.obs_dim = 14
        self.attr_dim = 5
        self.entity_dim = 8
        self.hidden_dim = 64
        self.strategy_dim = 32
        self.n_heads = 4
        self.comm_range = 0.5
        self.device = torch.device('cpu')

    def test_local_strategy_proposal_shape(self):
        """The local proposal maps [batch, agents, obs + attr] to [batch, agents, strategy_dim]."""
        net = LocalStrategyProposal(
            observation_dim=self.obs_dim,
            attribute_dim=self.attr_dim,
            hidden_dim=self.hidden_dim,
            strategy_dim=self.strategy_dim
        )
        o = torch.randn(self.bs, self.n_agents, self.obs_dim)
        c = torch.randn(self.bs, self.n_agents, self.attr_dim)
        z = net(o, c)
        self.assertEqual(z.shape, (self.bs, self.n_agents, self.strategy_dim))

    def test_wireless_mask_distance(self):
        """Agents are connected only within comm_range, and always to themselves."""
        consensus = WirelessGraphAttentionConsensus(
            observation_dim=self.obs_dim,
            attribute_dim=self.attr_dim,
            hidden_dim=self.hidden_dim,
            strategy_dim=self.strategy_dim,
            comm_range=0.5,
            consensus_rounds=2,
            n_heads=self.n_heads
        )
        # 3 agents in 1 batch:
        # Agent 0 at (0, 0)
        # Agent 1 at (0.3, 0) -> distance 0.3 <= 0.5 (in range with 0)
        # Agent 2 at (1.0, 1.0) -> distance ~1.41 > 0.5 (out of range from 0 and 1)
        pos = torch.tensor([[[0.0, 0.0], [0.3, 0.0], [1.0, 1.0]]])
        mask = consensus.compute_wireless_mask(pos)
        self.assertEqual(mask.shape, (1, 3, 3))
        # Self-connectivity
        self.assertEqual(mask[0, 0, 0].item(), 1.0)
        self.assertEqual(mask[0, 1, 1].item(), 1.0)
        self.assertEqual(mask[0, 2, 2].item(), 1.0)
        # 0 and 1 in range
        self.assertEqual(mask[0, 0, 1].item(), 1.0)
        self.assertEqual(mask[0, 1, 0].item(), 1.0)
        # 0 and 2 out of range
        self.assertEqual(mask[0, 0, 2].item(), 0.0)
        self.assertEqual(mask[0, 2, 0].item(), 0.0)
        # 1 and 2 out of range
        self.assertEqual(mask[0, 1, 2].item(), 0.0)

    def test_consensus_forward_and_backward(self):
        """Consensus output has the right shape, no NaN, zeros for inactive agents, and gradients reach the inputs."""
        consensus = WirelessGraphAttentionConsensus(
            observation_dim=self.obs_dim,
            attribute_dim=self.attr_dim,
            hidden_dim=self.hidden_dim,
            strategy_dim=self.strategy_dim,
            comm_range=self.comm_range,
            consensus_rounds=2,
            n_heads=self.n_heads
        )
        o = torch.randn(self.bs, self.n_agents, self.obs_dim, requires_grad=True)
        c = torch.randn(self.bs, self.n_agents, self.attr_dim, requires_grad=True)
        alive = torch.tensor([[1.0, 1.0, 1.0, 0.0]] * self.bs)

        z = consensus(o, c, alive_mask=alive)
        self.assertEqual(z.shape, (self.bs, self.n_agents, self.strategy_dim))
        self.assertFalse(torch.isnan(z).any())

        # Inactive agent 3 must have zero output
        self.assertTrue(torch.allclose(z[:, 3], torch.zeros_like(z[:, 3])))

        # Backpropagation check
        loss = z.sum()
        loss.backward()
        self.assertIsNotNone(o.grad)
        self.assertIsNotNone(c.grad)

    def test_agent_with_consensus_integration(self):
        """An Agent built with the consensus method returns valid actions and finite Q-values."""
        args = SimpleNamespace(
            attribute_dim=self.attr_dim,
            observation_dim=self.obs_dim,
            entity_dim=self.entity_dim,
            agent_hidden_dim=self.hidden_dim,
            coach_hidden_dim=self.strategy_dim,
            consensus_hidden_dim=self.strategy_dim,
            comm_range=self.comm_range,
            consensus_rounds=2,
            n_heads=self.n_heads,
            n_actions=5,
            has_coach=False,
            has_consensus=True,
            method='consensus',
            device='cpu'
        )

        agent = Agent(args)
        rnn_hidden = agent.init_hidden(self.bs, self.n_agents)
        prev_a = torch.zeros(self.bs, self.n_agents).long()

        o = torch.randn(self.bs, self.n_agents, self.obs_dim)
        e = torch.randn(self.bs, 5, self.entity_dim)
        c = torch.randn(self.bs, self.n_agents, self.attr_dim)
        m = torch.ones(self.bs, self.n_agents, self.n_agents + 5)
        ms = torch.ones(self.bs, self.n_agents, self.n_agents + 5)

        # Step check
        actions, next_rnn = agent.step(o, e, c, m, ms, rnn_hidden, prev_a, epsilon=0.0)
        self.assertEqual(actions.shape, (self.bs, self.n_agents))
        self.assertTrue((actions >= 0).all() and (actions < 5).all())

        # Forward pass for training
        target_a = torch.randint(0, 5, (self.bs, self.n_agents))
        qa, h, h_full, next_rnn = agent(o, e, c, m, ms, rnn_hidden, prev_a, a=target_a)
        self.assertEqual(qa.shape, (self.bs, self.n_agents))
        self.assertFalse(torch.isnan(qa).any())


if __name__ == '__main__':
    unittest.main()
