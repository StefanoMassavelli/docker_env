"""Unit tests of the DyCon plan consensus (brief, deliverable 2).

* consensus on a toy graph converges; rows of different agents stay different;
* disconnected components do not mix;
* permuting agents permutes rows (and copies);
* join: a newcomer's row appears with null logits, spreads through relays;
* leave: the row expires from every copy after tau_exp = 3 steps;
* a lost message removes that neighbour from the round's average;
* gradients flow through all K rounds and reach every consensus module.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/ (helpers)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root (dycon)
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import torch
    from dycon_test_utils import blank_state, consensus_step, cpu_config, line_graph, make_consensus


def full_state(B, N, L, m=3):
    """State in which every copy holds every row with logits ``L`` and age 0."""
    st = blank_state(B, N, m)
    st['L'] = L.clone()
    st['known'] = torch.ones(B, N, N)
    return st


def run_rounds(cons, st, links, e, rounds):
    """Apply ``rounds`` consensus rounds with the given [B, N, N] links (no delay, no local term)."""
    B, N = links.shape[:2]
    c = torch.zeros(B, N, 4)
    psi = cons.W_psi(e)
    alive = torch.ones(B, N)
    loc = torch.zeros(B, N, cons.m)
    delay = torch.zeros(B, dtype=torch.long)
    for _ in range(rounds):
        msg = cons.message(st, c, psi, alive)
        st = cons.round(st, e, alive, cons.select_inbox(msg, [None, None], delay), links, loc)
    return st


def spread(L):
    """Largest difference between copies of the same row: max_j max_{i,l} |L_i[j] - L_l[j]|."""
    return (L.max(1)[0] - L.min(1)[0]).abs().max().item()


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestConvergence(unittest.TestCase):
    """Consensus on a toy graph."""

    def test_line_graph_converges_and_rows_stay_distinct(self):
        """Copies of each row converge on a connected graph; different rows keep different values."""
        torch.manual_seed(1)
        cons = make_consensus(eps_loc=0.0)
        B, N, m = 1, 4, 3
        # Row j of every copy starts around 3*j: rows are clearly different from each other.
        L = torch.randn(B, N, N, m) + 3.0 * torch.arange(N).view(1, 1, N, 1)
        links = line_graph(N).unsqueeze(0)
        e = torch.randn(B, N, 16)
        spreads = [spread(run_rounds(cons, full_state(B, N, L), links, e, K)['L']) for K in (0, 1, 3, 10, 80)]
        for a, b in zip(spreads, spreads[1:]):
            self.assertLessEqual(b, a + 1e-6)
        self.assertLess(spreads[-1], 1e-4)
        final = run_rounds(cons, full_state(B, N, L), links, e, 80)['L'][0, 0]      # consensus rows
        for j in range(N - 1):
            self.assertGreater((final[j + 1] - final[j]).abs().mean().item(), 1.0)

    def test_disconnected_components_do_not_mix(self):
        """Agents in different components never learn each other's rows."""
        cons = make_consensus(K=3)
        B, N = 1, 4
        g = torch.zeros(N, N)
        g[0, 1] = g[1, 0] = g[2, 3] = g[3, 2] = 1
        links = g.view(1, 1, N, N).repeat(1, 3, 1, 1)
        st = blank_state(B, N)
        e, c, alive = torch.randn(B, N, 16), torch.rand(B, N, 4), torch.ones(B, N)
        for _ in range(5):
            st, _ = consensus_step(cons, st, e, c, alive, links)
        known = st['known'][0]
        self.assertTrue(bool(known[0, 1]) and bool(known[2, 3]))
        self.assertEqual(known[0, 2].item() + known[0, 3].item() + known[2, 0].item() + known[3, 1].item(), 0)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestJoinLeaveDrop(unittest.TestCase):
    """Join, relay, expiry and message loss."""

    def test_join_null_row_then_relay_average(self):
        """A newcomer's row starts null at its neighbour and is adopted by a 2-hop agent through a relay."""
        cons = make_consensus(eps_loc=0.0)
        B, N, m = 1, 3, 3
        st = blank_state(B, N)
        # Agents 0 and 1 know rows {0, 1}; agent 2 (newcomer) knows only its own row.
        st['known'][0, :2, :2] = 1
        st['known'][0, 2, 2] = 1
        v = torch.tensor([2.0, -1.0, 0.5])
        st['L'][0, 2, 2] = v
        links = torch.zeros(B, N, N)
        links[0, 1, 2] = links[0, 2, 1] = links[0, 0, 1] = links[0, 1, 0] = 1   # path 0 - 1 - 2
        e = torch.randn(B, N, 16)
        st1 = run_rounds(cons, st, links, e, 1)
        # Agent 1: null logits for the new row, then eps * (average of senders knowing it = v).
        self.assertTrue(torch.allclose(st1['L'][0, 1, 2], cons.eps * v, atol=1e-6))
        self.assertEqual(st1['known'][0, 0, 2].item(), 0)        # agent 0 has not heard yet
        self.assertEqual(st1['age'][0, 1, 2].item(), 0)          # direct contact
        st2 = run_rounds(cons, st1, links, e, 1)
        # Agent 0 adopts row 2 from its only sender (agent 1): the weighted average = L_1[2].
        self.assertEqual(st2['known'][0, 0, 2].item(), 1)
        self.assertTrue(torch.allclose(st2['L'][0, 0, 2], st1['L'][0, 1, 2], atol=1e-6))
        self.assertEqual(st2['age'][0, 0, 2].item(), 1)          # one relay hop

    def test_leaver_row_expires_after_tau_exp_steps(self):
        """After a leave, the row stays at most tau_exp steps in every copy, then disappears."""
        cons = make_consensus(K=3, tau_exp=3)
        B, N = 1, 3
        links = (torch.ones(N, N) - torch.eye(N)).view(1, 1, N, N).repeat(1, 3, 1, 1)
        st = blank_state(B, N)
        e, c = torch.randn(B, N, 16), torch.rand(B, N, 4)
        alive = torch.ones(B, N)
        for _ in range(2):
            st, _ = consensus_step(cons, st, e, c, alive, links)
        self.assertTrue(bool(st['known'][0, :2, 2].all()))
        alive = torch.tensor([[1.0, 1.0, 0.0]])
        for step in range(1, 6):
            st, _ = consensus_step(cons, st, e, c, alive, links)
            expected = 1.0 if step <= cons.tau_exp else 0.0
            self.assertEqual(st['known'][0, 0, 2].item(), expected, 'step %d' % step)
            self.assertEqual(st['known'][0, 1, 2].item(), expected, 'step %d' % step)

    def test_lost_message_excluded_from_average(self):
        """With the message from agent 2 lost, agent 0 averages over agent 1 only."""
        cons = make_consensus(eps_loc=0.0)
        torch.manual_seed(3)
        B, N, m = 1, 3, 3
        L = torch.randn(B, N, N, m)
        links = torch.zeros(B, N, N)
        links[0, 0, 1] = 1                          # 0 <- 1 delivered, 0 <- 2 dropped
        st = run_rounds(cons, full_state(B, N, L), links, torch.randn(B, N, 16), 1)
        self.assertTrue(torch.allclose(st['L'][0, 0], (1 - cons.eps) * L[0, 0] + cons.eps * L[0, 1], atol=1e-6))
        self.assertTrue(torch.allclose(st['L'][0, 2], L[0, 2]))   # agent 2 received nothing


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestEquivarianceAndGradients(unittest.TestCase):
    """Permutation equivariance of the full agent; gradient flow."""

    def random_inputs(self, B, N, K, seed):
        """Random mode-A local observation dict with consistent masks."""
        g = torch.Generator().manual_seed(seed)
        alive = torch.ones(B, N)
        alive[:, -1] = 0
        m = (torch.rand(B, N, N + 8, generator=g) < 0.5).float()
        m[:, :, :N] *= alive.unsqueeze(1)
        m[:, torch.arange(N), torch.arange(N)] = 1
        m = m * alive.unsqueeze(-1)
        links = (torch.rand(B, K, N, N, generator=g) < 0.8).float()
        links = links * (1 - torch.eye(N)) * alive.view(B, 1, N, 1) * alive.view(B, 1, 1, N)
        return dict(o=torch.randn(B, N, 14, generator=g), e=torch.randn(B, 8, 7, generator=g), m=m,
                    c=torch.rand(B, N, 4, generator=g), alive=alive, links=links,
                    delay=torch.zeros(B, dtype=torch.long))

    @staticmethod
    def permute(obs, perm):
        """Relabel agent slots with ``perm`` (new slot n = old slot perm[n])."""
        out = dict(obs)
        for k in ('o', 'c', 'alive'):
            out[k] = obs[k][:, perm]
        N = len(perm)
        m = obs['m'][:, perm]
        out['m'] = torch.cat([m[:, :, :N][:, :, perm], m[:, :, N:]], -1)
        out['links'] = obs['links'][:, :, perm][:, :, :, perm]
        return out

    def run_two_steps(self, agent, obs_list):
        """Two decision steps (second one uses the message history of the first)."""
        state = agent.init_state(obs_list[0]['alive'])
        hist = []
        for obs in obs_list:
            q, state, msgs, aux = agent.forward_step(obs, state, hist, 0.5)
            state['a'] = q.argmax(-1)
            hist = (hist + [msgs])[-2:]
        return q, aux

    def test_permuting_agents_permutes_rows(self):
        """q and every plan copy are permuted consistently when agent slots are relabelled."""
        from dycon.modules.agent import DyConAgent
        cfg = cpu_config()
        torch.manual_seed(0)
        dims = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)
        agent = DyConAgent(cfg, dims).eval()
        B, N, K = 2, 6, cfg.consensus.K
        obs = [self.random_inputs(B, N, K, s) for s in (10, 11)]
        perm = torch.tensor([3, 0, 5, 1, 4, 2])
        with torch.no_grad():
            q, aux = self.run_two_steps(agent, obs)
            qp, auxp = self.run_two_steps(agent, [self.permute(o, perm) for o in obs])
        self.assertTrue(torch.allclose(qp, q[:, perm], atol=1e-4))
        self.assertTrue(torch.allclose(auxp['P'], aux['P'][:, perm][:, :, perm], atol=1e-5))
        self.assertTrue(torch.equal(auxp['known'], aux['known'][:, perm][:, :, perm]))

    def test_gradient_flows_through_all_K_rounds(self):
        """Agent 0's final copy depends on agent 3's initial copy on a path of 3 hops only if K >= 3."""
        B, N, m = 1, 4, 3
        links = line_graph(N).unsqueeze(0)
        for K, nonzero in ((3, True), (2, False)):
            cons = make_consensus(K=K, eps_loc=0.0)
            L0 = torch.randn(B, N, N, m, requires_grad=True)
            st = run_rounds(cons, full_state(B, N, L0), links, torch.randn(B, N, 16), K)
            st['L'][0, 0].sum().backward()
            grad = L0.grad[0, 3].abs().sum().item()
            self.assertEqual(grad > 0, nonzero, 'K=%d grad=%g' % (K, grad))

    def test_gradient_reaches_attention_g_theta_psi_floc(self):
        """A loss on Q alone produces non-zero gradients in every consensus module."""
        from dycon.modules.agent import DyConAgent
        cfg = cpu_config()
        torch.manual_seed(0)
        agent = DyConAgent(cfg, dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5))
        obs = [self.random_inputs(2, 6, cfg.consensus.K, s) for s in (1, 2)]
        q, _ = self.run_two_steps(agent, obs)
        q.sum().backward()
        cons = agent.consensus
        for name, module in (('query', cons.query), ('key', cons.key), ('g_theta', cons.g_theta),
                             ('W_psi', cons.W_psi), ('f_loc', cons.f_loc), ('encoder', agent.encoder)):
            total = sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
            self.assertGreater(total, 0, name)


if __name__ == '__main__':
    unittest.main()
