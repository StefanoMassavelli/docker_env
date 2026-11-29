"""--q-read-psi (user option, 2026-11-21): the Q-head also reads the (c, psi) received from teammates this step.

Off: the agent is exactly the former one. On: the read only uses messages actually received (links, sender
alive, radio delay), an agent that heard nobody has the plain Q-head, and the TD gradient trains the reader
and reaches W_psi.
"""
import contextlib
import io
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import torch
    from dycon_test_utils import cpu_config

DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)
B, N = 2, 6


def agent_pair():
    """(off, on) agents built from the same seed."""
    from dycon.modules.agent import DyConAgent
    torch.manual_seed(0)
    off = DyConAgent(cpu_config(model={'q_read_psi': False}), DIMS)
    torch.manual_seed(0)
    on = DyConAgent(cpu_config(model={'q_read_psi': True}), DIMS)
    return off, on


def local_obs(K, links=None, delay=0, seed=1):
    """Random mode-A local observation of N = 6 agents; ``links`` [B, K, N, N] (default: nobody hears anybody).

    The agent part of the sensing mask is self-only, so no agent SEES another one: anything an agent learns
    about a teammate comes over the radio.
    """
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(B, N, 14, generator=g) > 0.5).float()
    m[:, :, :N] = torch.eye(N)
    return dict(o=torch.randn(B, N, 14, generator=g), e=torch.randn(B, 8, 7, generator=g),
                m=m, c=torch.rand(B, N, 4, generator=g),
                alive=torch.ones(B, N), links=torch.zeros(B, K, N, N) if links is None else links,
                delay=torch.full((B,), delay, dtype=torch.long))


def pair_links(K):
    """Agents 0 and 1 hear each other in every round; nobody else hears anybody."""
    links = torch.zeros(B, K, N, N)
    links[:, :, 0, 1] = 1
    links[:, :, 1, 0] = 1
    return links


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestQReadPsi(unittest.TestCase):

    def test_off_unchanged_and_same_init(self):
        """Off: no new parameter. On: reader + q_ctx, every other parameter starts identical (forked RNG)."""
        off, on = agent_pair()
        self.assertFalse(any(k.startswith(('psi_reader', 'q_ctx')) for k in off.state_dict()))
        new = {k for k in on.state_dict() if k not in off.state_dict()}
        self.assertTrue(new and all(k.startswith(('psi_reader.', 'q_ctx.')) for k in new), new)
        self.assertNotIn('q_ctx.bias', on.state_dict())
        for k, v in off.state_dict().items():
            self.assertTrue(torch.equal(v, on.state_dict()[k]), k)

    def test_zero_ctx_weight_gives_plain_q(self):
        """With q_ctx = 0 the on-agent gives exactly the off-agent's Q (the read is additive)."""
        off, on = agent_pair()
        with torch.no_grad():
            on.q_ctx.weight.zero_()
        K = off.K
        obs = local_obs(K, pair_links(K))
        q_off = off.forward_step(obs, off.init_state(obs['alive']), [], 0.7)[0]
        q_on = on.forward_step(obs, on.init_state(obs['alive']), [], 0.7)[0]
        self.assertTrue(torch.allclose(q_off, q_on, atol=1e-6))

    def test_reads_only_heard_senders(self):
        """Agents 0 and 1 linked: their Q changes with the read; isolated agents keep the plain Q-head output.
        Perturbing an unheard agent's observation never changes agent 0's Q."""
        _, on = agent_pair()
        K = on.K
        obs = local_obs(K, pair_links(K))
        q, _, _, aux = on.forward_step(obs, on.init_state(obs['alive']), [], 0.7)
        self.assertEqual(aux['psi_heard'][0].tolist(), [1, 1, 0, 0, 0, 0])
        with torch.no_grad():
            saved = on.q_ctx.weight.clone()
            on.q_ctx.weight.zero_()
            q_plain = on.forward_step(obs, on.init_state(obs['alive']), [], 0.7)[0]
            on.q_ctx.weight.copy_(saved)
        self.assertFalse(torch.allclose(q[:, :2], q_plain[:, :2]))
        self.assertTrue(torch.allclose(q[:, 2:], q_plain[:, 2:], atol=1e-6))
        other = {k: v.clone() for k, v in obs.items()}
        other['o'][:, 2] += 5.0
        other['c'][:, 2] = 1.0 - other['c'][:, 2]
        q2 = on.forward_step(other, on.init_state(other['alive']), [], 0.7)[0]
        self.assertTrue(torch.allclose(q[:, 0], q2[:, 0], atol=1e-6))
        # The sender's observation does reach agent 0 through the read.
        sender = {k: v.clone() for k, v in obs.items()}
        sender['o'][:, 1] += 5.0
        with torch.no_grad():
            on.q_ctx.weight.zero_()
            base = on.forward_step(obs, on.init_state(obs['alive']), [], 0.7)[0] - \
                on.forward_step(sender, on.init_state(sender['alive']), [], 0.7)[0]
            on.q_ctx.weight.copy_(saved)
        full = q - on.forward_step(sender, on.init_state(sender['alive']), [], 0.7)[0]
        self.assertFalse(torch.allclose(base[:, 0], full[:, 0]))

    def test_heard_mask_rounds_and_sender_alive(self):
        """Heard = delivered in at least one round by an active sender, to an active receiver."""
        from dycon.modules.inbox_read import heard_mask
        K = 3
        links = torch.zeros(1, K, 3, 3)
        links[0, 1, 0, 1] = 1                      # 1 -> 0 only in round 1
        links[0, :, 0, 2] = 1                      # 2 -> 0 always, but 2 was not active when sending
        inboxes = [dict(alive=torch.tensor([[1., 1., 0.]])) for _ in range(K)]
        mask = heard_mask(inboxes, links, torch.ones(1, 3))
        self.assertEqual(mask[0].tolist(), [[0, 1, 0], [0, 0, 0], [0, 0, 0]])
        self.assertEqual(heard_mask(inboxes, links, torch.tensor([[0., 1., 1.]]))[0, 0].sum().item(), 0)

    def test_nobody_heard_zero_context(self):
        """No sender: zero context, no NaN."""
        from dycon.modules.inbox_read import PsiReader
        torch.manual_seed(0)
        reader = PsiReader(16, 4, 8, 8, 2)
        inbox = dict(c=torch.rand(1, 3, 4), psi=torch.randn(1, 3, 8), alive=torch.ones(1, 3))
        ctx, heard = reader(torch.randn(1, 3, 16), [inbox], torch.zeros(1, 1, 3, 3), torch.ones(1, 3))
        self.assertTrue(torch.equal(ctx, torch.zeros_like(ctx)))
        self.assertEqual(heard.sum().item(), 0)
        with self.assertRaises(ValueError):
            PsiReader(16, 4, 8, 10, 4)

    def test_radio_delay(self):
        """Delay 1: at the first step nothing has arrived yet; one step later the previous message is read."""
        _, on = agent_pair()
        K = on.K
        obs = local_obs(K, pair_links(K), delay=1)
        state = on.init_state(obs['alive'])
        _, state, msgs, aux = on.forward_step(obs, state, [], 0.7)
        self.assertEqual(aux['psi_heard'].sum().item(), 0)
        state['a'] = torch.zeros(B, N, dtype=torch.long)
        _, _, _, aux = on.forward_step(obs, state, [msgs], 0.7)
        self.assertEqual(aux['psi_heard'][0].tolist(), [1, 1, 0, 0, 0, 0])

    def test_learner_trains_reader(self):
        """One CPU update with the option: finite; TD gradient on psi_reader, q_ctx and W_psi."""
        from test_dycon_learner import filled_method
        torch.manual_seed(0)
        cfg = cpu_config(training={'batch_size': 8}, model={'q_read_psi': True},
                         loss={'use_acc': False, 'use_mi': False, 'use_coh': False, 'lambda_div': 0.0,
                               'lambda_cap': 0.0})
        method = filled_method(cfg, episodes_steps=40, n_envs=4)
        method.learner.optimizer.step = lambda: None
        stats = method.update(0.7, None, 0)
        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        agent = method.agent
        for name, module in dict(psi_reader=agent.psi_reader, q_ctx=agent.q_ctx, W_psi=agent.consensus.W_psi).items():
            total = sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
            self.assertGreater(total, 0, name)

    def test_cli(self):
        """Default on; --no-q-read-psi switches it off; a baseline given --q-read-psi prints the DyCon-only notice."""
        from dycon.config import from_cli
        self.assertTrue(from_cli(['--device', 'cpu'])[0].model.q_read_psi)
        self.assertTrue(from_cli(['--q-read-psi', '--device', 'cpu'])[0].model.q_read_psi)
        self.assertFalse(from_cli(['--no-q-read-psi', '--device', 'cpu'])[0].model.q_read_psi)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            from_cli(['--q-read-psi', '--no-q-read-psi'])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            from_cli(['--q-read-psi', '--method', 'aqmix', '--device', 'cpu'])
        self.assertIn('q_read_psi', out.getvalue())

    def test_old_runs_reload_without_reader(self):
        """A run saved before the option existed (no model.q_read_psi) is rebuilt without it; saved values are kept."""
        import tempfile
        import yaml
        from dycon.config import load_run_config
        with tempfile.TemporaryDirectory() as d:
            for model, expected in (({'n_roles': 3}, False), ({'q_read_psi': True}, True), ({'q_read_psi': False}, False)):
                path = Path(d) / 'effective_config.yaml'
                path.write_text(yaml.safe_dump({'model': model, 'device': 'cpu'}))
                self.assertEqual(load_run_config(path).model.q_read_psi, expected, model)


if __name__ == '__main__':
    unittest.main()
