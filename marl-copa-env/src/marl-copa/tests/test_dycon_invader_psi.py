"""--invader-psi / scripts/dycon_train_OPM.sh (user, 2026-11-23): the invader report travels in psi and the Q-head reads it.

Off: the agent is exactly the former one. On: psi = [W_psi e; (seen, x, y, age / scale)], the report is the own
sighting or the freshest one received this step (relayed round by round, age + delay), and an agent without a
report gets the plain Q-head input.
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
INV = N + 7                                     # invader column of the mask


def agent(on, K=None, **model):
    """A mode-A agent with / without the option (``K`` consensus rounds)."""
    from dycon.modules.agent import DyConAgent
    torch.manual_seed(0)
    extra = dict(consensus={'K': K}) if K is not None else {}
    return DyConAgent(cpu_config(model=dict(invader_psi=on, **model), **extra), DIMS)


def local_obs(K, links=None, delay=0, seers=(), inv_pos=(0.3, -0.4), seed=1):
    """Mode-A local observation: agents in ``seers`` see the invader at ``inv_pos``; nobody sees a teammate."""
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(B, N, 14, generator=g) > 0.5).float()
    m[:, :, :N] = torch.eye(N)
    m[:, :, INV] = 0
    for i in seers:
        m[:, i, INV] = 1
    e = torch.randn(B, 8, 7, generator=g)
    e[:, 7, :2] = torch.tensor(inv_pos)
    return dict(o=torch.randn(B, N, 14, generator=g), e=e, m=m, c=torch.rand(B, N, 4, generator=g),
                alive=torch.ones(B, N), links=torch.zeros(B, K, N, N) if links is None else links,
                delay=torch.full((B,), delay, dtype=torch.long))


def chain_links(K):
    """0 <-> 1 <-> 2 in every round; agents 3..5 hear nobody."""
    links = torch.zeros(B, K, N, N)
    for a, b in ((0, 1), (1, 2)):
        links[:, :, a, b] = 1
        links[:, :, b, a] = 1
    return links


def step(ag, obs, hist=None, state=None):
    state = ag.init_state(obs['alive']) if state is None else state
    return ag.forward_step(obs, state, hist or [], 0.7)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestInvaderPsi(unittest.TestCase):

    def test_off_unchanged(self):
        """Off: same parameter names and shapes as before the option; no report in aux."""
        off = agent(False)
        sd = off.state_dict()
        self.assertFalse(any(k.startswith('q_inv') for k in sd))
        self.assertEqual(sd['consensus.g_theta.0.weight'].shape[1], 128 + 4 + 8)
        self.assertEqual(sd['consensus.key.weight'].shape[1], 4 + 8)
        self.assertEqual(off.d_msg_psi, 8)
        obs = local_obs(off.K, chain_links(off.K), seers=(0,))
        self.assertNotIn('inv_report', step(off, obs)[3])

    def test_on_shapes(self):
        """On: psi readers take 8 + 4 numbers, W_psi still outputs 8, q_inv has no bias."""
        on = agent(True)
        sd = on.state_dict()
        self.assertEqual(sd['consensus.W_psi.weight'].shape[0], 8)
        self.assertEqual(sd['consensus.g_theta.0.weight'].shape[1], 128 + 4 + 12)
        self.assertEqual(sd['consensus.phi_w.0.weight'].shape[1], 12)
        self.assertIn('q_inv.weight', sd)
        self.assertNotIn('q_inv.bias', sd)
        K = on.K
        _, _, msgs, _ = step(on, local_obs(K, chain_links(K), seers=(0,)))
        self.assertEqual(msgs[0]['psi'].shape[-1], 12)

    def test_relay_through_rounds(self):
        """0 sees the invader; with K = 2 the report reaches 1 (round 0) and 2 (round 1) at age 0; 3..5 get nothing."""
        on = agent(True, K=2)
        obs = local_obs(2, chain_links(2), seers=(0,))
        rep = step(on, obs)[3]['inv_report']
        self.assertEqual(rep[0, :, 0].tolist(), [1, 1, 1, 0, 0, 0])
        for i in (0, 1, 2):
            self.assertTrue(torch.allclose(rep[0, i, 1:3], torch.tensor([0.3, -0.4])))
            self.assertEqual(rep[0, i, 3].item(), 0.0)
        self.assertEqual(rep[0, 3:].abs().sum().item(), 0.0)
        # K = 1: only one hop.
        on1 = agent(True, K=1)
        rep1 = step(on1, local_obs(1, chain_links(1), seers=(0,)))[3]['inv_report']
        self.assertEqual(rep1[0, :, 0].tolist(), [1, 1, 0, 0, 0, 0])

    def test_own_sighting_wins_and_delay_ages(self):
        """An agent that sees the invader keeps its own (age 0) report; a delayed message arrives older."""
        on = agent(True, K=1)
        links = torch.zeros(B, 1, N, N)
        links[:, :, 1, 0] = 1                                       # 1 hears 0
        obs = local_obs(1, links, delay=1, seers=(0,))
        state = on.init_state(obs['alive'])
        _, state, msgs, aux = on.forward_step(obs, state, [], 0.7)
        self.assertEqual(aux['inv_report'][0, 1, 0].item(), 0.0)     # delay 1: nothing has arrived yet
        state['a'] = torch.zeros(B, N, dtype=torch.long)
        _, _, _, aux = on.forward_step(obs, state, [msgs], 0.7)
        self.assertEqual(aux['inv_report'][0, 1, 0].item(), 1.0)
        self.assertAlmostEqual(aux['inv_report'][0, 1, 3].item(), 1 / on.inv_scale, places=6)
        # Both see it: each keeps its own sighting (age 0).
        both = local_obs(1, links, seers=(0, 1), inv_pos=(0.1, 0.2))
        rep = step(on, both)[3]['inv_report']
        self.assertEqual(rep[0, 1, 3].item(), 0.0)

    def test_no_report_gives_plain_q(self):
        """Agents without a report: Q equal to the on-agent with q_inv = 0, and the invader position cannot move it."""
        on = agent(True)
        K = on.K
        obs = local_obs(K, chain_links(K), seers=(0,))
        q = step(on, obs)[0]
        with torch.no_grad():
            saved = on.q_inv.weight.clone()
            on.q_inv.weight.zero_()
            q_plain = step(on, obs)[0]
            on.q_inv.weight.copy_(saved)
        self.assertTrue(torch.allclose(q[:, 3:], q_plain[:, 3:], atol=1e-6))   # 3..5 hold no report
        self.assertFalse(torch.allclose(q[:, :3], q_plain[:, :3]))
        moved = local_obs(K, chain_links(K), seers=(0,), inv_pos=(-0.8, 0.9))
        q2 = step(on, moved)[0]
        self.assertTrue(torch.allclose(q[:, 3:], q2[:, 3:], atol=1e-6))
        self.assertFalse(torch.allclose(q[:, 2], q2[:, 2]))                    # 2 learns it over the radio
        # Nobody sees it: the invader position is invisible to everyone.
        q3 = step(on, local_obs(K, chain_links(K)))[0]
        q4 = step(on, local_obs(K, chain_links(K), inv_pos=(0.9, 0.9)))[0]
        self.assertTrue(torch.allclose(q3, q4, atol=1e-6))

    def test_mode_B_ego_sighting(self):
        """Mode B + ego: the report is the invader track (p / L, age) of the agent itself."""
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        cfg = cpu_config(obs={'mode': 'B', 'ego': True}, model={'invader_psi': True})
        venv = VecEnv(cfg, 1, 0, in_process=True)
        obs = venv.reset()
        ag = build(cfg, dims_from_obs(obs, cfg)).agent
        venv.close()
        n, k = obs['ob_mask'].shape[1:]
        ob_tok = torch.zeros(1, n, k, obs['ob_tok'].shape[-1])
        ob_mask = torch.zeros(1, n, k)
        ob_tok[0, 2, n + 7, :2] = torch.tensor([0.25, -0.1])
        ob_tok[0, 2, n + 7, -1] = 3.0
        ob_mask[0, 2, n + 7] = 1
        rep, own = ag.sighting(dict(ob_tok=ob_tok, ob_mask=ob_mask, ob_self=torch.zeros(1, n, 18)), torch.ones(1, n))
        self.assertEqual(rep[0, :, 0].tolist(), [1.0 if i == 2 else 0.0 for i in range(n)])
        self.assertTrue(torch.allclose(rep[0, 2], torch.tensor([1.0, 0.25, -0.1, 3.0 / ag.inv_scale])))
        self.assertEqual(own.shape, (1, n, 2))

    def test_config(self):
        """CLI on / off, legacy + flag accepted, mode B needs --ego, old saved runs reload off, baseline notice."""
        import tempfile
        import yaml
        from dycon.config import from_cli, load_run_config, psi_size
        self.assertFalse(from_cli(['--device', 'cpu'])[0].model.invader_psi)
        cfg = from_cli(['--legacy', '--invader-psi', '--device', 'cpu'])[0]
        self.assertTrue(cfg.model.invader_psi and cfg.training.legacy)
        self.assertEqual(psi_size(cfg), cfg.assumptions.d_psi + 4)
        from_cli(['--legacy', '--invader-psi', '--obs-mode', 'B', '--ego', '--device', 'cpu'])
        with self.assertRaises(ValueError):
            from_cli(['--invader-psi', '--obs-mode', 'B', '--device', 'cpu'])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            from_cli(['--invader-psi', '--no-invader-psi'])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            from_cli(['--invader-psi', '--method', 'aqmix', '--device', 'cpu'])
        self.assertIn('invader_psi', out.getvalue())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'effective_config.yaml'
            for model, expected in (({'n_roles': 3}, False), ({'invader_psi': True}, True)):
                path.write_text(yaml.safe_dump({'model': model, 'device': 'cpu'}))
                self.assertEqual(load_run_config(path).model.invader_psi, expected, model)

    def test_m7_counts_report(self):
        """M7 message bytes include the 4 extra numbers."""
        import numpy as np
        from dycon.metrics import dycon_comm
        msgs = [dict(alive=np.ones(3), known=np.eye(3))]
        _, off, _ = dycon_comm(msgs, cpu_config(), 4)
        _, on, _ = dycon_comm(msgs, cpu_config(model={'invader_psi': True}), 4)
        self.assertEqual(on - off, 3 * 4 * cpu_config().channel.bytes_per_float)

    def test_learner_update(self):
        """Legacy + flag, modes A and B-ego: one CPU update is finite, logs inv_report_frac, trains q_inv."""
        from test_dycon_learner import filled_method
        for obs in ({'mode': 'A'}, {'mode': 'B', 'ego': True}):
            torch.manual_seed(0)
            cfg = cpu_config(obs=obs, training={'batch_size': 8, 'legacy': True}, model={'invader_psi': True})
            method = filled_method(cfg, episodes_steps=40, n_envs=4)
            method.learner.optimizer.step = lambda: None
            stats = method.update(0.7, None, 0)
            self.assertTrue(all(math.isfinite(v) for v in stats.values()), obs)
            self.assertIn('inv_report_frac', stats)
            self.assertTrue(0.0 <= stats['inv_report_frac'] <= 1.0)
            grad = method.agent.q_inv.weight.grad
            self.assertIsNotNone(grad)

    def test_script(self):
        """scripts/dycon_train_OPM.sh = the old training + --invader-psi (dropped when --no-invader-psi is given)."""
        import subprocess
        root = Path(__file__).resolve().parents[1]
        text = (root / 'scripts' / 'dycon_train_OPM.sh').read_text()
        self.assertIn('dycon_train_old.sh" "$@" "${EXTRA[@]}"', text)
        self.assertIn('EXTRA=(--invader-psi)', text)
        res = subprocess.run(['bash', '-n', str(root / 'scripts' / 'dycon_train_OPM.sh')], capture_output=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == '__main__':
    unittest.main()
