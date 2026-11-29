"""The global state must never enter DyCon's action choice (brief, "Rules").

Static checks: the agent's interface has no global-state argument and refuses
any non-local key. Dynamic checks on real environment observations: changing
everything an agent cannot know (full mask M* = ``ms``, positions, the graph,
entities no agent can see; in mode B the whole global entity list) leaves
every action and Q-value unchanged.
"""
import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    import torch
    from dycon_test_utils import cpu_config

GLOBAL_KEYS = ('ms', 'pos', 'G', 'since_event', 'join', 'leave', 't')


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestNoGlobalStateLeak(unittest.TestCase):
    """Global information is used by the mixer only."""

    def test_interface_has_no_global_inputs(self):
        """forward_step takes (obs, state, hist, T_r) and LOCAL_KEYS hold no global key."""
        from dycon.modules.agent import DyConAgent, LOCAL_KEYS
        params = list(inspect.signature(DyConAgent.forward_step).parameters)
        self.assertEqual(params, ['self', 'obs', 'state', 'hist', 'T_r'])
        for mode in ('A', 'B'):
            self.assertFalse(set(GLOBAL_KEYS) & LOCAL_KEYS[mode])
        self.assertNotIn('e', LOCAL_KEYS['B'])     # mode B never sees absolute entity coordinates

    def test_agent_refuses_global_keys(self):
        """Passing ms (or any non-local key) to the agent raises."""
        from dycon.modules.agent import DyConAgent
        cfg = cpu_config()
        agent = DyConAgent(cfg, dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5))
        B, N = 1, 6
        obs = dict(o=torch.zeros(B, N, 14), e=torch.zeros(B, 8, 7), m=torch.zeros(B, N, 14),
                   c=torch.zeros(B, N, 4), alive=torch.ones(B, N),
                   links=torch.zeros(B, cfg.consensus.K, N, N), delay=torch.zeros(B, dtype=torch.long),
                   ms=torch.ones(B, N, 14))
        with self.assertRaises(ValueError):
            agent.forward_step(obs, agent.init_state(obs['alive']), [], 1.0)

    def check_mode(self, mode, model=None, ego=False):
        """Roll out 30 steps; at each step perturb all global-only information and compare Q-values."""
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        from dycon.rollout import DyConPolicy
        cfg = cpu_config(obs=dict(mode=mode, **({'ego': True} if ego else {})), **({'model': model} if model else {}))
        torch.manual_seed(0)
        venv = VecEnv(cfg, 2, 1000, in_process=True)
        obs = venv.reset()
        method = build(cfg, dims_from_obs(obs, cfg))
        policy = method.policy
        twin = DyConPolicy(method.agent, mode, torch.device('cpu'), cfg)     # same reconnect rule as the policy
        policy.reset(obs)
        twin.reset(obs)
        rng = np.random.default_rng(0)
        N = obs['o'].shape[1]
        for t in range(30):
            fake = {k: v.copy() for k, v in obs.items()}
            fake['ms'] = rng.integers(0, 2, fake['ms'].shape).astype(np.float32)
            fake['pos'] = rng.normal(size=fake['pos'].shape).astype(np.float32)
            fake['G'] = rng.integers(0, 2, fake['G'].shape).astype(np.float32)
            fake['since_event'] = rng.integers(0, 50, fake['since_event'].shape)
            # Readout-only keys (dycon/readout.py) must not reach the agent either.
            fake['vel'] = rng.normal(size=fake['vel'].shape).astype(np.float32)
            fake['hold'] = rng.integers(0, 4, fake['hold'].shape)
            fake['at'] = rng.integers(-1, 5, fake['at'].shape)
            fake['lm_alive'] = rng.integers(0, 2, fake['lm_alive'].shape).astype(np.float32)
            if mode == 'A':
                # Landmarks that no agent can see may be changed arbitrarily.
                hidden = obs['m'][:, :, N:].sum(1) == 0                      # [B, L]
                fake['e'][hidden] = rng.normal(size=(int(hidden.sum()), fake['e'].shape[-1]))
            else:
                fake['e'] = rng.normal(size=fake['e'].shape).astype(np.float32)   # mode B: no use at all
            a, rec = policy.act(obs, 0.0, 0.5)
            b, rec2 = twin.act(fake, 0.0, 0.5)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(rec['aux']['P'], rec2['aux']['P'], atol=1e-6)
            # The diagnostic colour head reads local quantities only, too.
            np.testing.assert_allclose(rec['aux']['target_logits'], rec2['aux']['target_logits'], atol=1e-6)
            taken = rng.integers(0, 5, a.shape) * obs['alive'].astype(np.int64)   # random actions explore more states
            obs, _, _, _ = venv.step(taken)
            policy.state['a'] = torch.as_tensor(taken)
            twin.state['a'] = torch.as_tensor(taken)
        venv.close()

    def test_mode_A_actions_ignore_global_state(self):
        """Mode A: actions identical under perturbed ms / pos / G / invisible entities."""
        self.check_mode('A')

    def test_mode_B_actions_ignore_global_state(self):
        """Mode B: actions identical under perturbed ms / pos / G / global entity list."""
        self.check_mode('B')

    def test_q_read_psi_ignores_global_state(self):
        """--q-read-psi (the Q-head reads received messages): still no global information, modes A and B."""
        self.check_mode('A', {'q_read_psi': True})
        self.check_mode('B', {'q_read_psi': True})

    def test_invader_psi_ignores_global_state(self):
        """--invader-psi (invader report in psi, read by the Q-head): no global information, modes A and B + ego."""
        self.check_mode('A', {'invader_psi': True})
        self.check_mode('B', {'invader_psi': True}, ego=True)


if __name__ == '__main__':
    unittest.main()
