"""Tests of the reconnection feature (dycon/reconnect.py, --reconnect {off,obs,shaping,rule}, default rule).

* config: default ``rule``; ``--reconnect off``; runs saved before the feature load with ``off``;
* isolation counter (from received links only) and the rule's Q bonus;
* rule: an isolated agent is steered home, a connected one is not; the same
  policy code gives the same actions in a training-built and an eval-built method;
  inactive in mode B and with K = 0;
* shaping: the shaped replay reward formula; evaluation (M1) ignores it;
* obs: ghost features from local information; the agent still ignores every global key.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    import torch
    import yaml
    from dycon_test_utils import cpu_config


def silent_scenario(p_loss=1.0):
    """A val35 scenario whose channel drops every message (agents never hear anyone)."""
    import json
    from dycon.env.scenario import load_set
    sc = json.loads(json.dumps(load_set('val35')[0]))
    sc['channel']['p_loss'] = p_loss
    sc['channel']['delay'] = 0
    return sc


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestConfig(unittest.TestCase):
    """Defaults, CLI and old runs."""

    def test_default_and_cli(self):
        """Default is rule (user choice); --reconnect off / obs map to the config."""
        from dycon.config import from_cli
        self.assertEqual(cpu_config().reconnect.mode, 'rule')
        cfg, _ = from_cli(['--reconnect', 'off'])
        self.assertEqual(cfg.reconnect.mode, 'off')
        with self.assertRaises(ValueError):
            cpu_config(reconnect={'mode': 'teleport'})

    def test_old_run_loads_with_reconnect_off(self):
        """A run saved before the feature existed is replayed exactly as trained (off)."""
        from dycon.config import dump, load_run_config
        with tempfile.TemporaryDirectory() as tmp:
            dump(cpu_config(), tmp)
            path = Path(tmp) / 'effective_config.yaml'
            self.assertEqual(load_run_config(path).reconnect.mode, 'rule')
            data = yaml.safe_load(path.read_text())
            del data['reconnect']
            path.write_text(yaml.safe_dump(data))
            self.assertEqual(load_run_config(path).reconnect.mode, 'off')


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestRuleMechanics(unittest.TestCase):
    """Counter and Q bonus."""

    def test_isolation_counter(self):
        """Counts silent steps; a received message or a join resets it."""
        from dycon.reconnect import IsolationCounter
        c = IsolationCounter()
        c.reset(np.array([[1, 1, 0]]))
        none = np.zeros((1, 2, 3, 3))
        for _ in range(3):
            s = c.update(none, np.array([[1, 1, 0]]))
        self.assertEqual(s.tolist(), [[3, 3, 0]])
        heard = none.copy()
        heard[0, 1, 0, 1] = 1                                     # agent 0 hears agent 1 in round 1
        s = c.update(heard, np.array([[1, 1, 1]]))               # agent 2 joins
        self.assertEqual(s.tolist(), [[0, 4, 0]])

    def test_bonus_points_home(self):
        """Isolated at (0.5, 0): the -x move gets the largest bonus; connected or at home: none."""
        from dycon.reconnect import rule_bonus
        q = torch.tensor([[[0.0, 0.1, 0.9, 0.2, 0.3], [0.0, 0.1, 0.9, 0.2, 0.3], [0.0, 0.1, 0.9, 0.2, 0.3]]])
        pos = torch.tensor([[[0.5, 0.0], [0.5, 0.0], [0.01, 0.0]]])
        iso = torch.tensor([[True, False, True]])
        b = rule_bonus(q, pos, iso, blend=2.0)
        self.assertEqual(int((q + b)[0, 0].argmax()), 1)           # 1 = -x, towards home
        self.assertEqual(b[0, 1].abs().sum().item(), 0)            # connected
        self.assertEqual(b[0, 2].abs().sum().item(), 0)            # already at home
        self.assertEqual(int((q + rule_bonus(q, pos, iso, 0.0))[0, 0].argmax()), 2)   # blend 0: unchanged


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestRulePolicy(unittest.TestCase):
    """The rule inside DyConPolicy (used by training and evaluation)."""

    def run_policy(self, cfg, steps=8, train=True, seed=0):
        """Greedy actions and rally flags over ``steps`` steps of a silent scenario."""
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        venv = VecEnv(cfg, 1, 0, in_process=True)
        obs = venv.reset([silent_scenario()])
        torch.manual_seed(seed)
        method = build(cfg, dims_from_obs(obs, cfg), train=train)
        method.policy.reset(obs)
        acts, rallies = [], []
        for _ in range(steps):
            a, rec = method.policy.act(obs, 0.0, 0.5)
            acts.append(a.copy())
            rallies.append(rec['rally'].copy())
            obs, _, _, _ = venv.step(a)
        venv.close()
        return np.stack(acts), np.stack(rallies), method

    def test_isolated_agents_steer_home(self):
        """With every message lost, agents rally after tau_iso steps and (blend 2) move towards home."""
        from dycon.reconnect import MOVES
        cfg = cpu_config(assumptions={'reconnect_blend': 2.0})
        tau = cfg.assumptions.tau_iso
        acts, rally, _ = self.run_policy(cfg, steps=tau + 4)
        self.assertFalse(rally[:tau].any())
        self.assertTrue(rally[tau + 1:].any())
        from dycon.env.vec_env import VecEnv
        venv = VecEnv(cfg, 1, 0, in_process=True)
        obs = venv.reset([silent_scenario()])
        for t in range(tau + 2):
            if t == tau + 1:
                pos = obs['o'][0, :, 2:4]
                for i in np.where(rally[t, 0])[0]:
                    if np.hypot(*pos[i]) > 0.08:
                        self.assertGreater(MOVES[acts[t, 0, i]] @ (-pos[i]), 0, 'agent %d moves away' % i)
            obs, _, _, _ = venv.step(acts[t])
        venv.close()

    def test_off_never_rallies_and_train_equals_eval(self):
        """off: no rally. rule: a training-built and an eval-built policy act identically."""
        _, rally, _ = self.run_policy(cpu_config(reconnect={'mode': 'off'}))
        self.assertFalse(rally.any())
        a_train, r_train, _ = self.run_policy(cpu_config(), train=True)
        a_eval, r_eval, _ = self.run_policy(cpu_config(), train=False)
        np.testing.assert_array_equal(a_train, a_eval)
        np.testing.assert_array_equal(r_train, r_eval)

    def test_inactive_in_mode_B_and_K0(self):
        """No absolute position in mode B, no messages with K = 0: the rule stays off."""
        from dycon.rollout import DyConPolicy
        for cfg in (cpu_config(obs={'mode': 'B'}), cpu_config(consensus={'K': 0})):
            self.assertFalse(DyConPolicy(None, cfg.obs.mode, torch.device('cpu'), cfg).rule)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestShaping(unittest.TestCase):
    """Training-only shaping."""

    def test_formula(self):
        """r + w (gamma Phi' - Phi), Phi = -mean nearest-teammate distance (inactive agents ignored)."""
        from dycon.reconnect import potential, shaped_rewards
        pos = torch.tensor([[[[0.0, 0.0], [0.3, 0.0], [5.0, 5.0]], [[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]]]])
        alive = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]])
        self.assertAlmostEqual(potential(pos[0, 0], alive[0, 0]).item(), -0.3, places=6)
        r = shaped_rewards(torch.tensor([[1.0]]), pos, alive, 0.99, 0.1)
        self.assertAlmostEqual(r.item(), 1.0 + 0.1 * (0.99 * -0.1 + 0.3), places=6)

    def test_update_runs_and_evaluation_ignores_shaping(self):
        """The shaped learner updates; evaluation rows are identical with shaping on or off."""
        from dycon.env.scenario import load_set
        from dycon.env.vec_env import VecEnv
        from dycon.evaluate import evaluate_scenarios
        from dycon.methods import build, dims_from_obs
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_dycon_learner import filled_method
        cfg = cpu_config(training={'batch_size': 4}, reconnect={'mode': 'shaping'})
        stats = filled_method(cfg).update(0.7, None, 0)
        self.assertTrue(np.isfinite(stats['q_loss']))
        rows = []
        for mode in ('shaping', 'off'):
            c = cpu_config(env={'max_steps': 20}, reconnect={'mode': mode})
            venv = VecEnv(c, 2, 0, in_process=True)
            torch.manual_seed(0)
            m = build(c, dims_from_obs(venv.reset(), c), train=False)
            rows.append([r['M1_reward'] for r in evaluate_scenarios(m, venv, load_set('val35')[:2], c)])
            venv.close()
        self.assertEqual(rows[0], rows[1])


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestObsOption(unittest.TestCase):
    """Ghost-teammate features."""

    def test_ghost_tracker(self):
        """Last seen teammate (relative), its age and decay, senders heard, silent steps."""
        from dycon.reconnect import GhostTracker
        g = GhostTracker(3, decay=0.5, horizon=10)
        g.reset()
        o = np.zeros((3, 14), dtype=np.float32)
        o[0, 2:4], o[1, 2:4], o[2, 2:4] = (0, 0), (0.1, 0), (0.9, 0.9)
        m = np.zeros((3, 11))
        m[0, 1] = m[1, 0] = 1
        links = np.zeros((1, 3, 3))
        links[0, 0, 1] = 1
        rc = g.step('A', np.ones(3), links, m=m, o=o)
        np.testing.assert_allclose(rc[0], [0.1, 0, 0, 1, 0.5, 0])
        self.assertEqual(rc[2, 3], 0)                              # agent 2 has never seen anyone
        o[0, 2:4] = (-0.2, 0)                                      # agent 0 moves away, sees nobody
        rc = g.step('A', np.ones(3), np.zeros((1, 3, 3)), m=np.zeros((3, 11)), o=o)
        np.testing.assert_allclose(rc[0], [0.3, 0, 0.1, 0.5, 0, 0.1], atol=1e-6)

    def test_obs_mode_update_and_no_leak(self):
        """The obs variant trains; its actions ignore perturbed global-only keys."""
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        from dycon.rollout import DyConPolicy
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_dycon_learner import filled_method
        cfg = cpu_config(training={'batch_size': 4}, reconnect={'mode': 'obs'})
        self.assertTrue(np.isfinite(filled_method(cfg).update(0.7, None, 0)['q_loss']))
        venv = VecEnv(cfg, 2, 1000, in_process=True)
        obs = venv.reset()
        self.assertEqual(obs['rc'].shape[-1], 6)
        torch.manual_seed(0)
        method = build(cfg, dims_from_obs(obs, cfg))
        twin = DyConPolicy(method.agent, 'A', torch.device('cpu'), cfg)
        method.policy.reset(obs)
        twin.reset(obs)
        rng = np.random.default_rng(0)
        for _ in range(10):
            fake = {k: v.copy() for k, v in obs.items()}
            fake['ms'] = rng.integers(0, 2, fake['ms'].shape).astype(np.float32)
            fake['pos'] = rng.normal(size=fake['pos'].shape).astype(np.float32)
            fake['G'] = rng.integers(0, 2, fake['G'].shape).astype(np.float32)
            a, _ = method.policy.act(obs, 0.0, 0.5)
            b, _ = twin.act(fake, 0.0, 0.5)
            np.testing.assert_array_equal(a, b)
            obs, _, _, _ = venv.step(a)
        venv.close()


if __name__ == '__main__':
    unittest.main()
