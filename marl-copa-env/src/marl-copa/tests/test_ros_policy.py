"""Parity of the exported Go2 policy and the ROS2 input builder with the trained Agent (needs PyTorch)."""
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'copa', ROOT / 'copa/multiagent-particle-envs', ROOT / 'ros2_go2/ros2_go2'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    import torch
    import gym  # noqa: F401  (needed by the MPE environment)
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

import policy_io

SCALE = 30.0  # metres per MPE unit used by the simulated robots


def load_export_module():
    """Import scripts/export_policy.py as a module."""
    spec = importlib.util.spec_from_file_location('export_policy', ROOT / 'scripts/export_policy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def robot_state(agent):
    """Describe an MPE agent the way a robot would (metres, m/s)."""
    return dict(x=agent.state.p_pos[0] * SCALE, y=agent.state.p_pos[1] * SCALE,
                vx=agent.state.p_vel[0] * SCALE, vy=agent.state.p_vel[1] * SCALE,
                hold=int(agent.hold), at=int(agent.at), attributes=list(agent.attribute))


@unittest.skipUnless(HAS_DEPS, 'PyTorch / gym not installed; run inside the training container')
class RosPolicyParityTests(unittest.TestCase):
    """The robot-side pipeline must reproduce the trained policy's decision exactly."""

    @classmethod
    def setUpClass(cls):
        """Build an MPE84 state with 4 active agents and export a consensus policy."""
        from environment.mpe84 import make_env
        from modules.agent import Agent
        np.random.seed(3)
        torch.manual_seed(3)
        cls.env = make_env()
        for _ in range(3):  # team size cycles 2 -> 3 -> 4
            cls.env.reset()
        cls.prev = np.random.randint(5, size=6)
        for _ in range(8):
            cls.env.step(np.random.randint(5, size=6))
        native = yaml.safe_load((ROOT / 'copa/config/default.yaml').read_text())
        config = SimpleNamespace(**dict(native, method='consensus', has_coach=False, has_consensus=True,
            device='cpu', comm_range=0.5, consensus_rounds=2, consensus_hidden_dim=32,
            agent_hidden_dim=128, observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5))
        cls.agent = Agent(config).eval()
        cls.temp = tempfile.TemporaryDirectory()
        checkpoint = Path(cls.temp.name) / 'checkpoints'
        checkpoint.mkdir()
        torch.save(cls.agent.state_dict(), checkpoint / 'mac.th')
        (checkpoint / 'config.yaml').write_text(yaml.safe_dump(vars(config)))
        cls.meta = load_export_module().export_policy(checkpoint, Path(cls.temp.name) / 'export', ['torchscript'])
        cls.model = torch.jit.load(str(Path(cls.temp.name) / 'export/policy_go2.pt'))

    @classmethod
    def tearDownClass(cls):
        """Remove the temporary checkpoint and export."""
        cls.temp.cleanup()

    def native(self):
        """Slot-0 Q-values and strategy of the original Agent on the environment's own arrays."""
        env = self.env
        o = np.array([env._get_obs(a) for a in env.agents])
        e, c, mask = np.array(env.get_entities()), np.array(env.get_attributes()), env.get_observability()
        m, ms = mask[:, :14], mask[:, 14:]
        t = lambda x: torch.tensor(np.asarray(x)[None], dtype=torch.float32)
        h = self.agent.init_hidden(1, 6)
        with torch.no_grad():
            q, _, _, _ = self.agent(t(o), t(e), t(c) - 0.5, t(m), t(ms), h,
                                    torch.tensor(self.prev[None], dtype=torch.long))
        return q[0, 0].numpy(), self.agent.z_team[0, 0].numpy(), m, ms

    def robot_inputs(self, move_peer=None):
        """Inputs built by policy_io from robot-style states of the same situation."""
        agents = [a for a in self.env.world.agents if a.alive]
        states = [robot_state(a) for a in agents]
        if move_peer is not None:
            states[move_peer].update(x=-0.95 * SCALE, y=0.95 * SCALE)
        landmarks = {j: dict(x=lm.state.p_pos[0] * SCALE, y=lm.state.p_pos[1] * SCALE, type=lm.type,
                             size=lm.size, alive=lm.alive) for j, lm in enumerate(self.env.world.landmarks)}
        return policy_io.build_inputs(states[0], states[1:], list(self.prev[:len(agents)]), SCALE,
                                      self.meta, landmarks=landmarks), len(agents)

    def run_model(self, inputs):
        """Run the exported TorchScript model on policy_io inputs."""
        names = ('observation', 'entities', 'attributes', 'local_mask', 'full_mask', 'rnn_hidden', 'prev_action')
        with torch.no_grad():
            return self.model(*[torch.from_numpy(inputs[k]) for k in names])

    def test_exported_policy_matches_agent_on_robot_inputs(self):
        """Masks, Q-values, action and consensus strategy of slot 0 equal the trained Agent."""
        q_native, z_native, m, ms = self.native()
        inputs, n_alive = self.robot_inputs()
        self.assertEqual(n_alive, 4)
        np.testing.assert_array_equal(inputs['local_mask'][0, :n_alive], m[:n_alive])
        np.testing.assert_array_equal(inputs['full_mask'][0, :n_alive], ms[:n_alive])
        action, q, hidden, z = self.run_model(inputs)
        np.testing.assert_allclose(q.numpy(), q_native, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(z.numpy(), z_native, rtol=1e-4, atol=1e-5)
        self.assertEqual(int(action), int(np.argmax(q_native)))
        self.assertEqual(tuple(hidden.shape), (6, 128))

    def test_peer_leaving_comm_range_changes_strategy(self):
        """Moving a peer far away changes this robot's consensus strategy."""
        base, _ = self.robot_inputs()
        moved, _ = self.robot_inputs(move_peer=1)
        z_base = self.run_model(base)[3].numpy()
        z_moved = self.run_model(moved)[3].numpy()
        self.assertGreater(np.abs(z_base - z_moved).max(), 1e-4)

    def test_coach_methods_are_refused(self):
        """Coach methods cannot be exported for a single robot."""
        with self.assertRaises(ValueError):
            load_export_module().create_export_wrapper(self.agent, SimpleNamespace(has_coach=True))


class CommandTests(unittest.TestCase):
    """World-frame actions to body-frame velocity commands (no PyTorch needed)."""

    def test_action_to_cmd_vel_rotates_into_body_frame(self):
        """+x in the world is forward at yaw 0 and to the right (-y body) at yaw 90 degrees."""
        np.testing.assert_allclose(policy_io.action_to_cmd_vel(2, 0.0, 0.8), (0.8, 0.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(policy_io.action_to_cmd_vel(2, math.pi / 2, 0.8), (0.0, -0.8, 0.0), atol=1e-12)
        np.testing.assert_allclose(policy_io.action_to_cmd_vel(0, 1.0, 0.8), (0.0, 0.0, 0.0), atol=1e-12)

    def test_select_peers_filters_by_range_and_sorts(self):
        """Only peers within range are kept, nearest first."""
        own = dict(x=0.0, y=0.0)
        peers = [dict(x=10.0, y=0.0, id='b'), dict(x=3.0, y=4.0, id='a'), dict(x=20.0, y=0.0, id='c')]
        self.assertEqual([p['id'] for p in policy_io.select_peers(own, peers, 15.0, 5)], ['a', 'b'])

    def test_node_module_imports_without_ros(self):
        """The node module can be imported (and exits cleanly) where rclpy is missing."""
        import go2_consensus_node
        self.assertTrue(hasattr(go2_consensus_node, 'Go2ConsensusNode'))


if __name__ == '__main__':
    unittest.main()
