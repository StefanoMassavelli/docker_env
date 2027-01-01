"""Tests of observation mode B (cone sensor) and of Mode A staying bit-for-bit unchanged.

* cone length in metres, never hard-coded: default = equal area with the 0.1 L disc (1.126 m at 120 deg, L = 6.5 m);
* an entity just inside / just outside the range; just inside / just outside the 120 deg aperture;
  an entity behind the agent is invisible;
* egocentric features R(-theta)(p_j - p_i) rotate with the heading;
* heading = velocity direction, held while the speed is at most the threshold;
* noise always on: the scenario's per-episode draws are used, --p-d / --sigma / --perception-delay
  replace them; --fov-noise is a stub that refuses non-zero values;
* the observation mode is stored with every checkpoint; loading across modes fails clearly;
* communication does not depend on the cone; Mode B GIF frames draw;
* default (no flag) Mode A observations are bit-for-bit those recorded before this change.
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    from dycon_test_utils import cpu_config

RANGE = 0.6


def world(others, vel=(1.0, 0.0), landmarks=()):
    """Agent 0 at the origin with velocity ``vel``; other agents at ``others``; landmarks (pos, size)."""
    def agent(i, pos, v=(0.0, 0.0)):
        return SimpleNamespace(i=i, alive=True, hold=0, at=-1,
                               state=SimpleNamespace(p_pos=np.array(pos, float), p_vel=np.array(v, float)))
    agents = [agent(0, (0.0, 0.0), vel)] + [agent(k + 1, p) for k, p in enumerate(others)]
    lms = [SimpleNamespace(alive=True, type=1, size=s, state=SimpleNamespace(p_pos=np.array(p, float)))
           for p, s in landmarks]
    return SimpleNamespace(agents=agents, landmarks=lms)


def sense(w, heading_min_speed=0.05, fov_deg=120, steps=1, vels=None):
    """Ideal-noise sensor (p_d 1, sigma 0, no delay) on world ``w``; returns the last observation."""
    from dycon.env.sensing import OnboardSensing
    s = OnboardSensing(RANGE, math.radians(fov_deg), 5, len(w.agents), len(w.landmarks), heading_min_speed)
    s.reset(1.0, 0.0, 0, 0)
    out = None
    for t in range(steps):
        if vels is not None:
            w.agents[0].state.p_vel = np.array(vels[t], float)
        out = s.observe(w, t)
    return s, out


def polar(r, deg):
    """Point at distance r and angle deg (world frame)."""
    return (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestCone(unittest.TestCase):
    """Visibility, egocentric features and heading of the cone sensor."""

    def test_range_from_metres(self):
        """fov_range = length_m / L_metres * L_sim; default length = equal area (1.126 m -> 0.346 sim units)."""
        from dycon.config import derived
        cfg = cpu_config()
        self.assertEqual((cfg.obs.fov_deg, cfg.obs.fov_range_m), (120, None))
        geo = derived(cfg)
        self.assertAlmostEqual(geo.fov_range, math.sqrt(2 * math.pi * 0.65 ** 2 / math.radians(120)) / 6.5 * 2.0)
        self.assertAlmostEqual(derived(cpu_config(obs={'fov_range_m': 3.25})).fov_range, 1.0)

    def test_range_edge(self):
        """Just inside the cone length -> visible; just outside -> invisible."""
        _, (_, _, mask) = sense(world([(RANGE - 1e-3, 0.0), (RANGE + 1e-3, 0.0)]))
        self.assertEqual(mask[0, 1], 1.0)
        self.assertEqual(mask[0, 2], 0.0)

    def test_landmark_size(self):
        """Landmarks: the range rule adds the landmark size, as COPA's mask does."""
        w = world([], landmarks=[((RANGE + 0.05, 0.0), 0.08), ((RANGE + 0.05, 0.0), 0.02)])
        _, (_, _, mask) = sense(w)
        self.assertEqual(mask[0, 1], 1.0)
        self.assertEqual(mask[0, 2], 0.0)

    def test_aperture_edge(self):
        """+-59 deg visible, +-61 deg invisible (120 deg aperture)."""
        _, (_, _, mask) = sense(world([polar(0.3, 59), polar(0.3, -59), polar(0.3, 61), polar(0.3, -61)]))
        self.assertEqual(mask[0, 1:].tolist(), [1.0, 1.0, 0.0, 0.0])

    def test_behind(self):
        """An entity behind the agent is invisible even when very close."""
        _, (_, _, mask) = sense(world([(-0.05, 0.0), polar(0.2, 180), polar(0.2, 150)]))
        self.assertEqual(mask[0, 1:].tolist(), [0.0, 0.0, 0.0])

    def test_rotation(self):
        """R(-theta)(p_j - p_i): straight ahead is (+d, 0) whatever the heading; left is (0, +d)."""
        for heading in (0, 90, -135, 180):
            ahead, left = polar(0.3, heading), polar(0.3, heading + 50)
            _, (_, tok, mask) = sense(world([ahead, left], vel=polar(0.5, heading)))
            self.assertEqual(mask[0, 1:3].tolist(), [1.0, 1.0])
            np.testing.assert_allclose(tok[0, 1, :2], [0.3, 0.0], atol=1e-6)
            np.testing.assert_allclose(tok[0, 2, :2], polar(0.3, 50), atol=1e-6)

    def test_heading_threshold(self):
        """Heading follows the velocity above the threshold and is held at or below it."""
        target = polar(0.3, 90)
        vels = [(0.5, 0.0), (0.0, 0.04)]                      # second step: slow, pointing at the target
        s, (_, _, mask) = sense(world([target]), steps=2, vels=vels)
        self.assertAlmostEqual(s.heading[0], 0.0)
        self.assertEqual(mask[0, 1], 0.0)                     # still looking along +x: target at 90 deg unseen
        s, (_, _, mask) = sense(world([target]), steps=2, vels=[(0.5, 0.0), (0.0, 0.06)])
        self.assertAlmostEqual(s.heading[0], math.pi / 2)
        self.assertEqual(mask[0, 1], 1.0)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestConfigAndEnv(unittest.TestCase):
    """Flags, noise, communication and checkpoints."""

    def test_flags(self):
        """Default A; --obs-mode B; stubs; --fov-noise refused unless 0."""
        from dycon.config import from_cli
        self.assertEqual(from_cli([])[0].obs.mode, 'A')
        cfg = from_cli(['--obs-mode', 'B', '--p-d', '0.9', '--sigma', '0.05', '--perception-delay', '2'])[0]
        self.assertEqual((cfg.obs.mode, cfg.obs.p_d, cfg.obs.sigma_m, cfg.obs.perception_delay), ('B', 0.9, 0.05, 2))
        self.assertEqual(from_cli(['--obs_mode', 'B'])[0].obs.mode, 'B')
        with self.assertRaises(ValueError):
            from_cli(['--obs-mode', 'B', '--fov-noise', '5'])
        with self.assertRaises(ValueError):
            from_cli(['--obs-mode', 'B', '--p-d', '0'])
        with self.assertRaises(ValueError):
            from_cli(['--obs-mode', 'B', '--method', 'copa'])          # baselines: mode B not implemented

    def test_noise_always_on(self):
        """Per-episode draws of the scenario are used; fixed values replace them (sigma in metres)."""
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        sc = load_set('S5')[0]
        env = DynamicResourceEnv(cpu_config(obs={'mode': 'B'}), 0)
        env.reset(sc)
        s = env.sensing
        self.assertEqual((s.p_d, s.sigma, s.delay), (sc['modeB']['p_d'], sc['modeB']['sigma'], sc['modeB']['delay']))
        self.assertLess(s.p_d, 1.0)                                   # noise really on for this scenario
        env = DynamicResourceEnv(cpu_config(obs={'mode': 'B', 'p_d': 0.8, 'sigma_m': 0.325, 'perception_delay': 0}), 0)
        env.reset(sc)
        self.assertEqual((env.sensing.p_d, env.sensing.delay), (0.8, 0))
        self.assertAlmostEqual(env.sensing.sigma, 0.1)                # 0.325 m = 0.1 sim units
        self.assertAlmostEqual(env.sensing.range, math.sqrt(2 * math.pi * 0.65 ** 2 / math.radians(120)) / 6.5 * 2.0)

    def test_comm_independent(self):
        """The radio graph G_t and the links are the same in modes A and B (same scenario, same actions)."""
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        sc = load_set('S5')[1]
        rng = np.random.default_rng(0)
        acts = rng.integers(0, 5, (30, 6))
        envs = [DynamicResourceEnv(cpu_config(obs={'mode': m}), 0) for m in 'AB']
        obs = [e.reset(sc) for e in envs]
        for t in range(30):
            for k in ('G', 'links', 'pos', 'alive'):
                np.testing.assert_array_equal(obs[0][k], obs[1][k], err_msg='%s at step %d' % (k, t))
            obs = [e.step(acts[t, :e.n])[0] for e in envs]

    def test_old_mode_b_config(self):
        """A mode-B run saved before the cone keys existed is described as trained: range rho_o, threshold 0."""
        import yaml
        from dycon.config import derived, dump, load_run_config
        with tempfile.TemporaryDirectory() as tmp:
            dump(cpu_config(obs={'mode': 'B'}), tmp)
            path = Path(tmp) / 'effective_config.yaml'
            data = yaml.safe_load(path.read_text())
            data['obs'].pop('fov_range_m')
            data['assumptions'].pop('modeB_heading_min_speed')
            path.write_text(yaml.safe_dump(data))
            cfg = load_run_config(path)
            self.assertAlmostEqual(derived(cfg).fov_range, derived(cfg).rho_o)
            self.assertEqual(cfg.assumptions.modeB_heading_min_speed, 0.0)

    def test_checkpoint_mode(self):
        """Every save stores the mode; a mode-A checkpoint cannot be loaded in mode B (and vice versa)."""
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, check_obs_mode, dims_from_obs, saved_obs_mode
        methods = {}
        for mode in 'AB':
            cfg = cpu_config(obs={'mode': mode})
            venv = VecEnv(cfg, 1, 0, in_process=True)
            methods[mode] = build(cfg, dims_from_obs(venv.reset(), cfg), train=True)
            venv.close()
        with tempfile.TemporaryDirectory() as tmp:
            for mode in 'AB':
                (Path(tmp) / mode).mkdir()
                methods[mode].save(Path(tmp) / mode)
                self.assertEqual(json.loads((Path(tmp) / mode / 'checkpoint_meta.json').read_text())['obs_mode'], mode)
                self.assertEqual(saved_obs_mode(Path(tmp) / mode), mode)
            methods['A'].load_for_eval(Path(tmp) / 'A')
            methods['B'].load_for_eval(Path(tmp) / 'B')
            with self.assertRaisesRegex(RuntimeError, 'trained in observation mode A'):
                methods['B'].load_for_eval(Path(tmp) / 'A')
            with self.assertRaisesRegex(RuntimeError, 'trained in observation mode B'):
                methods['A'].load_for_eval(Path(tmp) / 'B')
            # Older checkpoints without the file: the effective_config.yaml of the run is used.
            old = Path(tmp) / 'run' / 'checkpoints' / 'step_000000010'
            old.mkdir(parents=True)
            (Path(tmp) / 'run' / 'effective_config.yaml').write_text('obs:\n  mode: B\n')
            self.assertEqual(saved_obs_mode(old), 'B')
            with self.assertRaises(RuntimeError):
                check_obs_mode(old, cpu_config())

    def test_render_cone(self):
        """A mode-B frame (cone + lines to the perceived entities) renders; mode A still renders."""
        from dycon.dashboard import render_frame
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        for mode in 'AB':
            env = DynamicResourceEnv(cpu_config(obs={'mode': mode}), 0)
            obs = env.reset(load_set('S5')[0])
            for _ in range(5):
                obs = env.step(np.ones(env.n, dtype=np.int64))[0]
            img = render_frame(env, obs)
            self.assertEqual(img.size[0], 700)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestModeAUnchanged(unittest.TestCase):
    """Default output bit-for-bit identical to before the change."""

    def test_golden(self):
        """SHA-256 of every Mode A observation array (3 S5 scenarios x 145 steps) matches the recorded one."""
        import modeA_golden
        stored = json.loads(modeA_golden.GOLDEN.read_text())
        now = modeA_golden.fingerprint()
        self.assertEqual(set(now) - set(stored), {'touch'})        # added 2027-01-01: a label, never an agent input
        self.assertEqual({k: now[k] for k in stored}, stored)


if __name__ == '__main__':
    unittest.main()
