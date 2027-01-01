"""Tests of ``--ego`` (mode-B perception expressed in the common global frame) and the heading flip rate.

* with zero noise, the global position of a detected entity equals the true one for several headings;
* an entity outside the cone is still invisible with --ego (the detection is unchanged);
* two agents seeing the same entity give the same global coordinates;
* the own input gains [p_i / L, cos theta, sin theta, p_home / L] (18 values);
* the pose-noise stubs move only the converted positions, never the detections;
* --ego in mode A changes nothing (notice, effective ego false, Mode A golden);
* mode B WITHOUT --ego is bit-for-bit the recorded mode-B output;
* the observation configuration (mode, ego, fov_deg, fov_range_m) is stored with every checkpoint and a
  different one is refused;
* heading flip rate on a hand-built heading sequence; --fov-deg / --fov-range-m parse.
"""
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    from dycon_test_utils import cpu_config

RANGE = 0.6
L = 2.0
HOME = (0.0, 0.0)


def make_world(agents, landmarks=()):
    """``agents`` = list of (pos, vel); landmark 0 is the home at HOME, then ``landmarks`` (pos, size)."""
    ag = [SimpleNamespace(i=k, alive=True, hold=0, at=-1,
                          state=SimpleNamespace(p_pos=np.array(p, float), p_vel=np.array(v, float)))
          for k, (p, v) in enumerate(agents)]
    lms = [SimpleNamespace(alive=True, type=0, size=0.05, state=SimpleNamespace(p_pos=np.array(HOME, float)))]
    lms += [SimpleNamespace(alive=True, type=1, size=s, state=SimpleNamespace(p_pos=np.array(p, float)))
            for p, s in landmarks]
    return SimpleNamespace(agents=ag, landmarks=lms)


def sensor(w, ego=True, pose_sigma=0.0, heading_sigma=0.0, sigma=0.0):
    """Mode-B sensor on ``w`` (p_d 1, no delay)."""
    from dycon.env.sensing import OnboardSensing
    s = OnboardSensing(RANGE, math.radians(120), 5, len(w.agents), len(w.landmarks), 0.05, ego=ego, L=L,
                       pose_sigma=pose_sigma, heading_sigma=heading_sigma)
    s.reset(1.0, sigma, 0, 7)
    return s


def polar(r, deg, origin=(0.0, 0.0)):
    """Point at distance r, angle deg from ``origin``."""
    return (origin[0] + r * math.cos(math.radians(deg)), origin[1] + r * math.sin(math.radians(deg)))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestEgoSensor(unittest.TestCase):
    """Conversion to the global frame."""

    def test_global_equals_true(self):
        """Zero noise: token position * L == true position of the entity, for several headings and poses."""
        for heading in (0, 60, 135, -90, 180):
            me = (0.3, -0.2)
            target = polar(0.4, heading + 25, me)
            w = make_world([(me, polar(0.5, heading)), (target, (0, 0))])
            _, tok, mask = sensor(w).observe(w, 0)
            self.assertEqual(mask[0, 1], 1.0, heading)
            np.testing.assert_allclose(tok[0, 1, :2] * L, target, atol=1e-6, err_msg=str(heading))

    def test_outside_cone_invisible(self):
        """Detection is unchanged with --ego: behind / beyond range / outside the aperture stay invisible."""
        w = make_world([((0, 0), (0.5, 0)), ((-0.2, 0), (0, 0)), ((RANGE + 0.01, 0), (0, 0)),
                        (polar(0.3, 65), (0, 0)), (polar(0.3, 55), (0, 0))])
        for ego in (False, True):
            _, _, mask = sensor(w, ego=ego).observe(w, 0)
            self.assertEqual(mask[0, 1:5].tolist(), [0.0, 0.0, 0.0, 1.0], ego)     # agent columns

    def test_two_agents_agree(self):
        """Two agents with different poses see the same landmark at the same global coordinates."""
        lm = (0.1, 0.4)
        a, b = (-0.2, 0.1), (0.35, 0.2)
        va = polar(0.5, math.degrees(math.atan2(lm[1] - a[1], lm[0] - a[0])) + 10)
        vb = polar(0.5, math.degrees(math.atan2(lm[1] - b[1], lm[0] - b[0])) - 20)
        w = make_world([(a, va), (b, vb)], landmarks=[(lm, 0.05)])
        _, tok, mask = sensor(w).observe(w, 0)
        k = len(w.agents) + 1                         # token column of the landmark
        self.assertEqual((mask[0, k], mask[1, k]), (1.0, 1.0))
        np.testing.assert_allclose(tok[0, k, :2], tok[1, k, :2], atol=1e-6)
        np.testing.assert_allclose(tok[0, k, :2] * L, lm, atol=1e-6)
        # Without --ego the two egocentric vectors differ (sanity).
        _, tok_e, _ = sensor(w, ego=False).observe(w, 0)
        self.assertGreater(np.abs(tok_e[0, k, :2] - tok_e[1, k, :2]).max(), 0.05)

    def test_own_input(self):
        """ob_self (18) = the 12 egocentric values + [p_i / L, cos, sin, p_home / L]."""
        from dycon.env.sensing import SELF_DIM, SELF_DIM_EGO
        me = (0.4, -0.3)
        w = make_world([(me, polar(0.5, 30))])
        ob_self, _, _ = sensor(w).observe(w, 0)
        self.assertEqual(ob_self.shape[1], SELF_DIM_EGO)
        np.testing.assert_allclose(ob_self[0, SELF_DIM:], [me[0] / L, me[1] / L, math.cos(math.radians(30)),
                                                           math.sin(math.radians(30)), HOME[0] / L, HOME[1] / L],
                                   atol=1e-6)
        plain, _, _ = sensor(w, ego=False).observe(w, 0)
        np.testing.assert_allclose(ob_self[0, :SELF_DIM], plain[0], atol=1e-7)

    def test_pose_noise_stub(self):
        """Pose noise moves the converted position only; the detections (mask) stay identical."""
        me, target = (0.0, 0.0), (0.3, 0.05)
        w = make_world([(me, (0.5, 0)), (target, (0, 0))])
        _, tok0, m0 = sensor(w).observe(w, 0)
        _, tok1, m1 = sensor(w, pose_sigma=0.05, heading_sigma=0.1).observe(w, 0)
        np.testing.assert_array_equal(m0, m1)
        self.assertGreater(np.abs(tok0[0, 1, :2] - tok1[0, 1, :2]).max(), 1e-4)
        np.testing.assert_array_equal(tok0[0, 1, 2:], tok1[0, 1, 2:])

    def test_heading_flip(self):
        """1 when the heading turns by more than 90 deg between steps, 0 otherwise, -1 not applicable."""
        w = make_world([((0, 0), (0.5, 0))])
        s = sensor(w)
        flips = []
        for v in [(0.5, 0), (0.0, 0.5), (-0.5, 0.0), (-0.5, 0.0), (0.5, 0.01), (0.01, 0.0)]:
            w.agents[0].state.p_vel = np.array(v, float)
            s.observe(w, len(flips))
            flips.append(int(s.last_flip[0]))
        # 0 deg (first: n/a), 90 (not > 90), 180 -> 90 (no), 180 (no), ~0 (flip), slow: held (no)
        self.assertEqual(flips, [-1, 0, 0, 0, 1, 0])


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestEgoConfig(unittest.TestCase):
    """Flags, mode A, goldens, checkpoints."""

    def test_flags(self):
        """--ego, --fov-deg, --fov-range-m, --pose-sigma, --heading-sigma reach the config."""
        from dycon.config import derived, from_cli
        cfg = from_cli(['--obs-mode', 'B', '--ego', '--fov-deg', '360', '--fov-range-m', '0.65',
                        '--pose-sigma', '0.02', '--heading-sigma', '3'])[0]
        self.assertEqual((cfg.obs.ego, cfg.obs.fov_deg, cfg.obs.fov_range_m), (True, 360, 0.65))
        self.assertEqual((cfg.obs.pose_sigma_m, cfg.obs.heading_sigma_deg), (0.02, 3))
        self.assertAlmostEqual(derived(cfg).fov_range, 0.65 / 6.5 * 2)
        self.assertFalse(from_cli(['--obs-mode', 'B'])[0].obs.ego)
        self.assertIsNone(from_cli([])[0].obs.fov_range_m)                  # null = equal area (1.126 m at 120 deg)

    def test_mode_a_ignores_ego(self):
        """--ego in mode A: one notice, effective ego false, observations bit-for-bit the Mode A golden."""
        import modeA_golden
        from dycon.config import from_cli
        buf = io.StringIO()
        with redirect_stdout(buf):
            cfg = from_cli(['--ego'])[0]
        self.assertIn('--ego has no effect in observation mode A', buf.getvalue())
        self.assertFalse(cfg.obs.ego)
        stored = json.loads(modeA_golden.GOLDEN.read_text())
        self.assertEqual(modeA_golden.fingerprint(mode='A', overrides={'obs': {'ego': True}}, keys=set(stored)),
                         stored)

    def test_mode_b_without_ego_unchanged(self):
        """Mode B without --ego: every observation array recorded before --ego existed is bit-for-bit equal."""
        import modeA_golden
        stored = json.loads(modeA_golden.GOLDEN_B.read_text())
        self.assertEqual(modeA_golden.fingerprint(mode='B', overrides=modeA_golden.MODE_B_GOLDEN_OBS, keys=set(stored)),
                         stored)

    def test_env_ego(self):
        """In the environment, --ego tokens of perceived landmarks equal their true positions / L when noise is 0."""
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        env = DynamicResourceEnv(cpu_config(obs={'mode': 'B', 'ego': True, 'p_d': 1.0, 'sigma_m': 0.0,
                                                 'perception_delay': 0}), 0)
        obs = env.reset(load_set('S5')[0])
        rng = np.random.default_rng(0)
        checked = 0
        for _ in range(40):
            obs = env.step(rng.integers(0, 5, env.n))[0]
            lm = np.array([l.state.p_pos for l in env.world.landmarks])
            for i in range(env.n):
                for k in np.flatnonzero(obs['ob_mask'][i, env.n:] > 0):
                    if obs['ob_tok'][i, env.n + k, -1] == 0 and env.world.landmarks[k].alive:   # fresh detection
                        np.testing.assert_allclose(obs['ob_tok'][i, env.n + k, :2] * 2.0, lm[k], atol=1e-5)
                        checked += 1
        self.assertGreater(checked, 5)
        self.assertEqual(obs['ob_self'].shape[-1], 18)
        self.assertIn('heading_flip', obs)

    def test_checkpoint_config(self):
        """Saved observation configuration; any difference in mode / ego / fov_deg / fov_range_m is refused."""
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs, saved_obs_config
        def method(**obs):
            cfg = cpu_config(obs=dict(dict(mode='B'), **obs))
            venv = VecEnv(cfg, 1, 0, in_process=True)
            m = build(cfg, dims_from_obs(venv.reset(), cfg), train=True)
            venv.close()
            return m
        ego = method(ego=True)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / 'ck'
            ck.mkdir()
            ego.save(ck)
            self.assertEqual(saved_obs_config(ck), dict(obs_mode='B', ego=True, fov_deg=120.0,
                                                        fov_range_m=math.sqrt(2 * math.pi * 0.65 ** 2 / math.radians(120))))
            ego.load_for_eval(ck)
            for other, field in ((dict(ego=False), 'ego'), (dict(ego=True, fov_deg=360), 'fov_deg'),
                                 (dict(ego=True, fov_range_m=1.5), 'fov_range_m')):
                with self.assertRaisesRegex(RuntimeError, field):
                    method(**other).load_for_eval(ck)


if __name__ == '__main__':
    unittest.main()
