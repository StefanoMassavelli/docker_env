"""Observation-range sweeps and the schedule freeze (user request 2026-11-19).

Mode A radius (--obs-radius, fraction of L, or inf):
* the flag maps onto env.rho_o_frac; inf survives the YAML round trip of a saved run;
* larger radius -> more visible entities; inf -> the agent mask equals the full alive mask (no padding);
* the frame renderer and the perception renderer work with inf; labels describe the setting.
Mode B constant area:
* default cone length = equal area with the 0.1 L disc (120/90/60/30 deg -> 1.126/1.300/1.592/2.252 m),
  computed from the formula of the brief, --cone-range overrides it.
Schedules (--freeze-schedules-at S):
* epsilon and T_r equal those of an S-step run up to S and stay constant afterwards; the L_div / L_cap
  warm-up follows the total steps (user 2026-11-21).
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    from dycon_test_utils import cpu_config


def area_range(fov_deg, L=6.5):
    """Brief: A = pi (0.1 L)^2, range = sqrt(2 A / theta)."""
    return math.sqrt(2 * math.pi * (0.1 * L) ** 2 / math.radians(fov_deg))


@unittest.skipUnless(HAS_TORCH, 'container only (same environment as the other DyCon tests)')
class TestRadius(unittest.TestCase):
    """Mode A observation radius."""

    def test_flag_and_round_trip(self):
        """--obs-radius inf -> rho_o_frac = inf, kept through effective_config.yaml; any method accepts it."""
        from dycon.config import dump, from_cli, load_run_config
        for method in ('dycon', 'copa', 'aqmix', 'aqmix_full'):
            self.assertEqual(from_cli(['--obs-radius', '0.5', '--method', method])[0].env.rho_o_frac, 0.5)
        cfg = from_cli(['--obs-radius', 'inf'])[0]
        self.assertTrue(math.isinf(cfg.env.rho_o_frac))
        with tempfile.TemporaryDirectory() as tmp:
            dump(cfg, tmp)
            self.assertTrue(math.isinf(load_run_config(Path(tmp) / 'effective_config.yaml').env.rho_o_frac))
            self.assertIn('no masking', (Path(tmp) / 'assumptions.txt').read_text())
        self.assertEqual(from_cli([])[0].env.rho_o_frac, 0.1)           # default unchanged

    def test_mask_grows_with_radius(self):
        """Visible entities increase with the radius; inf shows every alive entity (m == ms, same shape)."""
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        sc = load_set('S5')[0]
        counts = []
        for rho in (0.1, 0.25, 0.5, 1.0, float('inf')):
            env = DynamicResourceEnv(cpu_config(env={'rho_o_frac': rho}), 0)
            obs = env.reset(sc)
            counts.append(int(obs['m'].sum()))
            if math.isinf(rho):
                np.testing.assert_array_equal(obs['m'], obs['ms'])
                self.assertEqual(obs['m'].shape, (env.n, env.n + 8))
        self.assertEqual(counts, sorted(counts))
        self.assertLess(counts[0], counts[-1])

    def test_render_inf(self):
        """Frame (top-bar label, no circle) and perception panel render with an infinite radius."""
        from dycon.dashboard import render_frame
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        from dycon.render_perception import draw_panel
        env = DynamicResourceEnv(cpu_config(env={'rho_o_frac': float('inf')}), 0)
        obs = env.reset(load_set('S5')[0])
        self.assertEqual(np.asarray(render_frame(env, obs)).ndim, 3)
        self.assertIsNotNone(draw_panel(env, obs, 0, 'A', 'inf'))

    def test_labels(self):
        """Sensing labels for configs and for plain saved dicts (old runs included)."""
        from dycon.config import sensing_label
        self.assertEqual(sensing_label(cpu_config()), 'A rho=0.1L (0.65 m)')
        self.assertEqual(sensing_label(cpu_config(env={'rho_o_frac': float('inf')})), 'A rho=inf (no masking)')
        self.assertEqual(sensing_label(cpu_config(obs={'mode': 'B', 'ego': True, 'fov_deg': 90})),
                         'B+ego 90deg x 1.30 m (equal area)')
        self.assertEqual(sensing_label({'obs': {'mode': 'B', 'fov_deg': 120, 'fov_range_m': 2}}), 'B 120deg x 2.00 m')
        self.assertEqual(sensing_label({'obs': {'mode': 'B', 'fov_deg': 120}}), 'B 120deg x 0.65 m')   # pre-cone run
        self.assertEqual(sensing_label({}), 'A rho=0.1L (0.65 m)')


@unittest.skipUnless(HAS_TORCH, 'container only (same environment as the other DyCon tests)')
class TestConeArea(unittest.TestCase):
    """Mode B constant sensed area."""

    def test_equal_area_lengths(self):
        """Computed lengths follow the brief's formula and the documented values; --cone-range overrides."""
        from dycon.config import cone_range_m, derived, from_cli
        for fov, expected in ((120, 1.126), (90, 1.300), (60, 1.592), (30, 2.252)):
            cfg = from_cli(['--obs-mode', 'B', '--ego', '--fov-deg', str(fov)])[0]
            self.assertAlmostEqual(cone_range_m(cfg), area_range(fov), places=9)
            self.assertAlmostEqual(cone_range_m(cfg), expected, places=3)
            self.assertAlmostEqual(derived(cfg).fov_range, area_range(fov) / 6.5 * 2.0, places=9)
            sector = math.radians(fov) / 2 * cone_range_m(cfg) ** 2
            self.assertAlmostEqual(sector, math.pi * 0.65 ** 2, places=9)          # 1.327 m^2
        self.assertEqual(cone_range_m(from_cli(['--obs-mode', 'B', '--fov-deg', '30', '--cone-range', '1.5'])[0]), 1.5)
        self.assertEqual(cone_range_m(from_cli(['--obs-mode', 'B', '--fov-range-m', '2'])[0]), 2.0)

    def test_env_uses_cone(self):
        """The sensor of a 30 deg run gets the long cone."""
        from dycon.env.dynamic_env import DynamicResourceEnv
        env = DynamicResourceEnv(cpu_config(obs={'mode': 'B', 'ego': True, 'fov_deg': 30}), 0)
        self.assertAlmostEqual(env.sensing.range, area_range(30) / 6.5 * 2.0, places=9)
        self.assertAlmostEqual(env.sensing.fov, math.radians(30))


@unittest.skipUnless(HAS_TORCH, 'container only (same environment as the other DyCon tests)')
class TestFreeze(unittest.TestCase):
    """--freeze-schedules-at."""

    def test_schedules(self):
        """Up to S: identical to an S-step run; after S: final values."""
        from dycon.config import anneal_T_r, epsilon_at, schedule_iters, warmup_factor
        S, total, n_envs = 580000, 1160000, 8
        frozen = cpu_config(training={'total_steps': total, 'freeze_schedules_at': S}, loss={'div_warmup_frac': 0.25})
        short = cpu_config(training={'total_steps': S}, loss={'div_warmup_frac': 0.25})
        n = schedule_iters(short, n_envs)
        self.assertEqual(schedule_iters(frozen, n_envs), n)
        for it in range(0, n + 1):
            self.assertEqual(epsilon_at(frozen, it, n_envs), epsilon_at(short, it, n_envs))
        self.assertAlmostEqual(epsilon_at(frozen, n, n_envs), frozen.training.eps_end, places=15)
        for it in (n + 1, n + 100, 2 * n):
            self.assertEqual(epsilon_at(frozen, it, n_envs), frozen.training.eps_end)
        for step in range(0, S + 1, 1160):
            self.assertEqual(anneal_T_r(frozen, step), anneal_T_r(short, step))
            # The L_div / L_cap warm-up follows the TOTAL steps (user 2026-11-21), not the freeze point.
            self.assertEqual(warmup_factor(frozen, step), min(1.0, step / (0.25 * total)))
        self.assertAlmostEqual(anneal_T_r(frozen, S + 300000), frozen.consensus.T_r_end, places=12)
        self.assertEqual(anneal_T_r(frozen, S + 1), anneal_T_r(frozen, total))          # constant after S
        # Without the flag the schedules end at total_steps, as before.
        plain = cpu_config(training={'total_steps': total})
        self.assertGreater(anneal_T_r(plain, S), plain.consensus.T_r_end)

    def test_epsilon_formula_unchanged(self):
        """epsilon_at reproduces the former inline formula exactly (no freeze)."""
        from dycon.config import epsilon_at
        cfg = cpu_config(training={'total_steps': 5000000})
        n_iters = max(1, 5000000 // 145 // 8)
        delta = -np.log(cfg.training.eps_end) / n_iters
        for it in (0, 1, 7, 100, 2000, n_iters - 1, n_iters + 5):
            old = min(cfg.training.eps_start, max(cfg.training.eps_end, float(np.exp(-it * delta))))
            self.assertEqual(epsilon_at(cfg, it, 8), old)

    def test_flags(self):
        """New training flags parse (hyphen and underscore forms)."""
        from dycon.config import from_cli
        cfg = from_cli(['--total-steps', '10000000', '--freeze-schedules-at', '5000000', '--eval-every', '250000',
                        '--checkpoint-every', '500000'])[0]
        self.assertEqual((cfg.training.total_steps, cfg.training.freeze_schedules_at, cfg.training.eval_every,
                          cfg.training.checkpoint_every), (10000000, 5000000, 250000, 500000))
        self.assertEqual(from_cli(['--total_steps', '7'])[0].training.total_steps, 7)
        with self.assertRaises(ValueError):
            from_cli(['--eval-every', '0'])


if __name__ == '__main__':
    unittest.main()
