"""Tests of the strategy matrix (task 3, dycon/strategy.py + dashboard /strategy).

* the replay leaves every global RNG stream and the weights unchanged;
* npz content: shapes, NaN for absent agents / unknown rows, disagreement, role names;
* the dashboard API lists and serves recordings of the current launch only;
* --strategy_matrix maps to the config (default off);
* the stored scene (agent / landmark positions, links, mode-B headings and cone) matches the environment;
  old recordings without it still load; Export GIF writes one frame per step; the page has the Auto
  step option, the animation canvas and the export button.
"""
import math
import json
import random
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
    from dycon_test_utils import cpu_config


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestStrategy(unittest.TestCase):
    """Recording and serving."""

    def method(self, cfg):
        """A freshly built DyCon method (random weights)."""
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        venv = VecEnv(cfg, 1, 0, in_process=True)
        m = build(cfg, dims_from_obs(venv.reset(), cfg))
        venv.close()
        return m

    def test_flag_default_off(self):
        """Default off; --strategy_matrix turns it on."""
        from dycon.config import from_cli
        self.assertFalse(cpu_config().strategy_matrix)
        self.assertTrue(from_cli(['--strategy_matrix'])[0].strategy_matrix)

    def test_record_isolated_and_content(self):
        """RNG streams and weights untouched; arrays well formed."""
        from dycon.env.scenario import load_set
        from dycon.strategy import record_checkpoint
        cfg = cpu_config(env={'max_steps': 12})
        m = self.method(cfg)
        weights = {k: v.clone() for k, v in m.agent.state_dict().items()}
        random.seed(5); np.random.seed(5); torch.manual_seed(5)
        expect = (random.random(), np.random.rand(), torch.rand(1).item())
        random.seed(5); np.random.seed(5); torch.manual_seed(5)
        with tempfile.TemporaryDirectory() as tmp:
            path = record_checkpoint(m, cfg, tmp, 100000, ['collect', 'defend', 'deliver'])
            self.assertEqual((random.random(), np.random.rand(), torch.rand(1).item()), expect)
            for k, v in m.agent.state_dict().items():
                self.assertTrue(torch.equal(v, weights[k]), k)
            with np.load(path) as z:
                N = cfg.env.n_slots
                self.assertEqual(z['P_own'].shape, (12, N, N, 3))
                self.assertEqual(z['alive'].shape, (12, N))
                self.assertEqual(int(z['step']), 100000)
                self.assertEqual(list(z['role_names']), ['collect', 'defend', 'deliver'])
                sc = load_set('val35')[0]
                absent = [i for i in range(N) if not z['alive'][0, i]]
                self.assertEqual(len(absent), N - sc['start_n'])
                for i in absent:
                    self.assertTrue(np.isnan(z['P_own'][:, i]).all())          # absent agent: no copy
                    self.assertTrue(np.isnan(z['P_own'][:, :, i]).all())       # nobody holds its row
                live = [i for i in range(N) if z['alive'][0, i]]
                own = z['P_own'][0, live, live]                                   # own rows always held
                np.testing.assert_allclose(own.sum(-1), 1.0, atol=1e-5)
                self.assertEqual(z['events'].shape, (0, 3))
            # A second recording of the same weights is identical (deterministic replay).
            path2 = record_checkpoint(m, cfg, tmp, 200000)
            with np.load(path) as a, np.load(path2) as b:
                np.testing.assert_array_equal(a['P_own'], b['P_own'])

    def test_dashboard_api(self):
        """Index lists the recorded steps; data is JSON with null for NaN; unknown run / step -> None."""
        from dycon.config import dump
        from dycon.dashboard import api_strategy, api_strategy_index
        from dycon.strategy import record_checkpoint
        cfg = cpu_config(env={'max_steps': 6})
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'dycon' / 'seed1001'
            dump(cfg, run)
            record_checkpoint(self.method(cfg), cfg, run, 100000)
            idx = api_strategy_index('T', tmp)
            self.assertEqual(idx['runs'], [dict(id='dycon/seed1001', steps=[100000])])
            data = api_strategy(tmp, 'dycon/seed1001', '100000')
            json.dumps(data)
            self.assertEqual(len(data['P_own']), 6)
            N = cfg.env.n_slots
            self.assertEqual(data['P_own'][0][N - 1], [[None] * 3] * N)          # absent agent's copy -> all null
            self.assertEqual(len(data['role_letters']), len(data['role_names']))
            self.assertIsNone(api_strategy(tmp, 'dycon/seed1001', '5'))
            self.assertIsNone(api_strategy(tmp, '../x', '100000'))

    def test_role_letters(self):
        """c / D / r follow the names (order respected, low-purity names too); unknown -> latent index."""
        from dycon.strategy import role_letters
        self.assertEqual(role_letters(['defend', 'deliver', 'collect']), ['D', 'r', 'c'])
        self.assertEqual(role_letters(['role 0 (~collect)', 'deliver', 'role 2']), ['c', 'r', '2'])

    def test_page_has_letter_matrix(self):
        """The page draws one letter matrix (no per-copy heatmaps) and the team row."""
        from dycon.dashboard import STRATEGY_PAGE
        self.assertIn('id="letters"', STRATEGY_PAGE)
        self.assertNotIn('hm-copy', STRATEGY_PAGE)
        self.assertIn("'team'", STRATEGY_PAGE)


    def test_scene_matches_env(self):
        """Stored scene = the environment of the same greedy replay; mode B adds heading and cone."""
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        from dycon.strategy import record_checkpoint
        for mode in ('A', 'B'):
            cfg = cpu_config(env={'max_steps': 10}, obs={'mode': mode})
            m = self.method(cfg)
            with tempfile.TemporaryDirectory() as tmp:
                path = record_checkpoint(m, cfg, tmp, 100000)
                with np.load(path) as z:
                    N, L = cfg.env.n_slots, 8
                    self.assertEqual(z['agent_pos'].shape, (10, N, 2))
                    self.assertEqual((z['lm_pos'].shape, z['links'].shape), ((10, L, 2), (10, N, N)))
                    self.assertEqual(str(z['obs_mode']), mode)
                    sc = load_set(cfg.evaluation.val_set)[int(cfg.assumptions.strategy_scenario)]
                    env = DynamicResourceEnv(cfg)
                    env.reset(sc)
                    np.testing.assert_allclose(z['agent_pos'][0], [a.state.p_pos for a in env.world.agents], atol=1e-6)
                    np.testing.assert_allclose(z['lm_pos'][0], [lm.state.p_pos for lm in env.world.landmarks], atol=1e-6)
                    self.assertEqual(z['lm_type'][0, 0], 0)                         # home
                    self.assertEqual('heading' in z.files, mode == 'B')
                    if mode == 'B':
                        self.assertAlmostEqual(float(z['fov_range']), math.sqrt(2 * math.pi * 0.65 ** 2 / math.radians(120)) / 6.5 * 2, places=5)

    def test_api_anim_and_gif(self):
        """API returns the scene; an old recording (no scene) loads with anim None; GIF has T frames."""
        from PIL import Image
        from dycon.config import dump
        from dycon.dashboard import api_strategy, api_strategy_gif
        from dycon.strategy import record_checkpoint
        cfg = cpu_config(env={'max_steps': 7}, obs={'mode': 'B'})
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'dycon' / 'seed1001'
            dump(cfg, run)
            path = record_checkpoint(self.method(cfg), cfg, run, 100000)
            data = api_strategy(tmp, 'dycon/seed1001', '100000')
            json.dumps(data)
            self.assertEqual(len(data['anim']['agent_pos']), 7)
            self.assertEqual(len(data['anim']['heading']), 7)
            gif = api_strategy_gif(tmp, 'dycon/seed1001', '100000')
            self.assertTrue(gif.exists())
            self.assertEqual(gif.parent, Path(tmp) / 'dashboard')
            with Image.open(gif) as im:
                self.assertEqual(im.n_frames, 7)
            self.assertIsNone(api_strategy_gif(tmp, 'dycon/seed1001', '5'))
            # A recording made before the scene existed: matrix still served, no animation, export refused.
            with np.load(path) as z:
                old = {k: z[k] for k in ('step', 'scenario_id', 'role_names', 'P_own', 'D', 'alive', 'events')}
            np.savez_compressed(path, **old)
            self.assertIsNone(api_strategy(tmp, 'dycon/seed1001', '100000')['anim'])
            with self.assertRaises(ValueError):
                api_strategy_gif(tmp, 'dycon/seed1001', '100000')

    def test_page_animation_controls(self):
        """Auto step option first and selected, animation canvas, export button, manual slider kept."""
        from dycon.dashboard import STRATEGY_PAGE
        self.assertIn('<option value="auto" selected>Auto', STRATEGY_PAGE)
        self.assertLess(STRATEGY_PAGE.index('value="auto"'), STRATEGY_PAGE.index('value="manual"'))
        for marker in ('id="anim"', 'id="export"', 'id="t"', 'id="play"', 'id="speed"', '/api/strategy_gif'):
            self.assertIn(marker, STRATEGY_PAGE)

if __name__ == '__main__':
    unittest.main()
