"""Several invaders at once (evaluation sets S5_inv2 / S5_inv3; dycon/env/multi_invader.py)."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch  # noqa: F401  (the environment wrapper imports the COPA modules)
    HAS_TORCH = True
except ImportError:      # pragma: no cover
    HAS_TORCH = False


def env(n_invaders):
    from dycon.config import load
    from dycon.env.dynamic_env import DynamicResourceEnv
    cfg = load(None, {'device': 'cpu'})
    cfg.env.n_invaders = n_invaders
    return DynamicResourceEnv(cfg, 0)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestMultiInvader(unittest.TestCase):

    def test_sets_stored_and_reproducible(self):
        """S5_inv2 / S5_inv3 = S5 + extra start positions, reproducible, hashed in MANIFEST.json."""
        from dycon.env.scenario import SCENARIO_DIR, _encode, load_set
        from dycon.scenarios_multi_invader import SETS, derive, n_invaders_of
        base = load_set('S5')
        manifest = json.loads((SCENARIO_DIR / 'MANIFEST.json').read_text())
        for name, k in SETS.items():
            stored = load_set(name)
            self.assertEqual(n_invaders_of(stored), k)
            self.assertEqual(hashlib.sha256(_encode(derive(base, k))).hexdigest(), manifest[name]['sha256'])
            for a, b in zip(base[:20], stored[:20]):                    # S5 unchanged inside
                self.assertEqual({x: y for x, y in b.items() if x != 'extra_invaders'}, a)
                for p in b['extra_invaders']:
                    self.assertTrue(0.99 <= np.hypot(*p) <= 1.41)       # COPA's spawn circle, clipped

    def test_final_eval_accepts_the_sets(self):
        """dycon.final_eval (2026-12-02): S5_inv2 / S5_inv3 are final-evaluation sets; the invader count comes from the set."""
        from dycon import final_eval
        from dycon.env.scenario import load_set
        from dycon.scenarios_multi_invader import n_invaders_of, set_env_for
        self.assertEqual(final_eval.set_name('S5_inv3'), 'S5_inv3')
        self.assertEqual(final_eval.set_name('S5_inv2'), 'S5_inv2')
        with self.assertRaises(SystemExit):
            final_eval.set_name('S5_inv9')
        self.assertEqual([n_invaders_of(load_set(s)) for s in ('S5', 'S4', 'S3', 'S5_inv2', 'S5_inv3')], [1, 1, 1, 2, 3])
        src = Path(final_eval.__file__).read_text()
        self.assertLess(src.index('set_env_for(cfg, scenarios)'), src.index('venv = VecEnv(cfg'))   # set before the env is built
        from dycon import config as C
        cfg = C.load()
        for name, want in (('S5', (1, False)), ('S5_inv2', (2, False)), ('S5_scarce_inv3', (3, True))):
            set_env_for(cfg, load_set(name))
            self.assertEqual((cfg.env.n_invaders, cfg.env.scarce), want)

    def test_shapes_and_reward_bookkeeping(self):
        """3 invaders: entity / mask columns grow; the team reward equals the sum of the logged event rewards."""
        from dycon.env.scenario import load_set
        e = env(3)
        sets = load_set('S5_inv3')
        rng = np.random.default_rng(0)
        total = logged = 0.0
        for i in range(3):
            obs = e.reset(sets[i])
            self.assertEqual(obs['e'].shape, (10, 7))
            self.assertEqual(obs['m'].shape, (6, 16))
            self.assertTrue((obs['e'][7:, 6] == 1).all())                  # type one-hot: invader
            for _ in range(145):
                obs, r, _, info = e.step(rng.integers(0, 5, 6))
                total += r
                logged += sum(ev.get('reward', 0.0) for ev in info['events'] if ev['event'] in ('catch', 'breach', 'collect', 'deliver'))
        self.assertAlmostEqual(total, logged, places=6)

    def test_breach_and_catch_of_different_invaders_in_one_step(self):
        """Invader 2 at home (breach, -4) and invader 3 on an agent (catch, +4) in the same step: two separate events."""
        from dycon.env.scenario import load_set
        e = env(3)
        e.reset(load_set('S5_inv3')[0])
        w = e.world
        agent = w.agents[0]
        w.landmarks[7].state.p_pos = np.array([0.9, 0.9])                  # invader 1 far away
        w.landmarks[8].state.p_pos = np.array([0.0, 0.0])                  # invader 2 on home
        agent.state.p_pos = np.array([0.5, 0.5])                           # agent 0 away from home
        agent.state.p_vel = np.zeros(2)
        w.landmarks[9].state.p_pos = np.array([0.575, 0.5])                # invader 3 touching agent 0 (0.075 < 0.04 +
                                                                           # 0.03 + 0.01, no physical contact force)
        _, r, _, info = e.step(np.zeros(6, dtype=int))
        kinds = sorted(ev['event'] for ev in info['events'] if ev['event'] in ('catch', 'breach'))
        self.assertEqual(kinds, ['breach', 'catch'])
        self.assertTrue(w.landmarks[7].alive)
        self.assertFalse(w.landmarks[8].alive or w.landmarks[9].alive)
        self.assertTrue(all(r > 0 for r in e.scenario.respawn[1:]))       # each dead invader has its own timer

    def test_one_invader_unchanged(self):
        """n_invaders = 1 builds the plain DynamicScenario (COPA's single invader)."""
        from dycon.env.dynamic_env import DynamicScenario
        from dycon.env.multi_invader import MultiInvaderScenario
        e = env(1)
        self.assertIs(type(e.scenario), DynamicScenario)
        self.assertIsInstance(env(2).scenario, MultiInvaderScenario)


if __name__ == '__main__':
    unittest.main()
