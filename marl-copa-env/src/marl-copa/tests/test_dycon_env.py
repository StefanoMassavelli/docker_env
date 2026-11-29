"""Environment and scenario-set tests for DyCon.

Environment
* the reward is COPA's own ``mpe84`` reward (inherited, not rewritten);
* replaying the same stored scenario with the same actions gives an identical
  trajectory (hash) - needed for paired comparisons;
* the event log reproduces the environment return with the brief's weights
  and can be re-weighted offline;
* composition events are applied exactly at the scheduled steps;
* the channel drops messages only on graph edges, and only with p > 0.

Scenario sets
* sizes 200 / 1000; files match MANIFEST.json and tampering is detected;
* no stored seed collides with a training or rollout-worker seed;
* every stored scenario is reproducible from its generation seed.
"""
import hashlib
import json
import shutil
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


def rollout(env, scenario, seed=0):
    """Run one episode with seeded random actions; return (trajectory hash, return, env)."""
    rng = np.random.default_rng(seed)
    obs = env.reset(scenario)
    h = hashlib.sha256()
    total = 0.0
    for _ in range(env.max_steps):
        a = rng.integers(0, 5, obs['alive'].shape) * obs['alive'].astype(np.int64)
        obs, r, done, _ = env.step(a)
        total += r
        for k in ('o', 'e', 'c', 'm', 'ms', 'links'):
            h.update(np.ascontiguousarray(obs[k]).tobytes())
    return h.hexdigest(), total, env


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestDynamicEnv(unittest.TestCase):
    """Environment behaviour on stored scenarios."""

    @classmethod
    def setUpClass(cls):
        """One env per observation mode; a few stored scenarios."""
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        cls.cfg = cpu_config()
        cls.env = DynamicResourceEnv(cls.cfg)
        cls.dvar = load_set('Dvar')[:3]
        cls.d35 = load_set('D3to5')[:3]

    def test_reward_is_inherited_from_copa(self):
        """DynamicScenario does not override COPA's reward()."""
        from dycon.env.dynamic_env import DynamicScenario
        from environment.mpe84 import Scenario
        self.assertIs(DynamicScenario.reward, Scenario.reward)

    def test_same_scenario_same_trajectory(self):
        """Two replays of one scenario with the same actions are identical."""
        for sc in self.dvar:
            h1, r1, _ = rollout(self.env, sc)
            h2, r2, _ = rollout(self.env, sc)
            self.assertEqual(h1, h2)
            self.assertEqual(r1, r2)

    def test_event_log_reproduces_and_reweights_return(self):
        """recompute_reward(log) == env return; other weights recombine the same events."""
        from dycon.metrics import recompute_reward
        for sc in self.dvar + self.d35:
            _, ret, env = rollout(self.env, sc, seed=1)
            log = env.event_log()
            self.assertAlmostEqual(recompute_reward(log), ret, places=6)
            counts = {k: sum(e['event'] == k for e in log) for k in ('deliver', 'catch', 'breach')}
            csum = sum(e['c'] for e in log if e['event'] == 'collect')
            w = {'collect': 5.0, 'deliver': 2.0, 'catch': 1.0, 'breach': -1.0}
            expect = 5 * csum + 2 * counts['deliver'] + counts['catch'] - counts['breach']
            self.assertAlmostEqual(recompute_reward(log, w), expect, places=6)

    def test_composition_events_at_scheduled_steps(self):
        """The number of active agents changes exactly at the scheduled steps."""
        for sc in self.dvar + self.d35:
            obs = self.env.reset(sc)
            n = int(obs['alive'].sum())
            self.assertEqual(n, sc['start_n'])
            schedule = {e['step']: e for e in sc['events']}
            for t in range(1, self.env.max_steps + 1):
                obs, _, _, info = self.env.step(np.zeros(self.env.n, dtype=np.int64))
                if t in schedule:
                    ev = schedule[t]
                    n += 1 if ev['kind'] == 'join' else -1
                    self.assertEqual(obs['alive'][ev['slot']], 1.0 if ev['kind'] == 'join' else 0.0)
                    self.assertEqual(int(obs['since_event']), 0)
                    if ev['kind'] == 'join':
                        np.testing.assert_allclose(obs['c'][ev['slot']], ev['chars'], atol=1e-6)
                self.assertEqual(int(obs['alive'].sum()), n, 'step %d' % t)

    def test_links_subset_of_graph_and_lossless_channel(self):
        """links <= G always; with p = 0 every round delivers every edge."""
        sc = json.loads(json.dumps(self.dvar[0]))
        sc['channel']['p_loss'] = 0.0
        obs = self.env.reset(sc)
        for _ in range(20):
            self.assertTrue(np.all(obs['links'] <= obs['G'][None]))
            np.testing.assert_array_equal(obs['links'], np.repeat(obs['G'][None], obs['links'].shape[0], 0))
            obs, _, _, _ = self.env.step(np.zeros(self.env.n, dtype=np.int64))
        sc['channel']['p_loss'] = 0.3
        obs = self.env.reset(sc)
        dropped = 0
        for _ in range(50):
            self.assertTrue(np.all(obs['links'] <= obs['G'][None]))
            dropped += (obs['G'][None] - obs['links']).sum()
            obs, _, _, _ = self.env.step(np.zeros(self.env.n, dtype=np.int64))
        self.assertGreater(dropped, 0)

    def test_training_episodes_have_a_fixed_team_of_3_to_5(self):
        """User choice: every training episode has a fixed team, its size drawn from 3, 4, 5."""
        from dycon.env.scenario import load_set, sample_scenario
        rng = np.random.default_rng(0)
        sizes = set()
        for i in range(300):
            sc = sample_scenario(rng, self.cfg, self.cfg.train_scenarios, i, 'train')
            self.assertEqual(sc['events'], [])
            sizes.add(sc['start_n'])
        self.assertEqual(sizes, {3, 4, 5})
        # Val used for checkpoint selection follows the same distribution.
        self.assertEqual(self.cfg.evaluation.val_set, 'val35')
        val = load_set('val35')
        self.assertTrue(all(sc['events'] == [] and 3 <= sc['start_n'] <= 5 for sc in val))
        self.assertEqual({sc['start_n'] for sc in val}, {3, 4, 5})

    def test_more_than_six_slots(self):
        """The world grows beyond COPA's 6 slots (dashboard 'large' view) and still reproduces its return."""
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import sample_scenario
        cfg8 = cpu_config(env={'n_slots': 8})
        env = DynamicResourceEnv(cfg8)
        sc = sample_scenario(np.random.default_rng(3), cfg8, cfg8.dashboard.views.large, 0, 'large')
        obs = env.reset(sc)
        self.assertEqual(obs['o'].shape, (8, 14))
        self.assertEqual(obs['m'].shape, (8, 16))
        self.assertEqual(int(obs['alive'].sum()), sc['start_n'])
        self.assertGreaterEqual(sc['start_n'], 6)
        _, ret, env = rollout(env, sc, seed=2)
        from dycon.metrics import recompute_reward
        self.assertAlmostEqual(recompute_reward(env.event_log()), ret, places=6)

    def test_geometry_matches_brief(self):
        """rho_o = 0.1 L and r_c = 0.4 L in simulator units (L_sim flagged)."""
        from dycon.config import derived
        geo = derived(self.cfg)
        self.assertAlmostEqual(geo.rho_o, 0.1 * geo.L)
        self.assertAlmostEqual(geo.r_c, 0.4 * geo.L)
        self.assertAlmostEqual(self.env.world.observable_range, geo.rho_o)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestScenarioSets(unittest.TestCase):
    """Stored scenario sets."""

    def setUp(self):
        """Default configuration."""
        self.cfg = cpu_config()

    def test_sizes_and_hashes(self):
        """Every configured set loads (hash verified) with the configured size (200 / 1000)."""
        from dycon.env.scenario import load_set
        expected = {'val': 200, 'val35': 200, 'S3': 1000, 'S4': 1000, 'S5': 1000, 'D3to5': 1000, 'D5to3': 1000,
                    'Dvar': 1000, 'D3to5_slow': 1000, 'D5to3_slow': 1000, 'Dvar_slow': 1000}
        for name, spec in self.cfg.scenario_sets.items():
            self.assertEqual(spec.size, expected[name])
            self.assertEqual(len(load_set(name)), expected[name])

    def test_tampering_detected(self):
        """A modified file no longer matches MANIFEST.json."""
        from dycon.env.scenario import SCENARIO_DIR, load_set
        with tempfile.TemporaryDirectory() as tmp:
            for f in ('val.json', 'MANIFEST.json'):
                shutil.copy2(SCENARIO_DIR / f, Path(tmp) / f)
            data = json.loads((Path(tmp) / 'val.json').read_text())
            data[0]['start_n'] = 1
            (Path(tmp) / 'val.json').write_text(json.dumps(data, sort_keys=True, separators=(',', ':')))
            with self.assertRaises(RuntimeError):
                load_set('val', tmp)

    def test_no_training_seed_in_scenarios(self):
        """No stored seed (or generation seed) equals a training / worker seed."""
        from dycon.env.scenario import load_set, scenario_seeds, training_seeds
        forbidden = training_seeds(self.cfg)
        for name, spec in self.cfg.scenario_sets.items():
            self.assertNotIn(spec.generation_seed, forbidden)
            self.assertFalse(scenario_seeds(load_set(name)) & forbidden, name)

    def test_scenarios_reproducible_from_generation_seed(self):
        """Regenerating a few scenarios from their seeds gives the stored ones."""
        from dycon.env.scenario import load_set, sample_scenario
        for name in ('val', 'Dvar'):
            spec = self.cfg.scenario_sets[name]
            stored = load_set(name)
            for i in (0, 7, len(stored) - 1):
                again = sample_scenario(np.random.default_rng([spec.generation_seed, i]), self.cfg, spec, i, name)
                self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(stored[i], sort_keys=True))

    def test_set_definitions(self):
        """Team sizes and event kinds follow the set definitions; test sets use test characteristics."""
        from dycon.env.scenario import load_set
        for name in ('S3', 'S4', 'S5'):
            for sc in load_set(name)[:50]:
                self.assertEqual(sc['start_n'], int(name[1]))
                self.assertEqual(sc['events'], [])
        for name, lo, hi, kinds in (('D3to5', 3, 5, {'join'}), ('D5to3', 3, 5, {'leave'}),
                                    ('Dvar', 2, 6, {'join', 'leave'}), ('val', 2, 4, {'join', 'leave'})):
            for sc in load_set(name)[:200]:
                n = sc['start_n']
                for ev in sc['events']:
                    self.assertIn(ev['kind'], kinds)
                    n += 1 if ev['kind'] == 'join' else -1
                    self.assertTrue(lo <= n <= hi)
        speeds = [sc['chars'][0][3] for sc in load_set('S4')[:200]]
        self.assertGreater(len(set(speeds)), 3)                          # continuous test speeds
        self.assertTrue(all(0.2 <= s <= 0.8 for s in speeds))
        train_speeds = {sc['chars'][0][3] for sc in load_set('val')}
        self.assertTrue(train_speeds <= {0.3, 0.5, 0.7})
        with_events = np.mean([len(sc['events']) > 0 for sc in load_set('val')])
        self.assertTrue(0.35 < with_events < 0.65)                       # ~50% of the episodes


if __name__ == '__main__':
    unittest.main()
