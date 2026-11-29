"""Tests of task 4: longer-staying agents (slow-event sets, min_lifetime, event rendering, diagnosis).

* the approved sets still regenerate byte-identically (the new options do not touch their random stream);
* the slow sets are stored, hashed, reproducible from their seed and have intervals in U(25, 40);
* ``min_lifetime`` is respected by every leave;
* lifetime statistics on a hand-made scenario;
* the event timeline and the join / leave animation are drawn.
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    from dycon_test_utils import cpu_config


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestSets(unittest.TestCase):
    """Approved sets frozen; slow sets correct."""

    def test_approved_sets_unchanged(self):
        """Regenerating the approved dynamic sets gives the stored bytes (MANIFEST hash)."""
        from dycon.env.scenario import SCENARIO_DIR, _encode, generate_set
        manifest = json.loads((SCENARIO_DIR / 'MANIFEST.json').read_text())
        cfg = cpu_config()
        for name in ('val', 'D5to3', 'Dvar'):
            self.assertEqual(hashlib.sha256(_encode(generate_set(cfg, name))).hexdigest(), manifest[name]['sha256'],
                             name)

    def test_slow_sets(self):
        """Stored, reproducible, same kinds and bounds as their fast versions, intervals in U(25, 40)."""
        from dycon.env.scenario import event_interval, load_set, sample_scenario
        cfg = cpu_config()
        lo, hi = cfg.assumptions.slow_event_interval
        for name, base in (('D3to5_slow', 'D3to5'), ('D5to3_slow', 'D5to3'), ('Dvar_slow', 'Dvar')):
            spec = cfg.scenario_sets[name]
            self.assertEqual(event_interval(cfg, spec), (lo, hi))
            stored = load_set(name)
            self.assertEqual(len(stored), 1000)
            again = sample_scenario(np.random.default_rng([spec.generation_seed, 3]), cfg, spec, 3, name)
            self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(stored[3], sort_keys=True))
            b = cfg.scenario_sets[base]
            self.assertEqual((spec.start_n, spec.n_range, spec.events), (b.start_n, b.n_range, b.events))
            for sc in stored[:200]:
                steps = [0] + [e['step'] for e in sc['events']]
                gaps = np.diff(steps)
                self.assertTrue(((gaps >= lo) & (gaps <= hi)).all(), (name, steps))

    def test_min_lifetime(self):
        """With min_lifetime = 30, no agent leaves before being present 30 steps; counts stay in range."""
        from dycon.diagnose_events import lifetimes
        from dycon.env.scenario import sample_scenario
        cfg = cpu_config(env={'min_lifetime': 30})
        spec = cfg.scenario_sets.Dvar
        rng = np.random.default_rng(0)
        for i in range(100):
            sc = sample_scenario(rng, cfg, spec, i, 't')
            _, done = lifetimes(sc, 145)
            self.assertTrue(all(d >= 30 for d in done), done)
            n = sc['start_n']
            for e in sc['events']:
                n += 1 if e['kind'] == 'join' else -1
                self.assertTrue(spec.n_range[0] <= n <= spec.n_range[1])
        with self.assertRaises(ValueError):
            cpu_config(env={'min_lifetime': 0})


class TestDiagnosis(unittest.TestCase):
    """Lifetime bookkeeping."""

    def test_lifetimes(self):
        """Start 0 or join step; end at leave or 145 (censored)."""
        from dycon.diagnose_events import lifetimes, stats
        sc = dict(start_n=2, events=[dict(step=10, kind='leave', slot=0), dict(step=20, kind='join', slot=2),
                                     dict(step=50, kind='leave', slot=2)])
        all_l, done = lifetimes(sc, 145)
        self.assertEqual(sorted(all_l), [10, 30, 145])
        self.assertEqual(sorted(done), [10, 30])
        s = stats([sc, dict(start_n=3, events=[])], 145)
        self.assertEqual((s['events_mean'], s['life_min'], s['instances']), (1.5, 10.0, 6))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestEventRendering(unittest.TestCase):
    """Timeline strip and animations."""

    def test_timeline_and_effects(self):
        """Timeline adds a strip with green / red ticks; a leave effect draws a red ring."""
        from dycon.dashboard import JOIN_COLOR, LEAVE_COLOR, TIMELINE_H, render_frame
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        env = DynamicResourceEnv(cpu_config())
        obs = env.reset(load_set('val35')[0])
        events = [dict(step=30, kind='join', slot=4), dict(step=90, kind='leave', slot=1)]
        img = np.asarray(render_frame(env, obs, step=60, timeline=(events, 145),
                                      effects=[('leave', np.array([0.5, -0.5]), 0)])).astype(int)
        self.assertEqual(img.shape[:2], (740 + TIMELINE_H, 700))
        strip = img[740:].reshape(-1, 3)
        for colour in (JOIN_COLOR, LEAVE_COLOR):
            self.assertTrue((np.abs(strip - np.array(colour)).sum(-1) < 30).any())
        x, y = int(1.5 / 2 * 700), int(1.5 / 2 * 700)
        ring = img[y - 50:y + 50, x - 50:x + 50].reshape(-1, 3)
        self.assertTrue((np.abs(ring - np.array(LEAVE_COLOR)).sum(-1) < 40).any())


if __name__ == '__main__':
    unittest.main()
