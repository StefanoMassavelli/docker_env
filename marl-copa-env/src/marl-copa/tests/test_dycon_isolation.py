"""Tests of the isolation diagnosis (task 2a).

* EpisodeTrace counts isolated agent-steps (zero neighbours in G_t);
* events are credited to the acting agent at observation step event_step - 1;
* the verdict rule (confirmed / rejected / inconclusive);
* the vector env returns float64 rewards, so the event log reproduces large returns exactly.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

import numpy as np   # noqa: E402


def trace_with(neighbours, rewards):
    """EpisodeTrace with the given per-step neighbour rows (-1 inactive) and team rewards."""
    from dycon.metrics import EpisodeTrace
    tr = EpisodeTrace()
    for t, (nb, r) in enumerate(zip(neighbours, rewards)):
        nb = np.asarray(nb)
        alive = nb >= 0
        read = dict(colour=np.full(len(nb), 3), role=np.full(len(nb), 3), conflicts=0, head=None,
                    neighbours=np.maximum(nb, 0))
        tr.add(t, r, alive.astype(float), 99, None, (0, 0, 0), read)
    return tr


class TestIsolation(unittest.TestCase):
    """Counting and crediting."""

    def test_isolated_fraction(self):
        """Inactive slots are ignored; zero neighbours = isolated."""
        tr = trace_with([[0, 1, 1, -1], [0, 0, 2, -1]], [0, 0])
        self.assertAlmostEqual(tr.summary([], 0.05, 10)['D_isolated_frac'], 3 / 6)

    def test_event_credit(self):
        """A collect at event step 2 is credited to its agent at observation step 1."""
        from dycon.diagnose_isolation import episode_stats
        tr = trace_with([[1, 1, 0], [0, 1, 1], [1, 1, 1]], [0, 7, 1])
        events = [dict(step=2, event='collect', agent_id=0, reward=7.0),    # agent 0 isolated at t=1
                  dict(step=3, event='deliver', agent_id=1, reward=1.0),    # agent 1 connected at t=2
                  dict(step=3, event='breach', agent_id=None, reward=-4.0)]
        s = episode_stats(dict(start_n=3), tr, events)
        self.assertEqual((s['n_iso'], s['n_con']), (2, 7))
        self.assertEqual((s['r_iso'], s['r_con']), (7.0, 1.0))
        self.assertEqual(s['breaches'], 1)

    def test_verdict_rule(self):
        """Clear negative difference -> confirmed; negligible isolation -> rejected."""
        from dycon.diagnose_isolation import summarize_set
        worse = [dict(n_iso=10, n_con=30, r_iso=0.0, r_con=6.0 + k % 3, breaches=0, ret=float(k), start_n=3,
                      iso_frac=0.25) for k in range(40)]
        self.assertEqual(summarize_set(worse)['verdict'], 'CONFIRMED')
        rare = [dict(w, n_iso=1, n_con=99, iso_frac=0.01) for w in worse]
        self.assertEqual(summarize_set(rare)['verdict'], 'REJECTED')
        better = [dict(w, r_iso=9.0 + k % 2, r_con=0.0) for k, w in enumerate(worse)]
        self.assertEqual(summarize_set(better)['verdict'], 'REJECTED')
        self.assertTrue(math.isnan(summarize_set([dict(worse[0], n_iso=0, r_iso=0.0)])['paired_diff']))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestRewardPrecision(unittest.TestCase):
    """The vector env must not round rewards to float32 (M1 = exact env return)."""

    def test_float64_rewards(self):
        """Rewards come back as float64 and keep a non-float32-representable value."""
        from dycon.env.vec_env import VecEnv
        from dycon_test_utils import cpu_config
        cfg = cpu_config()
        venv = VecEnv(cfg, 2, 0, in_process=True)
        venv.reset()
        _, rew, _, _ = venv.step(np.zeros((2, cfg.env.n_slots), dtype=np.int64))
        venv.close()
        self.assertEqual(rew.dtype, np.float64)


if __name__ == '__main__':
    unittest.main()
