"""Exact assignment: equals brute force, never shares a task, deterministic ties; task features and hand-written values."""
import itertools
import unittest

import torch

from dycon45 import solver, tasks45


def brute(g, ok):
    """Best total over every partial matching of robots (rows) to tasks (columns)."""
    N, T = g.shape
    best = 0.0
    for pick in itertools.product(range(-1, T), repeat=N):
        used = [k for k in pick if k >= 0]
        if len(used) != len(set(used)) or any(k >= 0 and not ok[i, k] for i, k in enumerate(pick)):
            continue
        best = max(best, sum(float(g[i, k]) for i, k in enumerate(pick) if k >= 0))
    return best


class TestSolver(unittest.TestCase):
    def test_equals_brute_force(self):
        gen = torch.Generator().manual_seed(0)
        g = (torch.rand(60, 4, 5, generator=gen) * 12 - 4).mul(100).round() / 100
        ok = torch.rand(60, 4, 5, generator=gen) < 0.7
        a = solver.assign(g, ok)
        for p in range(60):
            used = [int(k) for k in a[p] if k >= 0]
            self.assertEqual(len(used), len(set(used)))
            self.assertTrue(all(ok[p, i, int(k)] for i, k in enumerate(a[p]) if k >= 0))
            total = sum(float(g[p, i, int(k)]) for i, k in enumerate(a[p]) if k >= 0)
            self.assertAlmostEqual(total, brute(g[p], ok[p]), places=3)

    def test_ties_have_a_fixed_order(self):
        a = solver.assign(torch.ones(3, 6, 9), torch.ones(3, 6, 9))
        self.assertTrue((a == a[0]).all())
        self.assertEqual(len(set(a[0].tolist())), 6)
        zero = solver.assign(torch.zeros(1, 6, 9), torch.ones(1, 6, 9))
        self.assertTrue((zero == -1).all())                         # no gain: everybody keeps the private option
        # same plan whatever else is in the batch and up to noise below the rounding
        g = torch.rand(8, 6, 9, generator=torch.Generator().manual_seed(1)).mul(50).round() / 10
        ref = solver.assign(g, torch.ones_like(g))
        for p in range(8):
            torch.testing.assert_close(solver.assign(g[p:p + 1] + 1e-5, torch.ones(1, 6, 9))[0], ref[p])

    def test_hand_values(self):
        from dycon4.install import install
        install()
        from dycon import config as C
        from dycon4 import tasks
        prm = tasks.MapParams.from_cfg(C.load('dycon4/config/v4.yaml'))
        M = torch.zeros(1, 10, 5)
        M[0, 0, :2] = 1
        M[0, 1] = torch.tensor([1, 1, 0.5, 0.0, 0])                 # a red resource
        M[0, 7] = torch.tensor([1, 1, 0.9, 0.0, 0])                 # an invader, 18 steps from home
        M[0, 8] = torch.tensor([1, 1, 0.0, 0.16, 0])                # an invader almost at home
        p = torch.tensor([[[0.4, 0.0], [-0.9, 0.0]]])
        hold = torch.eye(4)[torch.tensor([[0, 1]])]                 # robot 0 is free, robot 1 carries red
        skill = torch.tensor([[[0.9, 0.1, 0.1, 0.5], [0.1, 0.9, 0.1, 0.5]]])
        f = tasks45.features(M, p, hold, skill, prm)
        g, ok = tasks45.hand_values(f, p, hold, skill, prm)
        self.assertEqual(ok[0, :, 0].tolist(), [1, 0])              # a carrier cannot take a resource
        self.assertEqual(ok[0, :, 1:6].sum().item(), 0)             # unknown resources
        self.assertEqual(ok[0, 0, 6].item(), 1)
        self.assertEqual(ok[0, 1, 7].item(), 0)                     # too far to stop the second invader
        self.assertAlmostEqual(g[0, 0, 0].item(), 10.0, places=4)   # 10 * 0.9 + 1, already in contact
        self.assertEqual(solver.assign(g, ok)[0, 0].item(), 0)
        M[0, 7:, :] = 0
        tau, tgt, lm = tasks45.targets(M.unsqueeze(1).expand(1, 2, 10, 5), p, hold, torch.tensor([[0, -1]]),
                                       torch.zeros(1, 2), torch.ones(1, 2), prm)
        self.assertEqual(lm.tolist(), [[1, 0]])
        torch.testing.assert_close(tgt[0], torch.tensor([[0.5, 0.0], [0.0, 0.0]]))
        self.assertEqual(tasks45.job_of(lm, hold).tolist(), [[0, 0]])


if __name__ == '__main__':
    unittest.main()
