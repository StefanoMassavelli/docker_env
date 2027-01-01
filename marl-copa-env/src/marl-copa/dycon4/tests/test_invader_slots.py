"""Map with one slot per invader (2027-01-01): every slot behaves as the single invader slot of v4."""
import unittest

import torch

from dycon4 import tasks
from dycon4.install import install

install()


class TestInvaderSlots(unittest.TestCase):
    def setUp(self):
        from dycon import config as C
        self.prm = tasks.MapParams.from_cfg(C.load('dycon4/config/aq_comm.yaml'))
        torch.manual_seed(0)
        B, N = 2, 4
        self.alive = torch.ones(B, N)
        e = torch.rand(B, 10, 7) * 1.6 - 0.8
        e[:, 0, :2] = 0
        o = torch.zeros(B, N, 14)
        o[..., 2:4] = torch.rand(B, N, 2) * 1.6 - 0.8
        o[..., 4] = 1
        m = (torch.rand(B, N, N + 10) < 0.5).float()
        self.obs = dict(o=o, e=e, m=m)

    def one(self, k):
        """The same observation with invader k only."""
        N = self.obs['o'].shape[1]
        keep = list(range(7)) + [k]
        return dict(o=self.obs['o'], e=self.obs['e'][:, keep], m=self.obs['m'][:, :, list(range(N)) + [N + j for j in keep]])

    def roll(self, obs, steps=3):
        B, N = self.alive.shape
        inp = tasks.local_inputs(obs, 'A', self.alive, all_invaders=True)
        M = tasks.fit_map(tasks.init_map(B, N, 'cpu'), inp['seen'].shape[-1])
        for _ in range(steps):
            M = tasks.observe(M, inp, self.prm, self.alive)
            psi = tasks.psi_from_map(inp['own'], inp['hold'], M, self.prm)
            M = tasks.merge(M, psi, torch.ones(B, N, N), torch.tensor([0, 2]), self.prm, self.alive)
            inp = dict(inp, seen=inp['seen'] * 0)                    # afterwards: memory and prediction only
        return M

    def test_slots_are_independent(self):
        full = self.roll(self.obs)
        self.assertEqual(full.shape[2], 10)
        for k in (7, 8, 9):
            single = self.roll(self.one(k))
            torch.testing.assert_close(full[:, :, k], single[:, :, 7])
            torch.testing.assert_close(full[:, :, :7], single[:, :, :7])

    def test_one_slot_holds_the_nearest_seen_invader(self):
        inp = tasks.local_inputs(self.obs, 'A', self.alive)
        full = tasks.local_inputs(self.obs, 'A', self.alive, all_invaders=True)
        self.assertEqual(inp['seen'].shape[-1], 8)
        d = (full['pos'][:, :, 7:] - full['own'].unsqueeze(2)).norm(dim=-1)
        for b in range(2):
            for i in range(4):
                seen = full['seen'][b, i, 7:] > 0
                self.assertEqual(float(inp['seen'][b, i, 7]), float(seen.any()))
                if seen.any():
                    got = (inp['pos'][b, i, 7] - inp['own'][b, i]).norm()
                    self.assertAlmostEqual(float(got), float(d[b, i][seen].min()), places=6)


if __name__ == '__main__':
    unittest.main()
