"""Tests of the 2026-12-16 v4.2 arms: learned map merge (lmerge), no claim exchange (noCons), K = 5.

Run inside the container, from /root/marl-copa:  python3 -B -m unittest dycon42.tests.test_v42_arms
"""
import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch   # noqa: E402

from dycon42.install import install   # noqa: E402
install()
from dycon4 import tasks   # noqa: E402
from dycon42 import belief, lmerge   # noqa: E402
from dycon42.tests.test_v42_latent import DIMS, env_obs, linked, run   # noqa: E402

CFG = ROOT / 'dycon42' / 'config'


def cfg_of(name, **over):
    from dycon.config import load
    return load(CFG / name, dict(dict(device='cpu'), **over))


def build(name):
    from dycon42.explicit import V42Agent
    torch.manual_seed(0)
    return V42Agent(cfg_of(name), DIMS)


def maps_and_psi(B=2, N=3, seed=0):
    """Random maps with DISTINCT ages per slot, and the psi each agent sends."""
    g = torch.Generator().manual_seed(seed)
    prm = tasks.MapParams.from_cfg(cfg_of('v42_lmerge.yaml'))
    M = torch.zeros(B, N, tasks.N_LM, tasks.MAP_FIELDS)
    M[..., tasks.F_INFO] = (torch.rand(B, N, tasks.N_LM, generator=g) > 0.3).float()
    M[..., tasks.F_PRES] = (torch.rand(B, N, tasks.N_LM, generator=g) > 0.5).float()
    M[..., tasks.F_X:tasks.F_Y + 1] = torch.rand(B, N, tasks.N_LM, 2, generator=g) * 2 - 1
    M[..., tasks.F_AGE] = torch.randperm(B * N * tasks.N_LM, generator=g).float().view(B, N, tasks.N_LM)
    M[..., tasks.HOME, :] = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])
    alive = torch.ones(B, N)
    M = tasks.pack(M[..., 0], M[..., 1], M[..., 2:4], M[..., 4], alive)
    own = torch.rand(B, N, 2, generator=g)
    hold = torch.zeros(B, N, tasks.N_HOLD)
    hold[..., 0] = 1
    psi = tasks.psi_from_map(own, hold, M, prm)
    direct = (torch.rand(B, N, N, generator=g) > 0.3).float()
    return M, psi, direct, prm, alive


class TestLearnedMerge(unittest.TestCase):

    def test_equals_freshest_wins_with_a_sharp_age_prior(self):
        """With f = 0 (initialisation) and a sharp age prior, the learned merge IS v4's freshest-wins rule."""
        M, psi, direct, prm, alive = maps_and_psi()
        delay = torch.zeros(M.shape[0])
        old = lmerge.AGE_T
        lmerge.AGE_T = 1e-3
        try:
            got = lmerge.LearnedMerge()(M, psi, direct, delay, prm, alive)
        finally:
            lmerge.AGE_T = old
        want = tasks.merge(M, psi, direct, delay, prm, alive)
        self.assertTrue(torch.allclose(got, want, atol=1e-4), (got - want).abs().max())

    def test_gradient_reaches_the_scorer(self):
        M, psi, direct, prm, alive = maps_and_psi(seed=1)
        mg = lmerge.LearnedMerge()
        mg(M, psi, direct, torch.ones(M.shape[0]), prm, alive)
        T = 1
        e = torch.rand(M.shape[0], T, tasks.N_LM, 7)
        lm = (torch.rand(M.shape[0], T, tasks.N_LM) > 0.5).float()
        loss = lmerge.map_loss([(mg.soft, alive)], e, lm)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(mg.f[2].weight.grad.abs().sum()), 0.0)

    def test_agent_uses_it_and_stashes_the_soft_map(self):
        ag = build('v42_lmerge.yaml')
        self.assertIsNotNone(ag.lmerge)
        obs = env_obs(cfg_of('v42_lmerge.yaml'))
        ag.collect = True
        ag._stash = []
        with torch.enable_grad():
            run(ag, obs, steps=2)
        self.assertIsNotNone(ag._stash[-1]['map_soft'])


class TestNoCons(unittest.TestCase):

    def test_no_teammate_claim_enters_the_table(self):
        """noCons: every claim in i's table was made by i itself (own proposal or i's own prediction)."""
        ag = build('v42_noCons.yaml')
        self.assertFalse(ag.exchange_claims)
        obs = linked(env_obs(cfg_of('v42_noCons.yaml')))
        _, st, _ = run(ag, obs, steps=3)
        _, _, src, _, valid = belief.decode(st['L'], ag.m)
        N = src.shape[1]
        own = torch.arange(N).view(1, N, 1).expand_as(src)
        self.assertTrue(bool(((src == own) | ~valid).all()))

    def test_default_v42_exchanges(self):
        ag = build('v42.yaml')
        self.assertTrue(ag.exchange_claims)
        self.assertIsNone(ag.lmerge)
        self.assertTrue(ag.share_map)

    def test_noMap_keeps_claims_drops_merge(self):
        ag = build('v42_noMap.yaml')
        self.assertTrue(ag.exchange_claims)
        self.assertFalse(ag.share_map)


class TestK5(unittest.TestCase):

    def test_five_rounds(self):
        ag = build('v42_K5.yaml')
        self.assertEqual(ag.K, 5)
        cfg = cfg_of('v42_K5.yaml')
        q, _, aux = run(ag, env_obs(cfg))
        self.assertEqual(q.shape[-1], 5)
        self.assertTrue(bool((aux['rounds'] <= 5).all()))


class TestLmergeSmoke(unittest.TestCase):

    def test_train_smoke(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load((CFG / 'v42_lmerge.yaml').read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            conf['strategy_matrix'] = False
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon42.train', '--tag', 'v42_lmerge_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1500', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1500)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] == 'map_loss']
            self.assertTrue(rows)
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))


if __name__ == '__main__':
    unittest.main()
