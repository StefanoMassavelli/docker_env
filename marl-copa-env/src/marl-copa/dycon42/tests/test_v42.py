"""DyCon v4.2 tests: v42 consensus on v4's explicit jobs (dycon42/explicit.py, user 2026-12-13).

Run inside the container, from /root/marl-copa:  python3 -B -m unittest dycon42.tests.test_v42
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
from dycon42 import belief   # noqa: E402
from dycon42.tests.test_v42_latent import DIMS, N, env_obs, linked, run   # noqa: E402

CONFIG = ROOT / 'dycon42' / 'config' / 'v42.yaml'


def cfg_of(**over):
    from dycon.config import load
    return load(CONFIG, dict(dict(device='cpu'), **over))


def build(cfg=None):
    from dycon42.explicit import V42Agent
    torch.manual_seed(0)
    return V42Agent(cfg or cfg_of(), DIMS)


def two_agents(p0, p1, red=((0.5, 0.0), (-0.5, 0.0)), invader=None):
    """Synthetic state: 2 agents, both maps know home and the two red resources (and the invader if given)."""
    M = torch.zeros(1, 2, tasks.N_LM, tasks.MAP_FIELDS)
    M[..., tasks.HOME, tasks.F_INFO] = 1
    M[..., tasks.HOME, tasks.F_PRES] = 1
    for k, xy in zip((1, 4), red):
        M[..., k, tasks.F_INFO] = 1
        M[..., k, tasks.F_PRES] = 1
        M[..., k, tasks.F_X], M[..., k, tasks.F_Y] = xy
    if invader is not None:
        M[..., tasks.INVADER, tasks.F_INFO] = 1
        M[..., tasks.INVADER, tasks.F_PRES] = 1
        M[..., tasks.INVADER, tasks.F_X], M[..., tasks.INVADER, tasks.F_Y] = invader
    own = torch.tensor([[p0, p1]], dtype=torch.float32)
    hold = torch.zeros(1, 2, tasks.N_HOLD)
    hold[..., 0] = 1
    cpsi = torch.zeros(1, 2, 2, 47)
    cpsi[..., :2] = own.view(1, 1, 2, 2)
    cpsi[..., 2:2 + tasks.N_HOLD] = hold.view(1, 1, 2, tasks.N_HOLD)
    st = dict(hc=torch.ones(1, 2, 2), cpsi=cpsi)
    return M, own, hold, st


def claims(jobs_ij, m=5):
    a = torch.tensor([jobs_ij])
    src = torch.arange(2).view(1, 1, 2).expand(1, 2, 2)
    return belief.encode(a, torch.ones(1, 2, 2), src, torch.zeros(1, 2, 2), torch.ones(1, 2, 2, dtype=torch.bool), m)


class TestV42(unittest.TestCase):

    def test_factory_and_shapes(self):
        from dycon import learner
        from dycon42.explicit import V42Agent
        cfg = cfg_of()
        ag = learner.DyConAgent(cfg, DIMS)
        self.assertIsInstance(ag, V42Agent)
        self.assertFalse(hasattr(ag, 'pub'))
        obs = env_obs(cfg)
        q, st, aux = run(ag, obs)
        B = obs['alive'].shape[0]
        self.assertEqual(q.shape, (B, N, 5))
        self.assertTrue(torch.isfinite(q).all())
        alive = obs['alive'] > 0
        self.assertTrue(bool((aux['job'][alive] >= 0).all()) and bool((aux['job'][alive] < 5).all()))
        self.assertTrue(bool((aux['claim_slot'] >= -1).all()) and bool((aux['claim_slot'] < tasks.N_LM).all()))

    def test_committed_jobs_are_available(self):
        """Proposals, responses and exploration only use v4-available jobs (e.g. no intercept without an invader)."""
        cfg = cfg_of()
        ag = build(cfg)
        obs = linked(env_obs(cfg, steps=8))
        for eps in (0.0, 1.0):                                            # greedy and always-exploring agents
            st, hist = ag.init_state(obs['alive']), []
            st['jeps'] = torch.full_like(obs['alive'], eps)
            for _ in range(4):
                q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.5)
                hist = (hist + [msgs])[-2:]
                inp = tasks.local_inputs(obs, ag.mode, obs['alive'])
                jm = ag.job_mask(st['map'], st, inp['own'], inp['hold'])
                idx = torch.arange(N)
                own_av = jm[:, idx, idx]                                  # [B,N,5]
                job = aux['job']
                ok = obs['alive'] > 0
                got = own_av.gather(-1, job.clamp_min(0).unsqueeze(-1)).squeeze(-1)
                self.assertTrue(bool((got[ok] > 0).all()), 'a committed job is not available (eps %s)' % eps)

    def test_availability_mask(self):
        ag = build()
        M, own, hold, st = two_agents((0.4, 0.0), (-0.4, 0.0))
        jm = ag.job_mask(M, st, own, hold)
        self.assertEqual(jm[0, 0, 0].tolist(), [1.0, 0.0, 0.0, 0.0, 1.0])   # red known, no invader: red + scout
        M2, own, hold, st = two_agents((0.4, 0.0), (-0.4, 0.0), invader=(0.9, 0.9))
        self.assertEqual(ag.job_mask(M2, st, own, hold)[0, 1, 1].tolist(), [1.0, 0.0, 0.0, 1.0, 1.0])

    def test_two_red_harvesters_take_different_resources(self):
        """v4's greedy matching on the CLAIM table: both agents claimed harvest red -> two different resources."""
        ag = build()
        for p0, p1 in (((0.4, 0.0), (-0.4, 0.0)), ((0.4, 0.0), (0.45, 0.0))):
            M, own, hold, st = two_agents(p0, p1)
            tau, w, _, entry, target = ag.own_decode(M, own, hold, claims([[0, 0], [0, 0]]), st)
            self.assertEqual(tau.shape, (1, 2, 5, 5))
            e0, e1 = int(entry[0, 0, 0]), int(entry[0, 1, 0])
            self.assertEqual({e0, e1}, {1, 4}, (p0, p1, e0, e1))
            self.assertEqual(int(entry[0, 0, tasks.SCOUT]), tasks.N_LM)       # scout: no map entry
            self.assertEqual(int(entry[0, 0, tasks.INTERCEPT]), tasks.N_LM)   # no invader known: no target
            self.assertEqual(float(w[0, 0, 0].sum()), 1.0)
        # one claims red, the other scout: the red harvester takes its nearest resource
        M, own, hold, st = two_agents((0.4, 0.0), (-0.4, 0.0))
        _, _, _, entry, _ = ag.own_decode(M, own, hold, claims([[0, 4], [0, 4]]), st)
        self.assertEqual(int(entry[0, 0, 0]), 1)

    def test_mate_targets(self):
        ag = build()
        M, own, hold, st = two_agents((0.4, 0.0), (-0.4, 0.0), invader=(0.9, 0.9))
        a = torch.tensor([[[0, 3], [4, 0]]])
        sl, tgt, known, age = ag.mate_targets(a, st, M)
        self.assertEqual(sl[0].tolist(), [[1, tasks.INVADER], [tasks.N_LM, 4]])
        ring = float(tgt[0, 1, 0].norm())
        self.assertAlmostEqual(ring, float(ag.prm.scout_r), places=5)         # scout: the guard ring
        st['cpsi'][0, :, 1, 2:2 + tasks.N_HOLD] = torch.tensor([0.0, 1.0, 0.0, 0.0])   # agent 1 carries red
        sl, _, _, _ = ag.mate_targets(torch.tensor([[[0, 0], [0, 0]]]), st, M)
        self.assertEqual(int(sl[0, 0, 1]), tasks.HOME)

    def test_losses_bounded_with_masked_jobs(self):
        """GPU check 2026-12-14: a target on a job masked in another view put -1e9 into the CE (losses ~1e7)."""
        from dycon42.agent import v42_losses
        cfg = cfg_of()
        ag = build(cfg)
        obs = env_obs(cfg, steps=8)
        ag.collect = True
        ag._stash = []
        st, hist = ag.init_state(obs['alive']), []
        for _ in range(4):
            q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.5)
            hist = (hist + [msgs])[-2:]
        with torch.no_grad():                                         # force a target on a masked own job
            for s in ag._stash:
                s['pi_star'] = torch.full_like(s['pi_star'], 0.2)
        l_job, l_pred, l_int, acc = v42_losses(ag, dict(a=q))
        self.assertTrue(torch.isfinite(l_job) and torch.isfinite(l_pred))
        self.assertLess(float(l_job), 20.0)
        self.assertLess(float(l_pred), 20.0)
        (l_job + l_pred).backward()
        self.assertIsNotNone(ag.pi_self[0].weight.grad)

    def test_latent_v42_unchanged_by_the_hooks(self):
        from dycon42.agent import V42LatentAgent
        from dycon42.tests.test_v42_latent import cfg_of as v42_cfg
        ag = V42LatentAgent(v42_cfg(), DIMS)
        self.assertEqual(ag.N_SLOT, tasks.N_LM)
        self.assertIsNone(ag.job_mask(None, None, None, None))


class TestV42Smoke(unittest.TestCase):

    def test_train_smoke(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load(CONFIG.read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            conf['strategy_matrix'] = False
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon42.train', '--tag', 'v42_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1500', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1500)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            want = {'q_loss', 'job_loss', 'pred_loss', 'int_loss', 'rounds_used'}
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in want]
            self.assertEqual({r['tag'] for r in rows}, want)
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))


class TestCompactWindow(unittest.TestCase):
    """Replay memory fix (2026-12-14): float arrays stored as float16, rewards and the hash seed kept exact."""

    def test_compact(self):
        import numpy as np
        from dycon42.install import compact_window
        w = dict(o=np.random.rand(5, 4, 3).astype(np.float32), r=np.array([1.2345678], np.float32),
                 s0_jseed=np.array([16777211.0], np.float32), a=np.arange(4), hist_L=np.random.rand(2, 3, 4, 4, 6))
        ref = {k: v.copy() for k, v in w.items()}
        compact_window(w)
        self.assertEqual(w['o'].dtype, np.float16)
        self.assertEqual(w['hist_L'].dtype, np.float16)
        self.assertEqual(w['r'].dtype, np.float32)
        self.assertEqual(float(w['s0_jseed'][0]), 16777211.0)
        self.assertEqual(w['a'].dtype, ref['a'].dtype)
        self.assertLess(float(np.abs(w['o'].astype(np.float32) - ref['o']).max()), 1e-3)


if __name__ == '__main__':
    unittest.main()
