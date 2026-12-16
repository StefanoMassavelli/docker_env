"""Magnet3 tests. Run inside the container, from /root/marl-copa:
python3 -B -m unittest discover -s dycon_mag3/tests -t .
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

import numpy as np   # noqa: E402
import torch   # noqa: E402

from dycon_mag3.install import hindsight_labels, install   # noqa: E402
install()
from dycon4 import tasks   # noqa: E402

DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)
CONFIG = ROOT / 'dycon_mag3' / 'config' / 'mag3.yaml'


def cfg_of(**over):
    from dycon.config import load
    return load(CONFIG, dict(dict(device='cpu'), **over))


def env_obs(cfg, steps=5, B=2):
    from dycon5.tests.test_v5 import env_obs as v5_obs
    return v5_obs(cfg, steps, B)


def build(cfg=None):
    from dycon_mag3.agent import Mag3Agent
    torch.manual_seed(0)
    return Mag3Agent(cfg or cfg_of(), DIMS)


def seeing(obs):
    """The observation with every alive agent seeing every landmark (mode A sighting mask)."""
    o = dict(obs)
    N = obs['alive'].shape[1]
    m = obs['m'].clone()
    m[:, :, N:N + tasks.N_LM] = obs['alive'].unsqueeze(-1)
    o['m'] = m
    return o


def unroll(ag, obs, steps=4):
    st, hist, qs = ag.init_state(obs['alive']), [], []
    for _ in range(steps):
        q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.7)
        hist = (hist + [msgs])[-2:]
        qs.append(q)
    return qs, st, aux


class TestMag3(unittest.TestCase):

    def test_factory_and_shapes(self):
        from dycon import learner
        from dycon_mag3.agent import Mag3Agent
        cfg = cfg_of()
        ag = learner.DyConAgent(cfg, DIMS)
        self.assertIsInstance(ag, Mag3Agent)
        self.assertFalse(hasattr(ag, 'q_mlp'))
        obs = env_obs(cfg)
        qs, _, aux = unroll(ag, obs, steps=2)
        self.assertEqual(qs[-1].shape, (obs['alive'].shape[0], obs['alive'].shape[1], 5))
        self.assertTrue(torch.isfinite(qs[-1]).all())

    def test_refuses_the_intent_loss_and_plan_losses(self):
        from dycon_mag3.agent import Mag3Agent
        with self.assertRaises(ValueError):
            Mag3Agent(cfg_of(mag2=dict(lambda_int=0.1)), DIMS)
        with self.assertRaises(ValueError):
            Mag3Agent(cfg_of(loss=dict(use_mi=True)), DIMS)

    def test_gate_floor(self):
        """Even with f_A pushed to -inf, a rewarded option keeps floor * R: the field cannot go flat that way."""
        ag = build()
        with torch.no_grad():
            ag.f_A[-1].bias.fill_(-1e4)
        cap = {}
        orig = ag.parts

        def hook(*a, **k):
            p = orig(*a, **k)
            cap['p'] = p
            return p
        ag.parts = hook
        cfg = cfg_of()
        obs = env_obs(cfg)
        unroll(ag, obs, steps=2)
        c_raw = obs['c'] * obs['alive'].unsqueeze(-1)
        from dycon_mag2 import field2
        R, R_sec = field2.rule_rewards(c_raw, torch.ones_like(obs['alive']))
        self.assertTrue(bool((cap['p']['A_sec'] >= ag.floor * R_sec * (cap['p']['free'].unsqueeze(-1)) - 1e-5).all()))
        self.assertTrue(bool((cap['p']['A_sec'] > 0).any()))

    def test_q_reads_only_the_field(self):
        """With the field features fixed, the memory h does not change Q (no h in the stock head)."""
        ag = build()
        feat = torch.randn(2, 3, 5 * ag.n_feat)
        q1 = ag.q_head5(feat)
        self.assertEqual(q1.shape, (2, 3, 5))
        self.assertEqual(ag.q_head5[0].in_features, 5 * ag.n_feat)

    def test_losses_and_gradients(self):
        from dycon_mag3.agent import mag3_losses
        cfg = cfg_of()
        ag = build(cfg)
        obs = seeing(env_obs(cfg))
        ag.collect = True
        ag._stash = []
        qs, _, _ = unroll(ag, obs, steps=4)
        B, N = obs['alive'].shape
        g = torch.Generator().manual_seed(0)
        b = dict(alive=obs['alive'], r_ind=torch.rand(B, 4, N, generator=g),
                 e=obs['e'][:, None].expand(B, 4, *obs['e'].shape[1:]),
                 lm_alive=torch.ones(B, 4, obs['e'].shape[1]),
                 arr_slot=torch.full((B, N), 2, dtype=torch.long), arr_tau=torch.full((B, N), 5.0),
                 first_by=torch.tensor([[-1, 0, 1, -1, 2, -1, -1, 0]] * B))
        L = mag3_losses(ag, b)
        for k, v in L.items():
            self.assertTrue(torch.isfinite(v), k)
        total = sum(L.values()) + sum(q.sum() for q in qs) * 0.0 + qs[-1].mean()
        total.backward()
        for name, mod in (('f_P', ag.f_P), ('f_T', ag.f_T), ('f_A', ag.f_A), ('q_head5', ag.q_head5),
                          ('lmerge', ag.lmerge.f)):
            gsum = sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
            self.assertGreater(gsum, 0.0, name)

    def test_hindsight_labels(self):
        def step(pos, ent, act=None, alive=(1, 1)):
            o = np.zeros((2, 14), np.float32)
            o[:, 2:4] = pos
            e = np.zeros((8, 7), np.float32)
            e[:, :2] = ent
            return dict(o=o, e=e, lm_alive=np.ones(8) if act is None else np.asarray(act), alive=np.asarray(alive))
        ent = np.zeros((8, 2))
        ent[1] = (0.5, 0.0)
        ent[2] = (-0.5, 0.0)
        far = [(0.9, 0.9), (-0.9, 0.9)]
        steps = [step(far, ent), step([(0.5, 0.05), (-0.9, 0.9)], ent), step([(0.5, 0.0), (0.5, 0.02)], ent),
                 step([(0.5, 0.0), (-0.5, 0.0)], ent)]
        slot, tau, first = hindsight_labels(steps, 0.1)
        self.assertEqual(list(slot), [1, 1])
        self.assertEqual(list(tau), [1.0, 2.0])
        self.assertEqual(first[1], 0)
        self.assertEqual(first[2], 1)
        self.assertEqual(first[0], -1)                                      # home is never an option


class TestMag3Smoke(unittest.TestCase):

    def test_train_smoke(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load(CONFIG.read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon_mag3.train', '--tag', 'mag3_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1500', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1500)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            want = {'q_loss', 'fmax_loss', 'pres_loss', 'arr_loss', 'who_loss', 'map_loss'}
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in want]
            self.assertEqual({r['tag'] for r in rows}, want)
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))


if __name__ == '__main__':
    unittest.main()
