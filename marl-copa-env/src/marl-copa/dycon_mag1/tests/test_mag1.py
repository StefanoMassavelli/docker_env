"""DyCon_Mag1 tests (docs/MAGNET_IMPLEMENTATION.md section 6).

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon_mag1/tests -t .
"""
import csv
import math
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np   # noqa: E402
import torch   # noqa: E402

from dycon_mag1.install import install   # noqa: E402
install()
from dycon4 import tasks   # noqa: E402
from dycon_mag1 import field   # noqa: E402

N = 6
DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)
CONFIG = ROOT / 'dycon_mag1' / 'config' / 'mag1.yaml'


def cfg_of(**over):
    from dycon.config import load
    return load(CONFIG, dict(dict(device='cpu'), **over))


def env_obs(cfg, steps=5, B=2):
    from dycon5.tests.test_v5 import env_obs as v5_obs
    return v5_obs(cfg, steps, B)


def build(cfg=None):
    from dycon_mag1.agent import Mag1Agent
    torch.manual_seed(0)
    return Mag1Agent(cfg or cfg_of(), DIMS)


class TestField(unittest.TestCase):

    def test_kernel_and_isolated_well(self):
        d = torch.linspace(0, 2, 50)
        k = field.kernel(d, 0.05, 0.3)
        self.assertAlmostEqual(float(k[0]), 1.0, places=6)
        self.assertTrue(bool((k[1:] < k[:-1]).all()))                       # monotone decreasing
        pos = torch.tensor([0.3, -0.2]).view(1, 1, 1, 2).expand(1, 1, 8, 2).clone()
        amp = torch.zeros(1, 1, 8)
        amp[..., 2] = 7.0
        valid = torch.zeros(1, 1, 8)
        valid[..., 2] = 1
        phi = field.field_at(pos[:, :, 2:3], pos, amp, torch.zeros_like(amp), valid, 0.05, 0.3)
        self.assertAlmostEqual(float(phi), -7.0, places=4)                  # -a kappa(0)

    def test_descent_points_to_the_well_and_gradcheck(self):
        own = torch.zeros(1, 1, 2)
        pts = field.look_ahead(own, torch.zeros(1, 1, 2), torch.tensor([[[0.5, 0.5, 0.5, 1.0]]]), 0.1)
        self.assertTrue(torch.allclose(pts[0, 0, 0], own[0, 0]))              # action 0 does not move
        self.assertAlmostEqual(float(pts[0, 0, 2, 0]), 0.5 * 5 * 0.01, places=6)  # +x by 1/2 a_max t^2
        ent = torch.zeros(1, 1, 8, 2)
        ent[0, 0, 1] = torch.tensor([0.4, 0.0])                             # a well to the +x side
        amp = torch.zeros(1, 1, 8)
        amp[..., 1] = 5.0
        valid = torch.zeros(1, 1, 8)
        valid[..., 1] = 1
        phi = field.field_at(pts, ent, amp, torch.zeros_like(amp), valid, 0.05, 0.3)
        self.assertEqual(int((phi - phi[..., :1]).argmin()), 2)              # steepest descent = +x
        x = torch.randn(1, 1, 3, 2, dtype=torch.double, requires_grad=True)
        e = torch.randn(1, 1, 8, 2, dtype=torch.double)
        a = torch.rand(1, 1, 8, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda x_, a_: field.field_at(x_, e, a_, torch.zeros_like(a_), torch.ones_like(a_), 0.05, 0.3), (x, a)))

    def test_skip_prior(self):
        c = torch.tensor([[[0.9, 0.1, 0.5, 1.0]]])
        free = torch.tensor([[[1.0, 0, 0, 0]]])
        carry = torch.tensor([[[0.0, 1, 0, 0]]])
        ones = torch.ones(1, 1, 8)
        p = field.skip_prior(c, free, ones)[0, 0]
        self.assertAlmostEqual(float(p[1]), 10.0, places=5)                  # red slot: 10 * 0.9 + 1
        self.assertAlmostEqual(float(p[2]), 2.0, places=5)
        self.assertEqual(float(p[0]), 0.0)
        self.assertEqual(float(p[7]), 4.0)
        q = field.skip_prior(c, carry, ones)[0, 0]
        self.assertEqual(float(q[0]), 1.0)
        self.assertEqual(float(q[1:7].abs().sum()), 0.0)


class TestAgent(unittest.TestCase):

    def test_factory_flags_off_and_refusals(self):
        from dycon import learner
        from dycon.config import load
        from dycon5.agent import V5Agent
        from dycon_mag1.agent import MAG1_STATE_KEYS, Mag1Agent, check_config
        ag = learner.DyConAgent(cfg_of(), DIMS)
        self.assertIsInstance(ag, Mag1Agent)
        self.assertEqual(learner.STATE_KEYS, MAG1_STATE_KEYS)
        v5 = load(ROOT / 'dycon5' / 'config' / 'v5_eb.yaml', {'device': 'cpu'})
        self.assertFalse(v5.mag1.enabled)
        other = learner.DyConAgent(v5, DIMS)
        self.assertIs(type(other), V5Agent)                                  # flags off: v5 unchanged
        for bad in (dict(obs={'mode': 'B', 'ego': True}), dict(v4={'lambda_job': 0.1}),
                    dict(assumptions={'d_psi': 46}), dict(mag1={'int_delay': 6})):
            with self.assertRaises(ValueError):
                check_config(cfg_of(**bad))

    def test_forward_own_row_and_importance(self):
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        st = ag.init_state(obs['alive'])
        hist = []
        for _ in range(3):
            q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.7)
            hist = (hist + [msgs])[-2:]
        self.assertEqual(tuple(q.shape), (2, N, 5))
        self.assertTrue(torch.isfinite(q).all())
        self.assertEqual(msgs[0]['psi'].shape[-1], 54)                       # psi carries u
        self.assertEqual(tuple(st['u'].shape), (2, N, 8))
        # own row = -Phi(p_e) / tau_f on valid entities
        from dycon5.jobs import slot_present
        valid = slot_present(st['map'])
        self.assertTrue(bool((aux['own_logits'] * (1 - valid)).abs().max() < 1e-6))
        # importance with eps = 0 and eps_loc = 0, no messages: equals the warm-started proposal
        ag.eps, ag.eps_loc = 0.0, 0.0
        cut = dict(obs, links=torch.zeros_like(obs['links']))
        st0 = ag.init_state(obs['alive'])
        _, st1, _, _ = ag.forward_step(cut, st0, [], 0.7)
        M = st1['map']
        prop = ag.importance_proposal(field.entity_features(M, tasks.local_inputs(cut, 'A', cut['alive'])['own'],
                                                            ag.prm))
        self.assertTrue(torch.allclose(st1['u'], prop * cut['alive'].unsqueeze(-1), atol=1e-6))

    def test_q_reads_teammates_only_through_the_field(self):
        """With the field's amplitudes and claim mass fixed (eta = 0, u = const), other rows do not change Q."""
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        with torch.no_grad():
            ag.theta_eta.fill_(-30.0)                                        # eta ~ 0: no claim repulsion
            st = ag.init_state(obs['alive'])
            q_a, st1, _, _ = ag.forward_step(obs, st, [], 0.7)
            for p in ag.consensus.parameters():                              # other plan rows
                p.add_(0.5 * torch.randn_like(p))
            q_b, _, _, _ = ag.forward_step(obs, st, [], 0.7)
        self.assertTrue(torch.allclose(q_a, q_b, atol=1e-5))

    def test_gradients_reach_every_part(self):
        from dycon_mag1.agent import mag1_losses
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        with torch.no_grad():
            ag.theta_eta.fill_(0.0)
            ag.residual[2].weight.normal_(0, 0.1)
            ag.f_A[2].weight.normal_(0, 0.1)
            ag.f_u[2].weight.normal_(0, 0.1)
        st = ag.init_state(obs['alive'])
        with torch.no_grad():
            _, st, msgs, _ = ag.forward_step(obs, st, [], 0.7)
        ag.collect = True
        q, _, _, aux = ag.forward_step(obs, st, [msgs], 0.7)
        b = dict(alive=obs['alive'].unsqueeze(1), intent_label=torch.zeros(2, N, dtype=torch.long))
        l_res, l_int, _ = mag1_losses(ag, b)
        (q.pow(2).sum() + l_res + l_int).backward()
        from dycon5.jobs import slot_present
        several = bool((slot_present(st['map']).sum(-1) > 1).any())         # L_int has a gradient only then
        parts = (('tau_f', ag.theta_tau),) if several else ()
        for name, p in parts + (('f_u', ag.f_u[0].weight), ('f_A', ag.f_A[0].weight), ('f_rho', ag.f_rho[0].weight),
                        ('eta', ag.theta_eta), ('beta', ag.theta_beta),
                        ('residual', ag.residual[0].weight), ('encoder', ag.encoder.agent_encode.weight)):
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, name)

    def test_message_bytes(self):
        from dycon.comm import message_bytes
        cfg = cfg_of()
        pay, _ = message_bytes([5] * 5, cfg.consensus.K, 4, cfg.assumptions.d_psi, cfg.model.n_roles)
        self.assertEqual(pay, 4 * 3 * 5 * (1 + 4 + 54 + 8 * 5))            # design 5.9: 5.9 kB per step

    def test_speed_against_v5(self):
        from dycon.config import load
        from dycon5.agent import V5Agent
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        torch.manual_seed(0)
        v5 = V5Agent(load(ROOT / 'dycon5' / 'config' / 'v5_eb.yaml', {'device': 'cpu'}), DIMS)

        def bench(a):
            st = a.init_state(obs['alive'])
            with torch.no_grad():
                a.forward_step(obs, st, [], 0.7)
                t0 = time.perf_counter()
                for _ in range(10):
                    a.forward_step(obs, st, [], 0.7)
            return time.perf_counter() - t0
        ratio = bench(ag) / bench(v5)
        self.assertLess(ratio, 3.0, 'Mag1 forward %.2fx of v5 EB' % ratio)


class TestLabels(unittest.TestCase):

    def test_intent_labels_and_delayed_windows(self):
        from dycon import rollout
        from dycon_mag1.install import intent_labels
        item = dict(o=np.zeros((3, 14), np.float32), e=np.zeros((9, 7), np.float32), alive=np.ones(3, np.float32))
        item['o'][0, 2:4] = [0.5, 0.5]
        item['e'][3, :2] = [0.52, 0.5]
        item['o'][1, 2:4] = [-0.9, 0.9]
        item['alive'][2] = 0
        self.assertEqual(intent_labels(item, 0.1).tolist(), [3, -1, -1])
        Rec = rollout.WindowRecorder
        old = (Rec.delay, Rec.t_end)
        Rec.delay, Rec.t_end = 8, 21
        try:
            rec = Rec(1, 5, False, 'A')
            rec.reset()
            got = []
            for t in range(21):
                obs = dict(o=np.zeros((1, 3, 14), np.float32), e=np.zeros((1, 9, 7), np.float32),
                           c=np.zeros((1, 3, 4), np.float32), m=np.zeros((1, 3, 12), np.float32),
                           ms=np.zeros((1, 3, 12), np.float32), alive=np.ones((1, 3), np.float32),
                           links=np.zeros((1, 3, 3, 3), np.float32), G=np.zeros((1, 3, 3), np.float32),
                           since_event=np.zeros(1, np.int64), delay=np.zeros(1, np.int64))
                rec.add(obs, np.full((1, 3), t), np.zeros(1))
                got += [(t, int(w['a'][0, 0]), int(w['intent_label'][0] >= 0)) for w in rec.windows(t)]
        finally:
            Rec.delay, Rec.t_end = old
        # window starts 0, 4, 8 labelled (pushed at t = 12, 16, 20; everyone stands at home = slot 0); at the last
        # step t = 20 also the windows starting at 12 and 16, unlabelled
        self.assertEqual(got, [(12, 0, 1), (16, 4, 1), (20, 8, 1), (20, 12, 0), (20, 16, 0)])


class TestSmoke(unittest.TestCase):

    def test_train_smoke(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load(CONFIG.read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon_mag1.train', '--tag', 'mag1_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1500', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1200)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            want = {'q_loss', 'res_loss', 'int_loss', 'acc_loss'}
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in want]
            self.assertEqual({r['tag'] for r in rows}, want)
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))


if __name__ == '__main__':
    unittest.main()
