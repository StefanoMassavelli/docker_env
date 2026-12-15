"""Magnet2 tests. Run inside the container, from /root/marl-copa:
python3 -B -m unittest discover -s dycon_mag2/tests -t .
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

from dycon_mag2.install import install, individual_rewards   # noqa: E402
install()
from dycon4 import tasks   # noqa: E402
from dycon_mag2 import field2   # noqa: E402

N = 6
DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)
CONFIG = ROOT / 'dycon_mag2' / 'config' / 'mag2.yaml'


def cfg_of(**over):
    from dycon.config import load
    return load(CONFIG, dict(dict(device='cpu'), **over))


def env_obs(cfg, steps=5, B=2):
    from dycon5.tests.test_v5 import env_obs as v5_obs
    return v5_obs(cfg, steps, B)


def build(cfg=None):
    from dycon_mag2.agent import Mag2Agent
    torch.manual_seed(0)
    return Mag2Agent(cfg or cfg_of(), DIMS)


def run(ag, obs, steps=2):
    st, hist = ag.init_state(obs['alive']), []
    for _ in range(steps):
        q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.7)
        hist = (hist + [msgs])[-2:]
    return q, st, hist, aux


class TestFixedParts(unittest.TestCase):

    def test_rule_rewards(self):
        c = torch.tensor([[[0.2, 0.5, 0.9, 0.6], [0.2, 0.5, 0.9, 0.6]]])
        free = torch.tensor([[1.0, 0.0]])
        R, Rs = field2.rule_rewards(c, free)
        self.assertEqual(float(R[0, 0, tasks.HOME]), 0.0)                    # home worth nothing when free
        self.assertEqual(float(R[0, 1, tasks.HOME]), 1.0)                    # ... 1 when carrying
        self.assertAlmostEqual(float(R[0, 0, 3]), 9.0, places=5)             # blue = 10 x 0.9
        self.assertEqual(float(R[0, 1, 1:7].abs().sum()), 0.0)              # no pick-up when carrying
        self.assertEqual(float(R[0, 0, tasks.INVADER]), 8.0)
        self.assertEqual(float(Rs[0, 1].abs().sum()), 0.0)

    def test_travel_and_look_ahead(self):
        sp = torch.tensor(0.5)
        self.assertEqual(float(field2.travel_steps(torch.tensor(0.05), 0.1, sp)), 0.0)
        self.assertAlmostEqual(float(field2.travel_steps(torch.tensor(1.1), 0.1, sp)), 0.999 * 1.0 / 0.05 + 1.37,
                               places=3)
        la = field2.look_ahead(torch.zeros(1, 1, 2), torch.zeros(1, 1, 2), torch.tensor([[0.5]]), (1, 3))
        self.assertTrue(torch.allclose(la[0, 0, 0], torch.zeros(2, 2)))     # no force: no motion
        self.assertGreater(float(la[0, 0, 2, 1, 0]), float(la[0, 0, 2, 0, 0]))   # +x keeps moving +x
        v1 = 5 * 0.5 * 0.1                                                   # one step: v = 5 s dt (< s), p = v dt
        self.assertAlmostEqual(float(la[0, 0, 2, 0, 0]), v1 * 0.1, places=6)

    def test_intercept(self):
        q0 = torch.tensor([[[1.0, 0.0]]])                                    # invader at x = 1, walks to 0
        X = torch.tensor([[[[0.5, 0.0], [-0.9, 0.9]]]])
        tc = field2.intercept(X, q0, torch.tensor([[0.5]]))
        self.assertLess(float(tc[0, 0, 0]), 10)                              # in its path: caught early
        far = field2.intercept(torch.tensor([[[[-0.95, 0.95]]]]), q0, torch.tensor([[0.05]]))
        self.assertEqual(float(far[0, 0, 0]), field2.BIG)                    # too slow: infeasible


class TestAgent(unittest.TestCase):

    def test_forward_shapes_and_psi(self):
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        q, st, hist, aux = run(ag, obs, 3)
        self.assertEqual(tuple(q.shape), (2, N, 5))
        self.assertTrue(torch.isfinite(q).all())
        self.assertEqual(hist[-1][0]['psi'].shape[-1], 62)
        self.assertEqual(tuple(st['cov'].shape), (2, N, 8))
        self.assertFalse(hasattr(ag, 'residual'))
        self.assertTrue(torch.isfinite(aux['V']).all())

    def test_worthless_options_stay_worthless(self):
        """Home is worth 0 to a free agent and resources 0 to a carrying one, whatever the parameters."""
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        with torch.no_grad():
            for prm in ag.parameters():
                prm.add_(torch.randn_like(prm))
        _, st, _, _ = run(ag, obs, 2)
        alive = obs['alive']
        inp = tasks.local_inputs(obs, 'A', alive)
        hold = inp['hold'].clone()
        p = ag.parts(st, st['map'], st['u'], st['cov'], inp['own'], hold, obs['c'] * alive.unsqueeze(-1), 0.7)
        X = torch.rand(2, N, 7, 2) * 2 - 1
        v = ag.option_values(X, p)
        free = hold[..., 0] > 0.5
        self.assertTrue(bool((v[..., tasks.HOME][free] == 0).all()))
        R, R_sec = field2.rule_rewards(obs['c'] * alive.unsqueeze(-1), hold[..., 0])
        self.assertTrue(bool((p['A'] <= 2 * R * p['pres'] + 1e-5).all()))   # A in [0, 2R]
        self.assertTrue(bool((p['A'] >= 0).all()))
        carry = torch.zeros_like(hold)
        carry[..., 1] = 1.0                                                  # everybody carries red
        p2 = ag.parts(st, st['map'], st['u'], st['cov'], inp['own'], carry, obs['c'] * alive.unsqueeze(-1), 0.7)
        v2 = ag.option_values(X, p2)
        self.assertEqual(float(v2[..., 1:7].abs().max()), 0.0)
        self.assertEqual(float(v2[..., tasks.N_LM:].abs().max()), 0.0)       # no search when carrying

    def test_action_equivariance(self):
        """Q depends on the action only through its field features: equal features give equal Q, and permuting the
        features of two actions permutes their Q."""
        ag = build()
        h = torch.randn(3, 4, ag.hidden)
        feat = torch.randn(3, 4, 5, len(ag.look_ks) + 2)
        q = ag.q_mlp(torch.cat([h.unsqueeze(2).expand(3, 4, 5, ag.hidden), feat], -1)).squeeze(-1)
        perm = [0, 2, 1, 4, 3]
        qp = ag.q_mlp(torch.cat([h.unsqueeze(2).expand(3, 4, 5, ag.hidden), feat[:, :, perm]], -1)).squeeze(-1)
        self.assertTrue(torch.allclose(qp, q[:, :, perm], atol=1e-6))
        same = feat[:, :, :1].expand(3, 4, 5, feat.shape[-1])
        qs = ag.q_mlp(torch.cat([h.unsqueeze(2).expand(3, 4, 5, ag.hidden), same], -1)).squeeze(-1)
        self.assertTrue(torch.allclose(qs, qs[:, :, :1].expand_as(qs), atol=1e-6))

    def test_locality(self):
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        bad = dict(obs, pos=torch.zeros(2, N, 2))
        with self.assertRaises(ValueError):
            ag.forward_step(bad, ag.init_state(obs['alive']), [], 0.7)

    def test_gradients_reach_every_part(self):
        from dycon_mag2.agent import mag2_losses
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        with torch.no_grad():
            ag.f_A[2].weight.normal_(0, 0.1)
            ag.f_W[2].weight.normal_(0, 0.1)
            ag.f_u[2].weight.normal_(0, 0.1)
        st = ag.init_state(obs['alive'])
        with torch.no_grad():
            _, st, msgs, _ = ag.forward_step(obs, st, [], 0.7)
            _, st, msgs2, _ = ag.forward_step(obs, st, [msgs], 0.7)
        ag.collect = True
        q, st2, m3, _ = ag.forward_step(obs, st, [msgs, msgs2], 0.7)
        ag.forward_step(obs, st2, [msgs2, m3], 0.7)
        b = dict(alive=obs['alive'].unsqueeze(1).expand(2, 2, N), intent_label=torch.zeros(2, N, dtype=torch.long),
                 r_ind=torch.ones(2, 2, N))
        l_field, l_int, _ = mag2_losses(ag, b)
        self.assertTrue(math.isfinite(float(l_field)))
        (q.pow(2).sum() + l_field + l_int).backward()
        for name, prm in (('f_A', ag.f_A[0].weight), ('f_W', ag.f_W[0].weight), ('tau', ag.theta_tau),
                          ('q_mlp', ag.q_mlp[0].weight), ('gru', ag.rnn.weight_hh),
                          ('encoder', ag.encoder.agent_encode.weight)):
            self.assertIsNotNone(prm.grad, name)
            self.assertGreater(float(prm.grad.abs().sum()), 0.0, name)

    def test_depletion_gradient(self):
        """f_rho gets a gradient once teammates' claim rows are held."""
        cfg = cfg_of()
        obs = env_obs(cfg)
        ag = build(cfg)
        _, st, hist, _ = run(ag, obs, 3)
        ag.zero_grad()
        q, _, _, aux = ag.forward_step(obs, {k: v.detach() for k, v in st.items()}, hist, 0.7)
        if float((st['known'] * st['hc']).sum()) == 0:
            self.skipTest('no teammate row held in this sample')
        aux['V'].sum().backward()
        self.assertIsNotNone(ag.f_rho[0].weight.grad)


class TestRecorder(unittest.TestCase):

    def test_individual_rewards(self):
        r = individual_rewards(np.array([2, 0, 4, -1, 3]), np.array([[0.1, 0.7, 0.3, 0.5]] * 5), np.ones(5))
        self.assertTrue(np.allclose(r, [7.0, 1.0, 4.0, 0.0, 3.0]))
        r = individual_rewards(np.array([2]), np.array([[0.1, 0.7, 0.3, 0.5]]), np.zeros(1))
        self.assertEqual(float(r[0]), 0.0)

    def test_windows_have_r_ind_and_are_compact(self):
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build as mbuild, dims_from_obs
        from dycon.rollout import WindowRecorder
        from dycon.train import derived
        cfg = cfg_of()
        venv = VecEnv(cfg, 2, 1)
        obs = venv.reset()
        method = mbuild(cfg, dims_from_obs(obs, cfg), train=True)
        rec = WindowRecorder(2, derived(cfg).window, method.dycon, cfg.obs.mode, None)
        method.policy.reset(obs)
        rec.reset()
        wins = []
        for t in range(30):
            a, r = method.policy.act(obs, 1.0, 1.0)
            nobs, rew, _, _ = venv.step(a)
            rec.add(obs, a, rew, record=r)
            wins += rec.windows(t)
            obs = nobs
        self.assertTrue(wins)
        w = wins[0]
        self.assertEqual(w['r_ind'].dtype, np.float32)
        self.assertEqual(w['r_ind'].shape[0], derived(cfg).window)
        self.assertEqual(w['hist_psi'].dtype, np.float16)
        self.assertEqual(w['s0_jseed'].dtype, np.float32)


class TestSmoke(unittest.TestCase):

    def test_train_smoke(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load(CONFIG.read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon_mag2.train', '--tag', 'mag2_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1500', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1500)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            want = {'q_loss', 'field_loss', 'int_loss'}
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in want]
            self.assertEqual({r['tag'] for r in rows}, want)
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))


if __name__ == '__main__':
    unittest.main()
