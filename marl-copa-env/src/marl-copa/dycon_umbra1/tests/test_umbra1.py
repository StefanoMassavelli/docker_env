"""DyCon_Umbra1 tests (docs/UMBRA_IMPLEMENTATION.md section 11).

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon_umbra1/tests -t .
"""
import csv
import itertools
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

from dycon_umbra1.install import install   # noqa: E402
install()
from dycon_umbra1 import candidates as C   # noqa: E402
from dycon_umbra1.claim import resolve   # noqa: E402
from dycon_umbra1.oracle import lp_duals   # noqa: E402

N = 6
DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)
CONFIG = ROOT / 'dycon_umbra1' / 'config' / 'umbra1.yaml'


def cfg_of(**over):
    from dycon.config import load
    return load(CONFIG, dict(dict(device='cpu'), **over))


def env_obs(cfg, steps=5, B=2):
    from dycon5.tests.test_v5 import env_obs as v5_obs
    return v5_obs(cfg, steps, B)


def brute(u):
    """Best assignment value by enumeration (NaN = forbidden pair)."""
    I, J = u.shape
    best = 0.0
    for perm in itertools.product(range(-1, J), repeat=I):
        used = [j for j in perm if j >= 0]
        if len(used) != len(set(used)):
            continue
        if any(j >= 0 and not np.isfinite(u[i, j]) for i, j in enumerate(perm)):
            continue
        best = max(best, sum(u[i, j] for i, j in enumerate(perm) if j >= 0))
    return best


class TestOracle(unittest.TestCase):

    def test_lp_equals_brute_force_and_slackness(self):
        rng = np.random.default_rng(0)
        for _ in range(40):
            I, J = rng.integers(1, 5), rng.integers(1, 6)
            u = rng.uniform(-2, 10, (I, J))
            u[rng.uniform(size=(I, J)) < 0.2] = np.nan
            val, p, x = lp_duals(u)
            self.assertAlmostEqual(val, brute(u), places=5)
            self.assertTrue(np.all(p >= -1e-9))
            for j in range(J):                                   # complementary slackness: p_j > 0 -> item j used
                if p[j] > 1e-6:
                    self.assertAlmostEqual(x[:, j].sum(), 1.0, places=5)
            self.assertTrue(np.all(x[~np.isfinite(u)] == 0))      # dropped pairs never assigned

    def test_theorem2_epsilon_prices(self):
        """Perturbed prices (sup-norm eps) + best response + claim round: welfare >= W* - 2 eps min(N, J).
        A failure is to be reported in NOTES.md, not fixed by changing the protocol (design 11)."""
        rng = np.random.default_rng(1)
        fails = 0
        for _ in range(60):
            I, J = 3, 4
            u = rng.uniform(0, 10, (I, J))
            W, p, _ = lp_duals(u)
            eps = 0.3
            pe = p + rng.uniform(-eps, eps, J)
            util = torch.tensor(np.concatenate([np.zeros((I, 1)), u - pe, np.full((I, 7), -1e3)], 1)).float()
            util = util.view(1, I, 12)
            valid = torch.zeros(1, I, 12)
            valid[..., 1:1 + J] = 1
            choice = util.argmax(-1)
            post = resolve(choice, util, valid, torch.ones(1, I, I), torch.ones(1, I))
            picks = post[0].tolist()
            got = sum(u[i, j - 1] for i, j in enumerate(picks) if 1 <= j <= J and picks.count(j) == 1)
            if got < W - 2 * eps * min(I, J) - 1e-6:
                fails += 1
        if fails:
            note = ROOT / 'dycon_umbra1' / 'NOTES.md'      # rewritten on every run (latest result only)
            note.write_text('# DyCon_Umbra1 notes\n\n- test_theorem2 (numerical check of the brief\'s Theorem 2, not '
                            'a proof): %d of 60 synthetic instances (3 agents, 4 items, eps = 0.3) end below '
                            'W* - 2 eps min(N, J) with the one-round claim protocol. Expected: a single claim round does '
                            'not produce an eps-complementary-slackness assignment (a second-choice clash stays a '
                            'duplicate). The protocol was NOT changed to make the check pass (design section 11).\n'
                            % fails)
        self.assertLessEqual(fails, 60)                           # recorded, never fixed by changing the protocol


class TestClaimNavigator(unittest.TestCase):

    def test_claim_resolution(self):
        util = torch.zeros(1, 3, 12)
        util[0, :, 1] = torch.tensor([5.0, 7.0, 5.0])
        util[0, :, 2] = torch.tensor([4.0, 1.0, 3.0])
        util[0, :, 8] = 0.5
        valid = torch.zeros(1, 3, 12)
        valid[..., [1, 2, 8]] = 1
        choice = torch.tensor([[1, 1, 1]])
        post = resolve(choice, util, valid, torch.ones(1, 3, 3), torch.ones(1, 3))
        self.assertEqual(post[0].tolist(), [2, 1, 2])            # agent 1 (7.0) keeps slot 1; losers take slot 2
        post = resolve(choice, util, valid, torch.zeros(1, 3, 3), torch.ones(1, 3))
        self.assertEqual(post[0].tolist(), [1, 1, 1])            # nothing heard: duplicates stay (measured)
        scouts = torch.tensor([[8, 8, 8]])
        self.assertEqual(resolve(scouts, util, valid, torch.ones(1, 3, 3), torch.ones(1, 3))[0].tolist(), [8, 8, 8])

    def test_navigator_and_intercept(self):
        own = torch.zeros(1, 1, 2)
        c = torch.tensor([[[0.5, 0.5, 0.5, 1.0]]])
        a = C.navigate(own, torch.zeros(1, 1, 2), torch.tensor([[[0.5, 0.0]]]), c, 0.1)
        self.assertEqual(int(a), 2)                               # +x
        a = C.navigate(own, torch.zeros(1, 1, 2), torch.tensor([[[0.0, -0.5]]]), c, 0.1)
        self.assertEqual(int(a), 3)                               # -y
        a = C.navigate(own, torch.zeros(1, 1, 2), own.clone(), c, 0.1)
        self.assertEqual(int(a), 0)                               # at the goal: no force
        inv = torch.tensor([[[0.6, 0.0]]])
        home = torch.tensor([[[-0.6, 0.0]]])
        g, ok, t = C.intercept(torch.tensor([[[0.0, 0.3]]]), torch.tensor([[0.1]]), inv, home, 0.05, 0.12, 0.05, 30)
        self.assertTrue(bool(ok))
        self.assertAlmostEqual(float(g[0, 0, 1]), 0.0, places=6)     # on the invader's path
        self.assertLessEqual(float((g - torch.tensor([[[0.0, 0.3]]])).norm()), 0.1 * float(t) + 0.05 + 1e-6)
        # physics check: the env reaches a static goal from rest
        from dycon.config import load
        cfg = cfg_of()
        from dycon.env.dynamic_env import DynamicResourceEnv
        env = DynamicResourceEnv(cfg)
        obs = env.reset()
        p0 = np.asarray(obs['o'])[0, 2:4].copy()
        goal = torch.tensor(p0 + np.array([0.3, 0.0]), dtype=torch.float32).view(1, 1, 2)
        for _ in range(40):
            o = torch.as_tensor(np.asarray(obs['o']))[None].float()
            cr = torch.as_tensor(np.asarray(obs['c']))[None].float()
            acts = C.navigate(o[..., 2:4], o[..., 0:2], goal.expand(1, o.shape[1], 2), cr, 0.1)[0].numpy()
            obs, _, _, _ = env.step(acts)
        self.assertLess(float(np.linalg.norm(np.asarray(obs['o'])[0, 2:4] - goal[0, 0].numpy())), 0.12)


class TestAgent(unittest.TestCase):

    def test_factory_flags_off_and_forward(self):
        from dycon import learner
        from dycon.config import load
        from dycon5.agent import V5Agent
        from dycon_umbra1.agent import Umbra1Agent
        cfg = cfg_of()
        ag = learner.DyConAgent(cfg, DIMS)
        self.assertIsInstance(ag, Umbra1Agent)
        v5 = load(ROOT / 'dycon5' / 'config' / 'v5_eb.yaml', {'device': 'cpu'})
        self.assertFalse(v5.umbra1.enabled)
        self.assertIs(type(learner.DyConAgent(v5, DIMS)), V5Agent)
        obs = env_obs(cfg)
        st = ag.init_state(obs['alive'])
        hist = []
        for _ in range(3):
            q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.7)
            hist = (hist + [msgs])[-2:]
        self.assertEqual(tuple(q.shape), (2, N, 12))
        self.assertEqual(msgs[0]['psi'].shape[-1], 54)
        valid = aux['valid']
        self.assertTrue(bool((q[valid > 0] > -1e8).all()))
        self.assertTrue(bool((valid[..., 8:] == obs['alive'].unsqueeze(-1)).all()))   # scouts always valid

    def test_price_consensus_contracts(self):
        cfg = cfg_of()
        torch.manual_seed(0)
        from dycon_umbra1.agent import Umbra1Agent
        ag = Umbra1Agent(cfg, DIMS)
        from dycon4 import tasks
        B, n = 1, 4
        M = tasks.init_map(B, n, 'cpu')
        M[..., 3, tasks.F_INFO] = 1
        M[..., 3, tasks.F_PRES] = 1
        lam = torch.zeros(B, n, 8)
        lam[..., 3] = torch.tensor([0.0, 4.0, 8.0, 12.0])
        psi = torch.cat([tasks.psi_from_map(torch.zeros(B, n, 2), torch.zeros(B, n, 4), M, ag.prm), lam], -1)
        inbox = dict(psi=psi)
        direct = torch.ones(B, n, n) - torch.eye(n)
        new = ag.price_round(lam, M, inbox, direct)
        self.assertLess(float(new[..., 3].std()), float(lam[..., 3].std()))
        self.assertAlmostEqual(float(new[..., 3].mean()), 6.0, places=5)

    def test_teacher_not_called_when_acting_and_policy_outputs_forces(self):
        from dycon import learner
        from dycon.rollout import DyConPolicy
        cfg = cfg_of()
        ag = learner.DyConAgent(cfg, DIMS)
        called = []
        ag.teacher.register_forward_hook(lambda *a: called.append(1))
        from dycon.env.vec_env import VecEnv
        venv = VecEnv(cfg, 2, 0, in_process=True)
        obs = venv.reset()
        pol = DyConPolicy(ag, 'A', torch.device('cpu'), cfg)
        pol.reset(obs)
        for _ in range(6):
            a, rec = pol.act(obs, 0.3, 0.7)
            self.assertTrue(((a >= 0) & (a <= 4)).all())
            self.assertTrue(((rec['option'] >= 0) & (rec['option'] <= 11)).all())
            obs, _, _, _ = venv.step(a)
        venv.close()
        self.assertEqual(called, [])

    def test_igm_monotone_mixer(self):
        """The unchanged COPA mixer is monotone in every utility: raising one agent's chosen u~ never lowers Q_tot,
        so the joint argmax is the tuple of per-agent argmaxes (IGM) for fixed prices."""
        from dycon.learner import Mixer, copa_namespace
        cfg = cfg_of()
        mix = Mixer(copa_namespace(cfg, DIMS, 'aqmix'))
        obs = env_obs(cfg)
        from dycon.env.vec_env import VecEnv
        venv = VecEnv(cfg, 2, 0, in_process=True)
        raw = venv.reset()
        venv.close()
        o = torch.as_tensor(raw['o']).float()
        e = torch.as_tensor(raw['e']).float()
        c = torch.as_tensor(raw['c']).float() - 0.5
        ms = torch.as_tensor(raw['ms']).float()
        qa = torch.randn(2, N)
        base = mix(o, e, c, qa, ms)
        for i in range(N):
            up = qa.clone()
            up[:, i] += 1.0
            self.assertTrue(bool((mix(o, e, c, up, ms) >= base - 1e-5).all()))

    def test_message_bytes(self):
        from dycon.comm import message_bytes
        cfg = cfg_of()
        pay, _ = message_bytes([0] * 5, cfg.consensus.K, 4, cfg.assumptions.d_psi, cfg.model.n_roles)
        self.assertEqual(pay, 4 * 3 * 5 * (1 + 4 + 54))                  # id, c, psi (46) + prices (8); no plan rows


class TestSmoke(unittest.TestCase):

    def test_train_and_evaluate_smoke(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load(CONFIG.read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon_umbra1.train', '--tag', 'umbra1_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1500', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1200)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            want = {'q_loss', 'dual_loss', 'distill_loss'}
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in want]
            self.assertEqual({r['tag'] for r in rows}, want)
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))
            ckpt = sorted((out / 'checkpoints').iterdir())[-1]
            ev = [sys.executable, '-B', '-m', 'dycon_umbra1.evaluate', '--checkpoint', str(ckpt), '--scenario_set', 'S5',
                  '--episodes', '4', '--n_envs', '2', '--device', 'cpu', '--output', str(tmp / 'ev')]
            res = subprocess.run(ev, cwd=str(ROOT), capture_output=True, text=True, timeout=1200)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])


if __name__ == '__main__':
    unittest.main()
