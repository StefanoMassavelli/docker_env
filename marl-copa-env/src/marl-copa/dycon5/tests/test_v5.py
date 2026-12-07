"""DyCon v5 (user, 2026-12-07): entity-based (EB) and fully latent (FL) jobs on the v4 machinery.

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon5/tests -t .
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

try:
    import torch
    HAS_TORCH = True
except ImportError:      # pragma: no cover
    HAS_TORCH = False

if HAS_TORCH:
    from dycon5.install import install
    install()
    from dycon4 import tasks
    from dycon5 import jobs

N = 6
DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)


def cfg_of(mode, **over):
    from dycon.config import load
    path = ROOT / 'dycon5' / 'config' / ('v5_eb.yaml' if mode == 'entity' else 'v5_fl.yaml')
    return load(path, dict(dict(device='cpu'), **over))


def env_obs(cfg, steps=5, B=2):
    from dycon.env.vec_env import VecEnv
    from dycon.rollout import local_view, to_torch
    venv = VecEnv(cfg, B, 0, in_process=True)
    obs = venv.reset()
    for _ in range(steps):
        obs, _, _, _ = venv.step(torch.randint(0, 5, (B, N)).numpy())
    venv.close()
    return local_view(to_torch(obs, 'cpu'), cfg.obs.mode)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestJobLayer(unittest.TestCase):

    def test_eb_targets_are_slot_positions(self):
        """EB: with a known map every slot's target is its remembered position; unknown slots are unavailable."""
        B = 1
        M = tasks.init_map(B, N, 'cpu')
        own = torch.zeros(B, N, 2)
        for k, xy in ((1, (0.4, 0.2)), (7, (-0.6, 0.5))):          # a red resource and the invader known by everyone
            M[..., k, tasks.F_INFO] = 1
            M[..., k, tasks.F_PRES] = 1
            M[..., k, tasks.F_X:tasks.F_Y + 1] = torch.tensor(xy)
        M[..., 0, tasks.F_INFO] = 1                                  # home
        M[..., 0, tasks.F_PRES] = 1
        tau, pos = jobs.slot_taus(M, own)
        self.assertTrue(torch.allclose(tau[0, 0, 1, :2], torch.tensor([0.4, 0.2])))
        self.assertTrue(torch.allclose(tau[0, 0, 7, :2], torch.tensor([-0.6, 0.5])))
        A = jobs.availability('entity', M, N, 8)
        self.assertEqual(A[0, 0, 0].tolist(), [1, 1, 0, 0, 0, 0, 0, 1])   # home, slot 1, invader
        f = jobs.features('entity', M, torch.zeros(B, N, N, tasks.D_PSI), 8)
        self.assertEqual(tuple(f.shape), (B, N, N, 8, jobs.N_FEAT_EB))

    def test_fl_decoder_points_to_known_entries_and_learns(self):
        """FL: the pointer only picks entries the agent knows; the straight-through path carries a gradient."""
        torch.manual_seed(0)
        dec = jobs.LatentDecoder(128, 5)
        B = 2
        M = tasks.init_map(B, N, 'cpu')
        M[..., 0, tasks.F_INFO] = 1
        M[..., 0, tasks.F_PRES] = 1
        M[..., 3, tasks.F_INFO] = 1
        M[..., 3, tasks.F_PRES] = 1
        M[..., 3, tasks.F_X:tasks.F_Y + 1] = torch.tensor([0.5, -0.5])
        e = torch.randn(B, N, 128, requires_grad=True)
        tau, target = dec(e, M, torch.zeros(B, N, 2))
        self.assertEqual(tuple(tau.shape), (B, N, 5, 5))
        known = {(0.0, 0.0), (0.5, -0.5)}
        for xy in target.reshape(-1, 2).tolist():
            self.assertIn((round(xy[0], 4), round(xy[1], 4)), known)
        tau[..., 0].sum().backward()                                # x of the target (x + y would cancel here)
        self.assertGreater(float(dec.q.weight.grad.abs().sum()), 0.0)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestAgent(unittest.TestCase):

    def test_both_modes_forward_and_refusals(self):
        from dycon5.agent import V5Agent, check_config
        for mode, m in (('entity', 8), ('latent', 5)):
            with self.subTest(mode=mode):
                cfg = cfg_of(mode)
                obs = env_obs(cfg)
                torch.manual_seed(0)
                ag = V5Agent(cfg, DIMS)
                st = ag.init_state(obs['alive'])
                q, st2, msgs, aux = ag.forward_step(obs, st, [], 0.7)
                B = obs['alive'].shape[0]
                self.assertEqual(tuple(q.shape), (B, N, 5))
                self.assertEqual(tuple(aux['P'].shape), (B, N, N, m))
                self.assertTrue(torch.isfinite(q).all())
                avail = jobs.availability(mode, st2['map'], N, m)
                self.assertEqual(float((aux['P'] * (1 - avail)).abs().max()), 0.0)   # unavailable jobs: P = 0
                job = aux['job'][obs['alive'] > 0]
                self.assertTrue(((job >= 0) & (job < m)).all())
        with self.assertRaises(ValueError):
            check_config(cfg_of('entity', model={'n_roles': 5}))                     # EB needs 8 jobs (slots)
        with self.assertRaises(ValueError):
            check_config(cfg_of('latent', v5={'job_mode': 'roles'}))

    def test_factory_and_strategy_names(self):
        from dycon import learner
        from dycon.strategy import job_names
        from dycon5.agent import V5Agent
        cfg = cfg_of('latent')
        self.assertIsInstance(learner.DyConAgent(cfg, DIMS), V5Agent)
        self.assertIsNone(job_names(cfg))                                            # unnamed jobs: no v4 labels
        from dycon5.install import rewrite_cmd
        self.assertEqual(rewrite_cmd(['py', '-m', 'dycon4.final_eval']), ['py', '-m', 'dycon5.final_eval'])
        self.assertEqual(rewrite_cmd(['py', '-m', 'dycon.train']), ['py', '-m', 'dycon5.train'])

    def test_speed_against_v4(self):
        """The job-mode switch does not slow the step: v5 forward time within 1.5x of v4 on the CPU (loose bound)."""
        from dycon4.agent import V4Agent
        from dycon5.agent import V5Agent
        from dycon4.install import V4_CONFIG
        from dycon.config import load
        cfg4 = load(V4_CONFIG, {'device': 'cpu'})
        obs = env_obs(cfg4, B=8)
        times = {}
        for name, ag in (('v4', V4Agent(cfg4, DIMS)), ('eb', V5Agent(cfg_of('entity'), DIMS)),
                         ('fl', V5Agent(cfg_of('latent'), DIMS))):
            st = ag.init_state(obs['alive'])
            with torch.no_grad():
                ag.forward_step(obs, st, [], 0.7)
                t0 = time.perf_counter()
                for _ in range(10):
                    ag.forward_step(obs, st, [], 0.7)
            times[name] = time.perf_counter() - t0
        self.assertLess(times['eb'], 1.5 * times['v4'], times)
        self.assertLess(times['fl'], 1.5 * times['v4'], times)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestEndToEnd(unittest.TestCase):

    def test_train_both_modes(self):
        """A short CPU training of each mode: the learner (TD + job loss) runs and the losses are finite."""
        import yaml
        for mode, name in (('entity', 'v5_eb.yaml'), ('latent', 'v5_fl.yaml')):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                conf = yaml.safe_load((ROOT / 'dycon5' / 'config' / name).read_text())
                conf['training'] = dict(batch_size=16, buffer_size=2000)
                (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
                out = tmp / 'run'
                cmd = [sys.executable, '-B', '-m', 'dycon5.train', '--tag', 'v5_unittest', '--device', 'cpu',
                       '--seed', '1001', '--total_steps', '1200', '--n_envs', '2', '--checkpoint-every', '1000',
                       '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
                res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
                self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
                with (out / 'metrics.csv').open() as f:
                    rows = [r for r in csv.DictReader(f) if r['tag'] in ('q_loss', 'job_loss')]
                self.assertTrue(rows and all(math.isfinite(float(r['value'])) for r in rows))
                self.assertIn('job_loss', {r['tag'] for r in rows})


if __name__ == '__main__':
    unittest.main()
