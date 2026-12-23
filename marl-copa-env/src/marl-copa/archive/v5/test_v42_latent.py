"""ARCHIVED 2026-12-17 (user) with v5: DyCon v4.2-latent (v42.jobs: latent, run tr_A_v42_latent). Frozen, not tested;
dycon42 refuses v42.jobs: latent.

DyCon v4.2 tests (docs/DYCON42_FEASIBILITY.md section 5).

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon42/tests -t .
"""
import contextlib
import csv
import io
import json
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

from dycon42.install import install   # noqa: E402
install()
from dycon42 import belief   # noqa: E402

N = 6
DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)
CONFIG = ROOT / 'dycon42' / 'config' / 'v42_latent.yaml'


def cfg_of(**over):
    from dycon.config import load
    return load(CONFIG, dict(dict(device='cpu'), **over))


def env_obs(cfg, steps=5, B=2):
    from dycon5.tests.test_v5 import env_obs as v5_obs
    return v5_obs(cfg, steps, B)


def build(cfg=None):
    from dycon42.agent import V42LatentAgent
    torch.manual_seed(0)
    return V42LatentAgent(cfg or cfg_of(), DIMS)


def linked(obs, delay=0):
    """The observation with every radio link up and no delay (deterministic consensus tests)."""
    o = dict(obs)
    o['links'] = torch.ones_like(obs['links']) * obs['alive'].view(obs['alive'].shape[0], 1, 1, -1) * \
        obs['alive'].view(obs['alive'].shape[0], 1, -1, 1)
    o['delay'] = torch.full_like(obs['delay'], delay)
    return o


def run(ag, obs, steps=3, T_r=0.5):
    st, hist, aux = ag.init_state(obs['alive']), [], None
    for _ in range(steps):
        q, st, msgs, aux = ag.forward_step(obs, st, hist, T_r)
        hist = (hist + [msgs])[-2:]
    return q, st, aux


def cand(*rows):
    """Candidate tensors from rows (p, a, src, ver, age, valid, tieb) -> tuple of [1, C] tensors."""
    cols = list(zip(*rows))
    f = lambda i, dt: torch.tensor([cols[i]], dtype=dt)   # noqa: E731
    return (f(0, torch.float32), f(1, torch.long), f(2, torch.long), f(3, torch.float32), f(4, torch.float32),
            f(5, torch.bool), f(6, torch.float32))


class TestBelief(unittest.TestCase):

    def test_encode_decode_roundtrip(self):
        a = torch.tensor([[2, 0, 4]])
        p = torch.tensor([[0.7, 0.25, 1.0]])
        src = torch.tensor([[1, 3, 0]])
        ver = torch.tensor([[0.0, 2.0, 1.0]])
        valid = torch.tensor([[True, True, False]])
        C = belief.encode(a, p, src, ver, valid, 5)
        self.assertEqual(C.shape, (1, 3, 7))
        a2, p2, s2, v2, ok = belief.decode(C, 5)
        self.assertEqual(ok.tolist(), [[True, True, False]])
        self.assertEqual(a2[0, :2].tolist(), [2, 0])
        self.assertTrue(torch.allclose(p2[0, :2], p[0, :2]))
        self.assertEqual(s2[0].tolist(), [1, 3, -1])
        self.assertEqual(v2[0, :2].tolist(), [0.0, 2.0])

    def test_max_wins_and_age_discount(self):
        # (p, a, src, ver, age, valid, tieb): the most certain claim wins ...
        a, p, src, ver, age, ok = belief.fuse(*cand((0.4, 1, 0, 0, 0, 1, 0.1), (0.8, 3, 2, 0, 0, 1, 0.2)), gamma=0.9)
        self.assertEqual((int(a), int(src)), (3, 2))
        # ... after the age discount: 0.8 * 0.9**3 = 0.58 < 0.6
        a, p, src, *_ = belief.fuse(*cand((0.6, 1, 0, 0, 0, 1, 0.1), (0.8, 3, 2, 0, 3, 1, 0.2)), gamma=0.9)
        self.assertEqual(int(a), 1)
        self.assertAlmostEqual(float(p), 0.6, places=6)                 # the stored certainty is not discounted

    def test_ties_go_to_priority_and_invalid_is_ignored(self):
        a, _, src, *_ = belief.fuse(*cand((0.5, 1, 0, 0, 0, 1, 0.3), (0.5, 2, 1, 0, 0, 1, 0.7)), gamma=0.9)
        self.assertEqual(int(src), 1)
        a, _, src, _, _, ok = belief.fuse(*cand((0.9, 1, 0, 0, 0, 0, 0.3), (0.2, 2, 1, 0, 0, 1, 0.7)), gamma=0.9)
        self.assertEqual((int(a), bool(ok)), (2, True))
        *_, ok = belief.fuse(*cand((0.9, 1, 0, 0, 0, 0, 0.3), (0.2, 2, 1, 0, 0, 0, 0.7)), gamma=0.9)
        self.assertFalse(bool(ok))

    def test_freshest_claim_of_a_claimant_replaces_its_older_one(self):
        # claimant 2 changed its mind: its newer claim (ver 2) replaces the older, more certain one (ver 0) ...
        a, p, src, ver, *_ = belief.fuse(*cand((0.9, 1, 2, 0, 0, 1, 0.5), (0.4, 3, 2, 2, 0, 1, 0.5),
                                               (0.3, 4, 1, 0, 0, 1, 0.1)), gamma=0.9)
        self.assertEqual((int(a), int(src), float(ver)), (3, 2, 2.0))
        # ... and an older step (age 1) loses to the same claimant's fresh claim whatever the version
        a, *_ = belief.fuse(*cand((0.9, 1, 2, 3, 1, 1, 0.5), (0.4, 3, 2, 0, 0, 1, 0.5)), gamma=0.9)
        self.assertEqual(int(a), 3)


class TestAgent(unittest.TestCase):

    def test_factory_state_and_shapes(self):
        from dycon import learner
        from dycon42.agent import V42_STATE_KEYS, V42LatentAgent
        cfg = cfg_of()
        ag = learner.DyConAgent(cfg, DIMS)
        self.assertIsInstance(ag, V42LatentAgent)
        self.assertEqual(learner.STATE_KEYS, V42_STATE_KEYS)
        obs = env_obs(cfg)
        q, st, aux = run(ag, obs)
        B = obs['alive'].shape[0]
        self.assertEqual(q.shape, (B, N, 5))
        self.assertEqual(st['L'].shape, (B, N, N, 7))                      # [p * onehot (5); src + 1; ver]
        self.assertEqual(st['cpsi'].shape[-1], 47)
        for k in ('claim_job', 'claim_p', 'claim_src', 'claim_slot'):
            self.assertEqual(aux[k].shape, (B, 2, N, N))
        self.assertEqual(aux['own_soft'].shape, (B, 2, N))
        alive = obs['alive'] > 0
        self.assertTrue(bool((aux['job'][alive] >= 0).all()) and bool((aux['job'][~alive] == -1).all()))
        self.assertTrue(bool((aux['rounds'] >= 1).all()) and bool((aux['rounds'] <= 6).all()))

    def test_diagonal_shown_at_one_and_certainty_independent_of_T_r(self):
        cfg = cfg_of()
        ag = build(cfg)
        obs = linked(env_obs(cfg))
        _, _, a1 = run(ag, obs, T_r=1.0)
        _, _, a2 = run(ag, obs, T_r=0.3)
        self.assertTrue(torch.equal(a1['claim_p'], a2['claim_p']))         # certainty = softmax at T = 1
        self.assertTrue(torch.equal(a1['claim_job'], a2['claim_job']))
        B = obs['alive'].shape[0]
        for b in range(B):
            for i in range(N):
                if obs['alive'][b, i] > 0:
                    self.assertEqual(float(a1['claim_p'][b, 1, i, i]), 1.0)
                    self.assertLess(float(a1['own_soft'][b, 0, i]), 1.0)  # the weight itself is k2 < 1

    def test_directive_decides_the_job_and_every_holder_agrees(self):
        """A teammate surer than the agent about its job decides it (badge source); all holders agree per agent."""
        cfg = cfg_of()
        ag = build(cfg)
        with torch.no_grad():
            ag.pi_self[2].weight.zero_()
            ag.pi_self[2].bias.zero_()                                      # own k2 = 1 / 5
            ag.pi_pred[2].weight.zero_()
            ag.pi_pred[2].bias.copy_(torch.tensor([0.0, 0.0, 0.0, 6.0, 0.0]))   # teammates: job 3 with p ~ 0.99
        obs = linked(env_obs(cfg))
        _, _, aux = run(ag, obs, steps=2)
        for b in range(obs['alive'].shape[0]):
            act = (obs['alive'][b] > 0).nonzero().flatten().tolist()
            for i in act:
                self.assertEqual(int(aux['job'][b, i]), 3)
                self.assertNotEqual(int(aux['claim_src'][b, 1, i, i]), i)   # decided by a teammate
                col = {int(aux['claim_job'][b, 1, k, i]) for k in act}
                self.assertEqual(col, {3})                                  # every holder agrees on agent i

    def test_agreement_per_agent_not_uniform_jobs(self):
        """With all links up, after the rounds every holder holds the same claim about each agent (column), while the
        agents keep different jobs when their own claims are the most certain."""
        cfg = cfg_of()
        ag = build(cfg)
        with torch.no_grad():
            ag.pi_pred[2].weight.zero_()
            ag.pi_pred[2].bias.zero_()                                      # predictions uniform: p = 0.2
            ag.pi_self[2].weight.zero_()
            ag.pi_self[2].bias.zero_()
            ag.pi_self[0].weight.zero_()
            ag.pi_self[0].bias.zero_()
        obs = linked(env_obs(cfg))
        B = obs['alive'].shape[0]
        # own proposals differ per agent: job = slot index mod 5 (through the GRU-free input z_prev)
        st, hist = ag.init_state(obs['alive']), []
        st['z'] = torch.nn.functional.one_hot(torch.arange(N) % 5, 5).float().expand(B, N, 5).clone()
        with torch.no_grad():
            ag.pi_self[0].weight[:5, 256:261] = torch.eye(5) * 10            # z_prev -> hidden units 0..4
            ag.pi_self[2].weight[:, :5] = torch.eye(5) * 5                    # -> own logits: job = previous job
        q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.5)
        for b in range(B):
            act = (obs['alive'][b] > 0).nonzero().flatten().tolist()
            for j in act:
                col = {int(aux['claim_job'][b, 1, k, j]) for k in act}
                self.assertEqual(len(col), 1)
                self.assertEqual(int(aux['job'][b, j]), j % 5)
            self.assertEqual(len({int(aux['job'][b, j]) for j in act}), min(len(act), 5))

    def test_dynamic_rounds_stop_and_fixed_flag(self):
        cfg = cfg_of()
        obs = linked(env_obs(cfg))
        _, _, dyn = run(build(cfg), obs)
        self.assertTrue(bool((dyn['rounds'] < 6).all()))                    # quiescence before the cap
        fixed = cfg_of(v42=dict(fixed_rounds=True), consensus=dict(K=3))
        _, _, fx = run(build(fixed), linked(env_obs(fixed)))
        self.assertTrue(bool((fx['rounds'] == 3).all()))

    def test_K0_knockout(self):
        cfg = cfg_of(consensus=dict(K=0))
        ag = build(cfg)
        obs = env_obs(cfg_of())
        q, st, aux = run(ag, dict(obs, links=obs['links'][:, :0]))
        self.assertEqual(float(aux['rounds'].sum()), 0.0)
        self.assertTrue(torch.isfinite(q).all())

    def test_locality(self):
        """Without links, agent 0's observation does not change any other agent's output."""
        cfg = cfg_of()
        ag = build(cfg)
        obs = env_obs(cfg)
        obs['links'] = torch.zeros_like(obs['links'])
        obs['m'] = obs['m'].clone()
        obs['m'][:, 1:, 0] = 0                                              # nobody else sees agent 0 either
        moved = dict(obs, o=obs['o'].clone())
        moved['o'][:, 0, 2:4] += 0.2
        q1, _, a1 = run(ag, obs, steps=2)
        q2, _, a2 = run(ag, moved, steps=2)
        self.assertTrue(torch.allclose(q1[:, 1:], q2[:, 1:], atol=1e-5))
        self.assertTrue(torch.equal(a1['claim_job'][:, :, 1:], a2['claim_job'][:, :, 1:]))

    def test_losses_reach_every_module(self):
        from dycon42.agent import v42_losses
        cfg = cfg_of()
        ag = build(cfg)
        obs = linked(env_obs(cfg))
        ag.collect = True
        st, hist, qs = ag.init_state(obs['alive']), [], []
        for _ in range(2):
            q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.5)
            hist = (hist + [msgs])[-2:]
            qs.append(q)
        B = obs['alive'].shape[0]
        b = dict(a=torch.zeros(B, 3, N, dtype=torch.long), intent_label=torch.zeros(B, N, dtype=torch.long))
        l_job, l_pred, l_int, acc = v42_losses(ag, b)
        ag.collect = False
        for v in (l_job, l_pred, l_int):
            self.assertTrue(torch.isfinite(v) and float(v) > 0)
        (torch.stack(qs).sum() + l_job + l_pred + l_int).backward()
        for name, mod in (('pi_self', ag.pi_self), ('pi_pred', ag.pi_pred), ('delta', ag.delta[2]),
                          ('decoder', ag.pub.q), ('ctx', ag.ctx_k), ('q_head', ag.q_head), ('encoder', ag.encoder)):
            g = sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
            self.assertGreater(g, 0.0, name)

    def test_refusals(self):
        from dycon42.agent import V42LatentAgent
        for over in (dict(v4=dict(lambda_job=0.1)), dict(assumptions=dict(d_psi=46)), dict(v5=dict(job_mode='entity'),
                                                                                           model=dict(n_roles=8))):
            with self.assertRaises(ValueError):
                V42LatentAgent(cfg_of(**over), DIMS)


class TestStrategy(unittest.TestCase):

    def test_recording_json_and_gif(self):
        from dycon import strategy
        from dycon.methods import build as build_method, dims_from_obs
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.vec_env import stack
        cfg = cfg_of()
        cfg.env.max_steps = 12
        env = DynamicResourceEnv(cfg)
        method = build_method(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = strategy.record_checkpoint(method, cfg, tmp, 1000, ['role %d' % k for k in range(5)])
            with np.load(path) as z:
                for k in ('B_job', 'B_cert', 'B_src', 'B_slot'):
                    self.assertEqual(z[k].shape[:2], (12, 2))
                alive = z['alive']
                diag = np.array([[z['B_cert'][t, 1, i, i] for i in range(z['alive'].shape[1])] for t in range(12)])
                self.assertTrue(np.all(diag[alive] == 1.0))
            d = strategy.load_json(tmp, 1000)
            for k in ('B_job', 'B_cert', 'B_src', 'B_slot', 'own_soft', 'rounds'):
                self.assertIn(k, d)
            out = strategy.export_gif(path, Path(tmp) / 'm.gif')
            from PIL import Image
            with Image.open(out) as im:
                self.assertGreater(im.width, im.height)                         # scene + matrix side by side
                self.assertEqual(getattr(im, 'n_frames', 1), 12)

    def test_v4_recordings_unchanged(self):
        """Legacy recordings (no claim tables) load without the v42 keys."""
        from dycon import strategy
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'strategy'
            d.mkdir()
            np.savez_compressed(d / 'step_000001000.npz', step=np.int64(1000), scenario_id=np.int64(0),
                                role_names=np.array(['a', 'b']), P_own=np.zeros((2, 3, 3, 2), np.float32),
                                D=np.zeros(2, np.float32), alive=np.ones((2, 3), bool), events=np.zeros((0, 3), np.int64))
            out = strategy.load_json(tmp, 1000)
            self.assertNotIn('B_job', out)


class TestSmoke(unittest.TestCase):

    def test_train_smoke_and_evaluate(self):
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
            ckpt = sorted((out / 'checkpoints').iterdir())[-1]
            from dycon42 import evaluate
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(['--checkpoint', str(ckpt), '--scenario_set', 'S5', '--episodes', '1',
                                                '--n_envs', '1', '--device', 'cpu', '--output', str(tmp / 'ev')]), 0)
            summ = json.loads((tmp / 'ev' / 'summary.json').read_text())['sets']['S5']
            self.assertTrue(math.isfinite(summ['M1_reward']['mean']))


if __name__ == '__main__':
    unittest.main()
