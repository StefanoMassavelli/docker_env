"""DyCon v4.2 tests: v42 consensus on v4's explicit jobs (dycon42/explicit.py, user 2026-12-13); since 2026-12-17 also
the belief-row, strategy-matrix and intent-label tests of the archived test_v42_latent.py / DyCon_Mag1.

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

import numpy as np   # noqa: E402
import torch   # noqa: E402

from dycon42.install import install   # noqa: E402
install()
from dycon4 import tasks   # noqa: E402
from dycon42 import belief   # noqa: E402
from dycon42.tests.common import DIMS, N, env_obs, linked, run   # noqa: E402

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

    def test_archived_configs_refused(self):
        """v4.2-latent and v5-only configs are archived with v5 (user 2026-12-17): clear errors, no silent fallback."""
        from dycon import learner
        with self.assertRaisesRegex(ValueError, 'archived with v5'):
            build(cfg_of(v42=dict(jobs='latent')))
        with self.assertRaisesRegex(ValueError, 'v5 is archived'):
            learner.DyConAgent(cfg_of(v42=dict(enabled=False)), DIMS)

    def test_child_rewrite_maps_archived_v5_prefix(self):
        from dycon42.install import rewrite_cmd
        for pre in ('dycon', 'dycon4', 'dycon5'):                         # old launch.json files used dycon5.X
            self.assertEqual(rewrite_cmd(['py', '-m', pre + '.final_eval']), ['py', '-m', 'dycon42.final_eval'])
        self.assertEqual(rewrite_cmd(['py', '-m', 'dycon5.dashboard']), ['py', '-m', 'dycon5.dashboard'])

    def test_refusals(self):
        for over in (dict(v4=dict(lambda_job=0.1)), dict(assumptions=dict(d_psi=46)), dict(model=dict(n_roles=8))):
            with self.assertRaises(ValueError):
                build(cfg_of(**over))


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
                held = np.array([[z['B_job'][t, 1, i, i] >= 0 for i in range(z['alive'].shape[1])] for t in range(12)])
                self.assertTrue(np.all(diag[alive & held] == 1.0))              # an expired claim leaves the own best job
                self.assertTrue(held[:5][alive[:5]].all())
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


class TestLabels(unittest.TestCase):
    """Intent labels and the delayed window push (from the deleted DyCon_Mag1 tests, user 2026-12-17)."""

    def test_intent_labels_and_delayed_windows(self):
        from dycon import rollout
        from dycon42.install import intent_labels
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
