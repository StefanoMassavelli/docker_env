"""Tests of the 2026-12-17 v4.2 learned-layer ablation arms (user): noGRU, noMapMem, noMem, noPred, flatCert, noCtxQ, vdn.

Each flag: the default keeps v4.2 as it was (same seeded parameters), and the arm does what its config says.
Run inside the container, from /root/marl-copa:  python3 -B -m unittest dycon42.tests.test_v42_ablations
"""
import sys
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
from dycon42.agent import D_CTX, check_config   # noqa: E402
from dycon42.tests.common import DIMS, env_obs, linked, run   # noqa: E402

CFG = ROOT / 'dycon42' / 'config'
AGENT_ARMS = ('noGRU', 'noMapMem', 'noMem', 'noPred', 'flatCert', 'noCtxQ', 'vdn')


def cfg_of(name, **over):
    from dycon.config import load
    return load(CFG / name, dict(dict(device='cpu'), **over))


def build(name):
    from dycon42.explicit import V42Agent
    torch.manual_seed(0)
    return V42Agent(cfg_of(name), DIMS)


class TestDefaults(unittest.TestCase):

    def test_default_flags(self):
        ag = build('v42.yaml')
        self.assertTrue(ag.predict_teammates)
        self.assertFalse(ag.flat_cert)
        self.assertTrue(ag.q_reads_ctx)
        self.assertEqual(ag.gru_reset_every, 0)
        self.assertEqual(str(cfg_of('v42.yaml').model.mixer), 'aqmix')

    def test_every_arm_has_the_v42_parameters(self):
        """Same seeded initial weights as v4.2 (no module added, removed or reordered)."""
        ref = build('v42.yaml').state_dict()
        for arm in AGENT_ARMS:
            sd = build('v42_%s.yaml' % arm).state_dict()
            self.assertEqual(list(sd), list(ref), arm)
            for k in ref:
                self.assertTrue(torch.equal(sd[k], ref[k]), (arm, k))

    def test_bad_certainty_refused(self):
        cfg = cfg_of('v42.yaml')
        cfg.v42.certainty = 'uniform'
        with self.assertRaises(ValueError):
            check_config(cfg)


def step_with_h(ag, obs, h_scale):
    """One forward step at tstep 3 from a common state whose GRU state h is replaced by ``h_scale * random``."""
    torch.manual_seed(1)
    _, st, _ = run(ag, obs, steps=3)
    st = dict(st, h=h_scale * torch.randn_like(st['h']))
    with torch.no_grad():
        q, new, _, aux = ag.forward_step(obs, st, [], 0.5)
    return q, new['h'], aux['own_logits']


class TestNoGRU(unittest.TestCase):

    def test_h_prev_is_never_read(self):
        """gru_reset_every = 1: q, the new h and the job logits do not depend on the carried h (default: they do)."""
        obs = linked(env_obs(cfg_of('v42_noGRU.yaml')))
        for name, free in (('v42_noGRU.yaml', True), ('v42.yaml', False)):
            ag = build(name)
            a, b = step_with_h(ag, obs, 0.0), step_with_h(ag, obs, 3.0)
            same = all(torch.allclose(x, y) for x, y in zip(a, b))
            self.assertEqual(same, free, name)


class TestNoMap(unittest.TestCase):

    def _map(self, name):
        """Map with home and a red resource (age 0) that nobody sees now, after one observe step."""
        prm = tasks.MapParams.from_cfg(cfg_of(name))
        M = torch.zeros(1, 1, tasks.N_LM, tasks.MAP_FIELDS)
        M[..., tasks.HOME, :2] = 1
        M[..., 1, :2] = 1
        M[..., 1, tasks.F_X] = 0.8
        inp = dict(seen=torch.zeros(1, 1, tasks.N_LM), age=torch.zeros(1, 1, tasks.N_LM),
                   pos=torch.zeros(1, 1, tasks.N_LM, 2), own=torch.zeros(1, 1, 2), home=torch.zeros(1, 1, 2))
        inp['seen'][..., 3] = 1
        inp['pos'][..., 3, 0] = -0.5
        return tasks.observe(M, inp, prm, torch.ones(1, 1))

    def test_only_this_step_survives(self):
        for name in ('v42_noMapMem.yaml', 'v42_noMem.yaml'):
            M = self._map(name)
            self.assertEqual(M[0, 0, :, tasks.F_INFO].tolist(), [1, 0, 0, 1, 0, 0, 0, 0], name)   # home + sighting
        M = self._map('v42.yaml')
        self.assertEqual(M[0, 0, :, tasks.F_INFO].tolist(), [1, 1, 0, 1, 0, 0, 0, 0])            # v4.2 remembers

    def test_agent_map_has_only_fresh_entries(self):
        """Linked, no delay: every known entry is this step's (age 0)."""
        ag = build('v42_noMapMem.yaml')
        _, st, _ = run(ag, linked(env_obs(cfg_of('v42_noMapMem.yaml'))), steps=3)
        M = st['map']
        self.assertTrue(bool((M[..., tasks.F_AGE][M[..., tasks.F_INFO] > 0] == 0).all()))


class TestNoPred(unittest.TestCase):

    def _srcs(self, name):
        ag = build(name)
        _, st, _ = run(ag, linked(env_obs(cfg_of(name))), steps=3)
        _, _, src, _, valid = belief.decode(st['L'], ag.m)
        subj = torch.arange(src.shape[1]).view(1, 1, -1).expand_as(src)
        return src, valid, subj

    def test_every_claim_is_made_by_its_subject(self):
        src, valid, subj = self._srcs('v42_noPred.yaml')
        self.assertTrue(bool(((src == subj) | ~valid).all()))
        src, valid, subj = self._srcs('v42.yaml')
        self.assertTrue(bool(((src != subj) & valid).any()))        # v4.2: predictions of teammates are held

    def test_no_pred_pairs(self):
        ag = build('v42_noPred.yaml')
        ag.collect, ag._stash = True, []
        with torch.enable_grad():
            run(ag, linked(env_obs(cfg_of('v42_noPred.yaml'))), steps=2)
        self.assertEqual(float(sum(s['pred_mask'].sum() for s in ag._stash)), 0.0)
        self.assertEqual(ag.lambda_pred, 0.0)


class TestFlatCert(unittest.TestCase):

    def _p(self, name):
        ag = build(name)
        # every job allowed: with few known resources the mask often leaves one job, whose softmax p is 1 anyway
        ag.job_mask = lambda M, st, own, hold: torch.ones(*own.shape[:2], own.shape[1], ag.m)
        _, st, _ = run(ag, linked(env_obs(cfg_of(name))), steps=3)
        _, p, _, _, valid = belief.decode(st['L'], ag.m)
        return p[valid]

    def test_every_claim_has_p_one(self):
        self.assertTrue(bool((self._p('v42_flatCert.yaml') == 1).all()))
        self.assertTrue(bool((self._p('v42.yaml') < 1).any()))


class TestNoCtxQ(unittest.TestCase):

    def test_q_head_gets_no_ctx(self):
        """The Q-head's ctx columns get no gradient from q (default: they do)."""
        for name, zero in (('v42_noCtxQ.yaml', True), ('v42.yaml', False)):
            ag = build(name)
            obs = linked(env_obs(cfg_of(name)))
            with torch.enable_grad():
                q, _, _ = run(ag, obs, steps=2)
                q.sum().backward()
            g = ag.q_head[0].weight.grad[:, -D_CTX:]
            self.assertEqual(bool((g == 0).all()), zero, name)
            self.assertGreater(float(ag.q_head[0].weight.grad[:, :-D_CTX].abs().sum()), 0.0)


class TestVDN(unittest.TestCase):

    def test_build_and_sum(self):
        from dycon.learner import VDNMixer, build_mixer
        from modules.mixer import Mixer
        self.assertIsInstance(build_mixer(cfg_of('v42.yaml'), DIMS), Mixer)
        mix = build_mixer(cfg_of('v42_vdn.yaml'), DIMS)
        self.assertIsInstance(mix, VDNMixer)
        self.assertEqual(len(list(mix.parameters())), 0)
        qa = torch.tensor([[1.0, 2.0, 4.0]])
        ms = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]])                 # agent 2 inactive
        self.assertEqual(float(mix(None, None, None, qa, ms)), 3.0)

    def test_learner_uses_it_online_and_target(self):
        from dycon.learner import DyConLearner, VDNMixer
        ln = DyConLearner(cfg_of('v42_vdn.yaml'), DIMS)
        self.assertIsInstance(ln.mixer, VDNMixer)
        self.assertIsInstance(ln.target_mixer, VDNMixer)

    def test_bad_mixer_refused(self):
        from dycon.config import load
        with self.assertRaises(ValueError):
            load(CFG / 'v42.yaml', dict(device='cpu', model=dict(mixer='qtran')))


if __name__ == '__main__':
    unittest.main()
