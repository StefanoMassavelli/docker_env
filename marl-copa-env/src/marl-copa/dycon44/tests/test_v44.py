"""DyCon v4.4 tests (user 2026-12-19): observation-only messages, the map written from them, map + observation encoder.

Run inside the container, from /root/marl-copa:  python3 -B -m unittest dycon44.tests.test_v44
"""
import csv
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch   # noqa: E402

from dycon44.install import install   # noqa: E402
install()
from dycon4 import tasks   # noqa: E402
from dycon42.tests.common import DIMS, N, env_obs, linked, run   # noqa: E402
from dycon44.agent import V44LearnedAgent, V44RuleAgent, observe_reported   # noqa: E402

CFG = ROOT / 'dycon44' / 'config'
ARMS = {'rule': V44RuleAgent, 'learned': V44LearnedAgent}


def cfg_of(arm='rule', **over):
    from dycon.config import load
    return load(CFG / ('v44_%s.yaml' % arm), dict(dict(device='cpu'), **over))


def build(arm='rule', **over):
    from dycon import learner
    torch.manual_seed(0)
    cfg = cfg_of(arm, **over)
    return learner.DyConAgent(cfg, DIMS), cfg


class TestReported(unittest.TestCase):
    """observe_reported on hand-built maps: receiver 0, senders 1 and 2."""

    def setUp(self):
        self.prm = tasks.MapParams.from_cfg(cfg_of())
        self.alive = torch.ones(1, 3)
        self.M = torch.zeros(1, 3, tasks.N_LM, tasks.MAP_FIELDS)
        self.S = torch.zeros(1, 3, tasks.N_LM, tasks.MAP_FIELDS)               # the senders' sightings of the step
        self.pos = torch.tensor([[[5., 5.], [5., 5.], [5., 5.]]])               # far from everything
        self.direct = torch.zeros(1, 3, 3)
        self.direct[0, 0, 1:] = 1

    def out(self, delay=0):
        psi = tasks.psi_from_map(self.pos, torch.zeros(1, 3, tasks.N_HOLD), self.S, self.prm)
        return observe_reported(self.M, psi, self.direct, torch.tensor([delay]), self.prm, self.alive)

    @staticmethod
    def entry(x, y, age, pres=1.):
        return torch.tensor([1., pres, x, y, age])

    def test_sighting_enters_at_age_delay(self):
        self.S[0, 1, 2] = self.entry(.3, .4, 0.)
        for d in (0, 1, 2):
            M = self.out(d)
            self.assertTrue(torch.allclose(M[0, 0, 2], self.entry(.3, .4, float(d))))
            self.assertEqual(float(M[0, 1:].abs().sum()), 0.0)                  # nobody else heard the sender

    def test_never_older_and_own_wins_ties(self):
        self.S[0, 1, 2] = self.entry(.3, .4, 0.)
        for held_age, taken in ((0., False), (1., False), (2., True)):          # a report of age 1
            self.M[0, 0, 2] = self.entry(.1, .1, held_age)
            want = self.entry(.3, .4, 1.) if taken else self.entry(.1, .1, held_age)
            self.assertTrue(torch.allclose(self.out(1)[0, 0, 2], want), held_age)

    def test_seen_empty_clears_and_a_sighting_beats_it(self):
        self.M[0, 0, 3] = self.entry(.5, .5, 4.)
        self.pos[0, 1] = torch.tensor([.5, .5])                                 # sender 1 stands there, sees nothing
        self.assertTrue(torch.allclose(self.out()[0, 0, 3], self.entry(.5, .5, 0., pres=0.)))
        self.S[0, 2, 3] = self.entry(.5, .5, 0.)                                # sender 2 reports it
        self.assertTrue(torch.allclose(self.out()[0, 0, 3], self.entry(.5, .5, 0.)))

    def test_far_sender_clears_nothing(self):
        self.M[0, 0, 3] = self.entry(.5, .5, 4.)
        self.assertTrue(torch.equal(self.out(), self.M))

    def test_delayed_invader_is_advanced_and_looked_for_where_it_was(self):
        v, k = self.prm.speed, tasks.INVADER
        self.S[0, 1, k] = self.entry(.8, 0., 0.)
        self.assertTrue(torch.allclose(self.out(2)[0, 0, k], self.entry(.8 - 2 * v, 0., 2.)))
        self.S.zero_()
        self.M[0, 0, k] = self.entry(.8, 0., 5.)                                # predicted now; two steps ago .8 + 2 v
        self.pos[0, 1] = torch.tensor([.8 + 2 * v + self.prm.view - 1e-3, 0.])
        self.assertEqual(float(self.out(2)[0, 0, k, tasks.F_PRES]), 0.0)
        self.assertEqual(float(self.out(0)[0, 0, k, tasks.F_PRES]), 1.0)        # out of its view at the entry's place now


class TestV44Agent(unittest.TestCase):

    def test_build_and_step_both_arms(self):
        for arm, cls in ARMS.items():
            ag, cfg = build(arm)
            self.assertIsInstance(ag, cls)
            self.assertEqual(hasattr(ag, 'delta'), arm == 'learned')
            obs = env_obs(cfg)
            self.assertEqual(obs['links'].shape[1], 4)                          # 1 observation + 3 claim rounds
            st, hist = ag.init_state(obs['alive']), []
            for _ in range(3):
                q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.5)
                hist = (hist + [msgs])[-2:]
            self.assertEqual(len(msgs), 4)
            self.assertTrue(torch.isfinite(q).all())
            self.assertTrue(bool((aux['rounds'] == 3).all()))
            q.sum().backward()
            self.assertGreater(float(ag.encoder.map_encode.weight.grad.abs().sum()), 0)

    def test_messages_hold_only_this_steps_sightings(self):
        """A remembered entry never leaves the agent; the claim messages carry no landmark at all."""
        for arm in ARMS:
            ag, cfg = build(arm)
            obs = linked(env_obs(cfg))
            st = ag.init_state(obs['alive'])
            st['map'][:, :, 1:7] = torch.tensor([1., 1., 9., 9., 3.])            # remembered, far away
            _, new, msgs, _ = ag.forward_step(obs, st, [], 0.5)
            self.assertTrue(bool((new['map'][:, :, 1:7, tasks.F_X] == 9).any()))
            sent = tasks.map_from_psi(msgs[0]['psi'][..., :tasks.D_PSI], ag.prm)
            seen = obs['m'][:, :, N:N + tasks.N_LM] * obs['alive'].unsqueeze(-1)
            self.assertTrue(torch.equal(sent[..., 1:, tasks.F_INFO], seen[..., 1:]))
            self.assertFalse(bool((sent[..., tasks.F_X] == 9).any()))
            self.assertEqual(float(msgs[0]['L'].abs().sum()), 0.0)
            for msg in msgs[1:]:
                self.assertEqual(float(msg['psi'][..., 2 + tasks.N_HOLD:tasks.D_PSI].abs().sum()), 0.0)
                self.assertTrue(torch.equal(msg['psi'][..., :2], msgs[0]['psi'][..., :2]))

    def test_full_links_give_everybody_every_sighting(self):
        ag, cfg = build()
        obs = linked(env_obs(cfg))
        _, st, _ = run(ag, obs, steps=1)
        any_seen = (obs['m'][:, :, N:N + tasks.N_LM] * obs['alive'].unsqueeze(-1)).amax(1, keepdim=True)
        got = st['map'][..., tasks.F_INFO]
        self.assertTrue(torch.equal(got[..., 1:], (any_seen * obs['alive'].unsqueeze(-1))[..., 1:]))
        self.assertGreater(float(any_seen[..., 1:].sum()), 0)

    def test_the_encoder_reads_the_map(self):
        """A remembered, unseen landmark and a teammate's report both reach e; without them e is unchanged."""
        ag, cfg = build()
        obs = env_obs(cfg)
        obs = dict(obs, links=torch.zeros_like(obs['links']), delay=torch.zeros_like(obs['delay']),
                   m=obs['m'].clone())
        obs['m'][:, :, N + 1] = 0                                               # nobody sees resource 1
        st = ag.init_state(obs['alive'])
        mem = {k: v.clone() for k, v in st.items()}
        mem['map'][:, 0, 1] = torch.tensor([1., 1., 9., 9., 3.])
        e0, e1 = ag.forward_step(obs, st, [], .5)[3]['e'], ag.forward_step(obs, mem, [], .5)[3]['e']
        self.assertGreater(float((e0[:, 0] - e1[:, 0]).abs().max()), 0)
        self.assertTrue(torch.equal(e0[:, 1:], e1[:, 1:]))
        obs['m'][:, 1, N + 1] = 1                                               # agent 1 sees it and tells agent 0
        hear = dict(obs, links=obs['links'].clone())
        hear['links'][:, 0, 0, 1] = 1
        e2 = ag.forward_step(hear, st, [], .5)[3]['e']
        self.assertGreater(float((e0[:, 0] - e2[:, 0]).abs().max()), 0)

    def test_no_map_is_merged_in_the_claim_rounds(self):
        """Without the observation round's links, a teammate's sighting never arrives (one hop, round 0 only)."""
        ag, cfg = build()
        obs = linked(env_obs(cfg))
        obs['links'][:, 0] = 0
        _, st, _ = run(ag, obs, steps=1)
        own = obs['m'][:, :, N:N + tasks.N_LM] * obs['alive'].unsqueeze(-1)
        self.assertTrue(torch.equal(st['map'][..., 1:, tasks.F_INFO], own[..., 1:]))

    def test_refusals(self):
        for over, msg in ((dict(v4=dict(share_map=True)), 'share_map'), (dict(v44=dict(consensus='x')), 'v44.consensus'),
                          (dict(consensus=dict(K=0)), 'consensus.K')):
            with self.assertRaisesRegex(ValueError, msg):
                build(**over)

    def test_child_rewrite(self):
        from dycon44.install import rewrite_cmd
        for pre in ('dycon', 'dycon4', 'dycon42', 'dycon43'):
            self.assertEqual(rewrite_cmd(['py', '-m', pre + '.train']), ['py', '-m', 'dycon44.train'])


class TestMapQuality(unittest.TestCase):

    def test_counts_on_a_hand_built_map(self):
        """One agent: a right entry, a misplaced one, a stale one, a right "gone", three unknown (two of them exist)."""
        from dycon44.map_quality import counts, ratios
        pos = torch.zeros(8, 2)
        exists = torch.tensor([1., 1., 1., 0., 0., 1., 1., 0.])
        M = torch.zeros(2, 8, 5)
        M[0, 1] = torch.tensor([1., 1., .01, 0., 2.])
        M[0, 2] = torch.tensor([1., 1., .3, 0., 2.])
        M[0, 3] = torch.tensor([1., 1., 0., 0., 9.])
        M[0, 4] = torch.tensor([1., 0., 0., 0., 1.])
        r = ratios(counts(M, torch.tensor([1., 0.]), pos, exists))
        for k, v in dict(coverage=2 / 4, correct=2 / 4, stale=1 / 3, pos_err=.31 / 2).items():
            self.assertAlmostEqual(r[k], v, places=5, msg=k)


class TestV44Smoke(unittest.TestCase):

    def test_train_smoke(self):
        """dycon44.train end to end for both arms, CPU, 1500 env steps, output in a temporary folder."""
        import yaml
        for arm in ARMS:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                conf = yaml.safe_load((CFG / ('v44_%s.yaml' % arm)).read_text())
                conf['training'] = dict(batch_size=16, buffer_size=2000)
                conf['strategy_matrix'] = False
                (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
                out = tmp / 'run'
                cmd = [sys.executable, '-B', '-m', 'dycon44.train', '--tag', 'v44_unittest', '--device', 'cpu',
                       '--seed', '1001', '--total_steps', '1500', '--n_envs', '2', '--checkpoint-every', '1000',
                       '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
                res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1500,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
                self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
                want = {'q_loss', 'job_loss', 'pred_loss', 'int_loss', 'rounds_used'}
                want |= {'cons_disagree', 'diam_gt_K'} if arm == 'rule' else set()
                with (out / 'metrics.csv').open() as f:
                    rows = [r for r in csv.DictReader(f) if r['tag'] in want]
                self.assertEqual({r['tag'] for r in rows}, want)
                self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))


if __name__ == '__main__':
    unittest.main()
