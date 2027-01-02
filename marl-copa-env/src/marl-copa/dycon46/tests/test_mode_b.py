"""Observation mode B (onboard sensing, --ego) for every method: a few steps and one learner update, one and three invaders.
Smoke tests only: no method was trained in mode B for the paper ladder (user decision Q23)."""
import unittest
from pathlib import Path

import numpy as np
import torch

from dycon46.install import install

install()

from dycon import config as C                                    # noqa: E402
from dycon.env.scenario import load_set                         # noqa: E402
from dycon.env.vec_env import VecEnv                            # noqa: E402
from dycon.methods import build, dims_from_obs                  # noqa: E402
from dycon.rollout import WindowRecorder                        # noqa: E402
from dycon.scenarios_multi_invader import set_env_for           # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DYCON = ['dycon4/config/v4.yaml', 'dycon4/config/ladder2_radio.yaml', 'dycon4/config/ladder3_gru.yaml',
         'dycon4/config/ladder4_map.yaml', 'dycon4/config/aq_comm.yaml', 'dycon42/config/v42.yaml', 'dycon43/config/v43.yaml',
         'dycon44/config/v44_rule.yaml', 'dycon44/config/v44_learned.yaml', 'dycon45/config/v45.yaml',
         'dycon45/config/v45_local.yaml', 'dycon45/config/v45_goal.yaml',
         'dycon45/config/v45_twin.yaml', 'dycon45/config/v45_hand.yaml',
         'dycon46/config/v46.yaml', 'dycon46/config/v46_goal.yaml', 'dycon46/config/v46_twin.yaml']


class NoLog:
    def add_scalar(self, *args):
        pass


class TestModeB(unittest.TestCase):
    def run_one(self, path, sets, **over):
        cfg = C.load(path, dict({'device': 'cpu', 'obs': {'mode': 'B', 'ego': True},
                                 'training': {'batch_size': 8, 'buffer_size': 500}}, **over))
        sc = load_set(sets)[:2]
        set_env_for(cfg, sc)
        venv = VecEnv(cfg, 2, 1, in_process=True)
        obs = venv.reset(sc)
        torch.manual_seed(0)
        m = build(cfg, dims_from_obs(obs, cfg), train=True)
        if not m.dycon:
            m.learner.args.batch_size = 8
        rec = WindowRecorder(2, 5, m.dycon, 'B')
        rec.reset()
        m.policy.reset(obs)
        for t in range(44):
            a, r = m.policy.act(obs, 0.5, 1.0)
            nobs, rew, _, _ = venv.step(a)
            rec.add(obs, a, rew, record=r if m.dycon else None, m_used=None if m.dycon else r['m_used'])
            for w in rec.windows(t):
                m.push(w)
            obs = nobs
        if sets != 'S5':                                          # training has one invader, several are test only
            return m, obs
        net = m.agent if m.dycon else m.mac
        before = {k: v.clone() for k, v in net.state_dict().items()}
        m.update(1.0, NoLog(), 0)
        after = net.state_dict()
        self.assertTrue(all(torch.isfinite(v).all() for v in after.values()))
        self.assertTrue(any(not torch.equal(before[k], after[k]) for k in before))
        a, _ = m.policy.act(obs, 0.0, 1.0)
        self.assertTrue((np.asarray(a)[obs['alive'] == 0] == 0).all())
        return m, obs

    def test_every_dycon_agent(self):
        for path in DYCON:
            for sets in ('S5', 'S5_inv3'):
                with self.subTest(path=path, sets=sets):
                    self.run_one(ROOT / path, sets)

    def test_copa_and_stock_aqmix(self):
        from dycon.baselines import AgentB
        for method in ('aqmix', 'copa'):
            for sets in ('S5', 'S5_inv3'):
                with self.subTest(method=method, sets=sets):
                    m, obs = self.run_one(None, sets, method=method)
                    self.assertIsInstance(m.mac, AgentB)
                    # the agent sees only its own tracks: hidden tokens and the disc mask change nothing
                    m.policy.reset(obs)
                    a = m.policy.pack(obs)
                    other = dict(obs, ob_tok=obs['ob_tok'] + 0.5 * (1 - obs['ob_mask'][..., None]), m=obs['m'] * 0)
                    ten = lambda o: m.mac.tensorize(o['o'], o['e'], o['c'], m.policy.pack(o), o['ms'])   # noqa: E731
                    h = m.mac.init_hidden(2, a.shape[1])
                    prev = torch.zeros(2, a.shape[1], dtype=torch.long)
                    if m.coach is not None:
                        m.mac.set_team_strategy(torch.zeros(2, a.shape[1], m.ns.coach_hidden_dim))
                    with torch.no_grad():
                        q = [m.mac(*ten(x), h, prev)[0] for x in (obs, other)]
                    self.assertLess(float((q[0] - q[1]).abs().max()), 1e-5)

    def test_config_rules(self):
        with self.assertRaises(ValueError):
            C.load(None, {'method': 'aqmix_full', 'obs': {'mode': 'B'}})


if __name__ == '__main__':
    unittest.main()
