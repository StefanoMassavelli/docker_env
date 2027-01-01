"""Scarce resources, several invaders in both modes, solid agents and the touched-landmark record (2027-01-01)."""
import unittest

import numpy as np

from dycon import config as C
from dycon.env.dynamic_env import DynamicResourceEnv
from dycon.env.multi_invader import MultiInvaderScenario
from dycon.env.scenario import load_set
from dycon.scenarios_multi_invader import set_env_for
from dycon.scenarios_scarce import RETURN_DELAY, derive


def make(scenarios, **env):
    cfg = C.load()
    mode = env.pop('mode', 'A')
    cfg.obs.mode = mode
    set_env_for(cfg, scenarios)
    for k, v in env.items():
        cfg.env[k] = v
    return DynamicResourceEnv(cfg)


def chase(obs, rng, noise=0.1):
    """Scripted policy: free robots go to the nearest live resource, carriers home; some random moves."""
    N = len(obs['alive'])
    act = np.zeros(N, dtype=int)
    for i in range(N):
        live = [k for k in range(1, len(obs['lm_alive'])) if obs['lm_alive'][k] > 0]
        goal = np.zeros(2) if obs['hold'][i] or not live else \
            min((obs['e'][k, :2] for k in live), key=lambda p: np.hypot(*(p - obs['pos'][i])))
        d = goal - obs['pos'][i]
        act[i] = (1 if d[0] < 0 else 2) if abs(d[0]) > abs(d[1]) else (3 if d[1] < 0 else 4)
        if rng.random() < noise:
            act[i] = rng.integers(5)
    return act


def play(env, scenario, steps=145, seed=0):
    rng = np.random.default_rng(seed)
    obs = [env.reset(scenario)]
    info = [[]]
    rew = [0.0]
    for _ in range(steps):
        o, r, _, i = env.step(chase(obs[-1], rng))
        obs.append(o); info.append(i['events']); rew.append(r)
    return obs, info, rew


class TestScarceEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s5 = load_set('S5')[:4]

    def test_one_invader_six_resources_equals_copa(self):
        for sc in self.s5[:3]:
            a = make([sc])
            b = make([sc])
            b_cfg_multi = MultiInvaderScenario(b.n, 1)
            cfg = b.cfg
            cfg.env.scarce = True                                   # the list-based scenario, with all six resources
            b = DynamicResourceEnv(cfg)
            self.assertIs(type(b.scenario), type(b_cfg_multi))
            (oa, ia, ra), (ob, ib, rb) = play(a, sc), play(b, sc)
            self.assertEqual(ra, rb)
            self.assertEqual(ia, ib)
            for x, y in zip(oa, ob):
                for k in x:
                    np.testing.assert_array_equal(x[k], y[k], k)

    def test_four_resources_back_after_fifteen_steps(self):
        picks = 0
        for sc in derive(self.s5):
            on = sc['resources_on']
            self.assertEqual(sorted((k - 1) % 3 for k in on[:3]), [0, 1, 2])
            self.assertIn(on[3], (4, 5, 6))
            env = make([sc])
            obs, _, _ = play(env, sc)
            live = np.stack([o['lm_alive'] for o in obs])
            self.assertEqual(live[0, 1:7].sum(), 4)
            off = [k for k in range(1, 7) if k not in on]
            self.assertEqual(live[:, off].sum(), 0)
            for t, o in enumerate(obs):
                for k in o['touch']:
                    if 1 <= k <= 6:
                        picks += 1
                        seg = live[t:t + RETURN_DELAY + 1, k]
                        self.assertEqual(seg[:RETURN_DELAY].sum(), 0)
                        if len(seg) > RETURN_DELAY:
                            self.assertEqual(seg[RETURN_DELAY], 1)
        self.assertGreater(picks, 20)

    def test_plain_scenario_class_refuses_a_scarce_scenario(self):
        sc = derive(self.s5[:1])[0]
        with self.assertRaises(ValueError):
            make(self.s5[:1]).reset(sc)

    def test_touch_matches_every_event(self):
        for name in ('S5', 'S5_inv3'):
            n = dict(collect=0, catch=0, deliver=0)
            for sc in load_set(name)[:4]:
                obs, info, _ = play(make([sc]), sc)
                for o_prev, o, ev in zip(obs, obs[1:], info[1:]):
                    got = {(e['event'], e['agent_id']) for e in ev if e['event'] in n}
                    for what, i in got:
                        n[what] += 1
                        k = int(o['touch'][i])
                        if what == 'deliver':
                            self.assertEqual(k, 0)
                        else:
                            self.assertTrue(1 <= k <= 6 if what == 'collect' else k >= 7)
                            reach = np.hypot(*(o_prev['e'][k, :2] - o['pos'][i]))
                            self.assertLess(reach, 0.25)            # the landmark was next to the robot before the step
                    self.assertEqual({i for _, i in got}, set(np.flatnonzero(o['touch'] >= 0)))
            self.assertGreater(n['collect'], 20)
            self.assertGreater(n['catch'], 0)

    def test_solid_agents_never_overlap(self):
        sc = self.s5[0]
        worst = {}
        for solid in (False, True):
            env = make([sc], solid_agents=solid)
            size = env.world.agents[0].size
            obs, _, _ = play(env, sc)
            gaps = []
            for o in obs[1:]:
                p = o['pos'][o['alive'] > 0]
                d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
                gaps.append((d + 9 * np.eye(len(p))).min() - 2 * size)
            worst[solid] = min(gaps)
        self.assertGreaterEqual(worst[True], -1e-6)
        self.assertLess(worst[False], worst[True])

    def test_mode_b_with_three_invaders(self):
        sc = load_set('S5_inv3')[0]
        obs, _, _ = play(make([sc], mode='B'), sc, steps=40)
        self.assertEqual(obs[-1]['ob_tok'].shape[1], 6 + 10)
        self.assertEqual(obs[-1]['ob_mask'].shape, (6, 16))


if __name__ == '__main__':
    unittest.main()
