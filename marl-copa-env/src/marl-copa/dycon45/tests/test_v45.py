"""DyCon v4.5: agreement theorem, delays, twin, own skills, labels, losses, one short training."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dycon45.install import first_touch, install

install()

from dycon import config as C                                    # noqa: E402
from dycon import learner, rollout                              # noqa: E402
from dycon.env.scenario import load_set                         # noqa: E402
from dycon.env.vec_env import VecEnv                            # noqa: E402
from dycon.methods import dims_from_obs                         # noqa: E402
from dycon.rollout import local_view, to_torch                  # noqa: E402
from dycon.scenarios_multi_invader import set_env_for           # noqa: E402
from dycon45.agent import META, NO, V45Agent                    # noqa: E402

CONF = Path(__file__).resolve().parents[1] / 'config'
N = 6


def build(name='v45', B=3, sets='S5', seed=0, **v45):
    cfg = C.load(CONF / (name + '.yaml'), {'device': 'cpu', 'v45': v45} if v45 else {'device': 'cpu'})
    sc = load_set(sets)[:B]
    set_env_for(cfg, sc)
    venv = VecEnv(cfg, B, 1, in_process=True)
    obs = venv.reset(sc)
    torch.manual_seed(seed)
    ag = learner.DyConAgent(cfg, dims_from_obs(obs, cfg))
    return cfg, venv, obs, ag


def run(ag, venv, obs, links, delay, steps, eps=0.0, rng=None):
    """Random walk of the environments with a fixed radio graph; yields the aux dict of every step."""
    rng = rng or np.random.default_rng(0)
    t = to_torch(obs, 'cpu')
    st, hist = ag.init_state(t['alive']), []
    st['jeps'] = torch.full_like(st['jeps'], eps)
    out = []
    for _ in range(steps):
        o = local_view(to_torch(obs, 'cpu'), 'A')
        B = o['alive'].shape[0]
        o['links'] = links.view(1, 1, N, N).expand(B, 3, N, N).float()
        o['delay'] = torch.full((B,), delay, dtype=torch.long)
        with torch.no_grad():
            q, st, msgs, aux = ag.forward_step(o, st, hist, 1.0)
        hist = (hist + [msgs])[-2:]
        a = rng.integers(0, 5, (B, N))
        st['a'] = torch.as_tensor(a)
        out.append((o, aux, msgs))
        obs = venv.step(a)[0]
    return out


def graph(edges):
    L = torch.zeros(N, N)
    for i, j in edges:
        L[i, j] = L[j, i] = 1
    return L


def diameter(L, n):
    """Diameter of the graph on the first n nodes (inf if not connected)."""
    d = np.where(L[:n, :n].numpy() > 0, 1.0, np.inf)
    np.fill_diagonal(d, 0)
    for k in range(n):
        d = np.minimum(d, d[:, k:k + 1] + d[k:k + 1])
    return d.max()


class TestConsensus(unittest.TestCase):
    def test_same_plan_up_to_diameter_three(self):
        gen = np.random.default_rng(3)
        tried = 0
        for name in ('v45', 'v45_hand'):
            cfg, venv, obs, ag = build(name)
            while tried < (8 if name == 'v45' else 16):
                L = graph([(i, j) for i in range(5) for j in range(i) if gen.random() < 0.4])
                if not diameter(L, 5) <= 3:
                    continue
                tried += 1
                for o, aux, _ in run(ag, venv, obs, L, 0, 5, eps=0.3):
                    self.assertEqual(float(aux['stat_cons_disagree'].max()), 0.0)
                    plan = aux['plan'][:, :5, :5]
                    self.assertTrue((plan == plan[:, :1]).all())                  # every robot holds the same plan
                    for b in range(3):
                        used = [k for k in aux['task'][b].tolist() if k >= 0]
                        self.assertEqual(len(used), len(set(used)))               # no exclusive target twice
            self.assertGreater(int((aux['plan'] >= 0).sum()), 0)

    def test_diameter_four_can_disagree(self):
        cfg, venv, obs, ag = build()
        chain = graph([(0, 1), (1, 2), (2, 3), (3, 4)])
        worst = max(float(aux['stat_cons_disagree'].max()) for _, aux, _ in run(ag, venv, obs, chain, 0, 12, eps=0.5))
        self.assertGreater(worst, 0.0)

    def test_delay_needs_the_synchronised_row(self):
        full = graph([(i, j) for i in range(5) for j in range(i)])
        for d in (1, 2):
            dis = {}
            for sync in (True, False):
                cfg, venv, obs, ag = build(sync_delay=sync)
                steps = run(ag, venv, obs, full, d, 14, eps=0.3)[2 * d + 1:]
                dis[sync] = np.mean([float(aux['stat_cons_disagree'].mean()) for _, aux, _ in steps])
            self.assertEqual(dis[True], 0.0)
            self.assertGreater(dis[False], 0.0)


class TestTwinAndSkills(unittest.TestCase):
    def test_twin_sends_no_gain_and_has_the_same_weights(self):
        _, venv, obs, a = build('v45')
        _, venv2, _, b = build('v45_twin')
        for (k, x), (k2, y) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertEqual(k, k2)
            self.assertTrue(torch.equal(x, y), k)
        full = graph([(i, j) for i in range(5) for j in range(i)])
        for o, aux, msgs in run(b, venv2, obs, full, 0, 4, eps=0.5):
            for m in msgs:
                self.assertEqual(float(m['L'][..., META:].abs().sum()), 0.0)
                self.assertGreater(float(m['psi'][..., 6:].abs().sum()), 0.0)      # the map is still shared
        # changing a teammate's own gains changes nothing for the others
        o = local_view(to_torch(obs, 'cpu'), 'A')
        o['links'] = full.view(1, 1, N, N).expand(3, 3, N, N)
        o['delay'] = torch.zeros(3, dtype=torch.long)
        st = b.init_state(o['alive'])
        for lm, x in ((1, 0.5), (2, -0.5)):                                      # everybody remembers two resources
            st['map'][:, :, lm, :2] = 1
            st['map'][:, :, lm, 2] = x

        def louder(*args):
            row, gain, intent, valid, ex = keep(*args)
            row = row.clone()
            row[:, 2, META:] = torch.where(row[:, 2, META:] > NO / 2, row[:, 2, META:] + 30, row[:, 2, META:])
            return row, gain, intent, valid, ex
        for ag, same in ((b, True), (a, False)):
            keep = ag.own_row
            with torch.no_grad():
                p0 = ag.forward_step(o, st, [], 1.0)[3]['plan']
                ag.own_row = louder
                p1 = ag.forward_step(o, st, [], 1.0)[3]['plan']
                ag.own_row = keep
            others = [0, 1, 3, 4]
            self.assertEqual(torch.equal(p0[:, others], p1[:, others]), same)

    def test_own_skills_change_the_values_and_the_action(self):
        for name in ('v45', 'v45_local', 'v45_goal', 'v45_hand'):
            _, venv, obs, ag = build(name)
            o = local_view(to_torch(obs, 'cpu'), 'A')
            o['links'] = o['links'] * 0
            st = ag.init_state(o['alive'])
            st['map'][:, :, 1, :2] = 1                                          # every robot remembers a red resource
            st['map'][:, :, 1, 2] = 0.9
            flip = dict(o, c=o['c'].clone())
            flip['c'][:, 0, 0] = 1 - flip['c'][:, 0, 0]
            with torch.no_grad():
                q0, s0, m0, _ = ag.forward_step(o, st, [], 1.0)
                q1, s1, m1, _ = ag.forward_step(flip, st, [], 1.0)
            self.assertFalse(torch.equal(m0[0]['L'][:, 0, 0, META], m1[0]['L'][:, 0, 0, META]), name)
            self.assertFalse(torch.equal(q0[:, 0], q1[:, 0]), name)
            blind = (o['m'][:, :, 0] == 0) & (o['alive'] > 0)                     # a robot in sight shows its skills (as in COPA)
            self.assertTrue(blind.any())
            self.assertTrue(torch.allclose(q0[blind], q1[blind], atol=1e-5), name)     # no radio: the others do not know
            self.assertTrue(torch.equal(m0[0]['L'][:, 1:], m1[0]['L'][:, 1:]), name)

    def test_goal_encoder_sees_resources_only_through_the_task(self):
        kw = dict(values='hand', lambda_val=0.0, lambda_pred=0.0, lambda_int=0.0)
        for name, sees in (('v45_goal', False), ('v45', True)):
            _, venv, obs, ag = build(name, **kw)                                  # hand values: memory cannot move the tasks
            o = local_view(to_torch(obs, 'cpu'), 'A')
            o['links'] = o['links'] * 0
            st = ag.init_state(o['alive'])
            head = []
            hook = ag.q_head.register_forward_pre_hook(lambda m, x: head.append(x[0]))
            other = dict(st, h=torch.randn_like(st['h']))                         # another memory
            moved = dict(o, e=o['e'] + 0.3, m=torch.cat([o['m'][..., :N], 1 - o['m'][..., N:]], -1))      # other landmarks
            with torch.no_grad():
                for x, s in ((o, st), (o, other), (moved, st)):
                    ag.forward_step(x, s, [], 1.0)
            hook.remove()
            for x in head[1:]:
                self.assertEqual(torch.allclose(head[0][..., :ag.hidden], x[..., :ag.hidden], atol=1e-6), not sees, name)
            self.assertFalse(torch.equal(head[0][..., ag.hidden:], head[2][..., ag.hidden:]))       # the task does change
            with torch.no_grad():                                                  # and the action listens to it
                self.assertFalse(torch.allclose(ag.q_head(head[0]), ag.q_head(torch.cat([head[0][..., :ag.hidden],
                                                                                          head[2][..., ag.hidden:]], -1))))

    def test_three_invaders(self):
        _, venv, obs, ag = build(sets='S5_inv3')
        full = graph([(i, j) for i in range(5) for j in range(i)])
        tasks_seen = torch.cat([aux['task'].flatten() for _, aux, _ in run(ag, venv, obs, full, 0, 60, eps=0.5)])
        self.assertTrue({6, 7, 8} <= set(tasks_seen.tolist()))


class TestTraining(unittest.TestCase):
    def test_first_touch(self):
        seq = [dict(touch=np.array(x)) for x in ([-1, -1, 3], [-1, 0, 5], [-1, 2, -1])]
        self.assertEqual(first_touch(seq).tolist(), [-1, 0, 3])

    def batch(self, name):
        """A learner and a batch of real windows from a few random steps."""
        cfg = C.load(CONF / (name + '.yaml'), {'device': 'cpu', 'env': {'max_steps': 60}})
        sc = load_set('S5')[:4]
        venv = VecEnv(cfg, 4, 1, in_process=True)
        obs = venv.reset(sc)
        torch.manual_seed(0)
        L = learner.DyConLearner(cfg, dims_from_obs(obs, cfg))
        pol = rollout.DyConPolicy(L.agent, 'A', torch.device('cpu'), cfg)
        rec = rollout.WindowRecorder(4, 5, True, 'A')
        rec.reset()
        pol.reset(obs)
        win = []
        for t in range(60):
            a, r = pol.act(obs, 0.5, 1.0)
            nobs, rew, _, _ = venv.step(a)
            rec.add(obs, a, rew, r)
            win += rec.windows(t)
            obs = nobs
        b = {k: np.stack([w[k] for w in win]) for k in win[0]}
        return L, L._batch_to_torch(b), b

    def test_losses_and_gradients(self):
        for name, more in (('v45', ()), ('v45_goal', ('act_encode', 'act_mate', 'act_mha', 'act_mlp'))):
            L, b, raw = self.batch(name)
            self.assertTrue((raw['intent_label'] >= 0).any())
            loss, named, _ = L.loss_terms(b, 1.0, 0)
            for k in ('val_loss', 'pred_loss', 'int_loss', 'q_loss', 'int_labelled', 'value_target_abs'):
                self.assertTrue(torch.isfinite(named[k]).item(), k)
                self.assertGreater(float(named[k]), 0.0, k)
            loss.backward()
            grads = {n: float(p.grad.abs().sum()) for n, p in L.agent.named_parameters() if p.grad is not None}
            for part in ('value.net', 'value.out', 'private', 'predict', 'q_head', 'map_encode', 'mate_encode', 'rnn') + more:
                self.assertGreater(sum(v for n, v in grads.items() if n.startswith(part)), 0.0, part)
            self.assertEqual(len(L.agent._stash), 0)

    def test_hand_values_train_with_td_only(self):
        L, b, _ = self.batch('v45_hand')
        loss, named, _ = L.loss_terms(b, 1.0, 0)
        self.assertEqual(float(loss), float(named['q_loss']))

    def test_replayed_window_gives_the_same_plan(self):
        """The learner's unroll from the stored state and messages repeats the plans of the acting policy."""
        L, b, raw = self.batch('v45')
        with torch.no_grad():
            out = L._unroll(L.agent, b, 1.0, 5)
        z = torch.stack([aux['z'] for _, aux in out], 1)
        again = torch.stack([L._unroll(L.agent, b, 1.0, 5)[t][1]['z'] for t in range(5)], 1)
        self.assertTrue(torch.equal(z, again))
        # the state stored at the start of the NEXT window of the same episode = the state after 4 replayed steps
        n_env, per = 4, z.shape[0] // 4
        first, nxt = torch.arange(0, n_env), torch.arange(n_env, 2 * n_env)
        same = (z[first, 3].argmax(-1) == b['s0_z'][nxt].argmax(-1)).float()[b['alive'][first, 3] > 0].mean()
        self.assertGreater(float(same), 0.95)                                    # float16 storage: rare ties may flip

    def test_short_training(self):
        for name in ('v45', 'v45_local_twin', 'v45_goal'):
            with tempfile.TemporaryDirectory() as tmp:
                import yaml
                conf = yaml.safe_load((CONF / (name + '.yaml')).read_text())
                conf['training'] = dict(conf['training'], batch_size=16, buffer_size=2000)
                (Path(tmp) / 'small.yaml').write_text(yaml.safe_dump(conf))
                cmd = [sys.executable, '-B', '-m', 'dycon45.train', '--tag', 'v45_unittest', '--device', 'cpu', '--seed', '1001',
                       '--total_steps', '1200', '--n_envs', '2', '--checkpoint-every', '1000', '--train-only',
                       '--config', str(Path(tmp) / 'small.yaml'), '--output', str(Path(tmp) / 'run')]
                p = subprocess.run(cmd, capture_output=True, text=True, cwd=CONF.parents[1])
                self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-3000:])


if __name__ == '__main__':
    unittest.main()
