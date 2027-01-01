"""DyCon v4.6: last check, learned negotiation, twin, gradients through the messages, one short training."""
import itertools
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dycon46.install import install

install()

from dycon45.agent import GAINS, META, NO                        # noqa: E402
from dycon45.tests import test_v45 as T45                        # noqa: E402
from dycon46.agent import MOVE, VER, V46Agent, claim_check             # noqa: E402

CONF = Path(__file__).resolve().parents[1] / 'config'
FULL = T45.graph([(i, j) for i in range(5) for j in range(i)])


def unsettle(ag, seed=1):
    """Random last layer: the negotiation changes the scores (it starts as the identity)."""
    with torch.no_grad():
        ag.talk.score[-1].weight.normal_(0, 3.0, generator=torch.Generator().manual_seed(seed))


class TestV46(unittest.TestCase):
    def setUp(self):
        self.conf, T45.CONF = T45.CONF, CONF

    def tearDown(self):
        T45.CONF = self.conf

    def test_claim_check(self):
        gen = np.random.default_rng(0)
        for _ in range(60):
            n, k = 4, 5
            s = torch.as_tensor(gen.normal(0, 3, (n, k)))
            ok = torch.as_tensor(gen.random((n, k)) < 0.7).float()
            out = claim_check(s, ok).tolist()
            used = [x for x in out if x >= 0]
            self.assertEqual(len(used), len(set(used)))
            for i, t in itertools.product(range(n), range(k)):                          # nobody has a better task left
                if ok[i, t] > 0 and s[i, t] > 0.001 and (out[i] < 0 or s[i, t] > s[i, out[i]]):
                    self.assertIn(t, out)
                    self.assertGreaterEqual(float(s[out.index(t), t]), float(s[i, t]) - 1e-3)
        self.assertEqual(claim_check(torch.zeros(2, 3), torch.ones(2, 3)).tolist(), [-1, -1])

    def test_scores_start_as_the_values_and_then_change(self):
        for name in ('v46', 'v46_local'):
            _, venv, obs, ag = T45.build(name)
            self.assertIsInstance(ag, V46Agent)
            for o, aux, msgs in T45.run(ag, venv, obs, FULL, 0, 3):
                idx = torch.arange(6)
                own = [m['L'][:, idx, idx] for m in msgs]
                self.assertTrue(torch.allclose(own[0][..., GAINS], own[2][..., GAINS]))
                self.assertEqual([int(x[0, 0, VER]) for x in own], [0, 1, 2])
            unsettle(ag)
            moved = 0.0
            for o, aux, msgs in T45.run(ag, venv, venv.reset(T45.load_set('S5')[:3]), FULL, 0, 16):
                own = [m['L'][:, idx, idx] for m in msgs]
                moved += float((own[0][..., GAINS] - own[2][..., GAINS]).abs().sum())
                self.assertEqual(float(aux['stat_cons_disagree'].max()), 0.0)            # all hear round 3: same table
                for b in range(3):
                    used = [k for k in aux['task'][b].tolist() if k >= 0]
                    self.assertEqual(len(used), len(set(used)))
                live = (own[0][..., GAINS] > NO / 2) & (own[0][..., :1] > 0)
                self.assertLessEqual(float(((own[0] - own[2])[..., GAINS].abs() * live).max()), MOVE + 1e-4)
            self.assertGreater(moved, 0.0)

    def test_delay_uses_the_scores_the_others_hold(self):
        for d in (1, 2):
            _, venv, obs, ag = T45.build('v46')
            unsettle(ag)
            steps = T45.run(ag, venv, obs, FULL, d, 14, eps=0.3)[2 * d + 1:]
            self.assertEqual(max(float(aux['stat_cons_disagree'].max()) for _, aux, _ in steps), 0.0)

    def test_twin(self):
        _, _, _, a = T45.build('v46')
        _, venv, obs, b = T45.build('v46_twin')
        for (k, x), (k2, y) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertEqual(k, k2)
            self.assertTrue(torch.equal(x, y), k)
        unsettle(b)
        for o, aux, msgs in T45.run(b, venv, obs, FULL, 0, 4, eps=0.5):
            for m in msgs:
                self.assertEqual(float(m['L'][..., META:].abs().sum()), 0.0)

    def test_losses_reach_the_messages_of_the_sender(self):
        L, b, _ = T45.TestTraining().batch('v46')
        unsettle(L.agent)
        loss, named, _ = L.loss_terms(b, 1.0, 0)
        self.assertIn('neg_loss', named)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for part in ('talk.first', 'talk.query', 'talk.key', 'talk.val', 'talk.hidden', 'talk.score', 'value.net', 'predict'):
            g = sum(float(p.grad.abs().sum()) for n, p in L.agent.named_parameters() if n.startswith(part) and p.grad is not None)
            self.assertGreater(g, 0.0, part)
        L.agent.zero_grad()                                                              # the TD loss alone trains them too
        loss, named, _ = L.loss_terms(b, 1.0, 0)
        named['q_loss'].backward() if named['q_loss'].requires_grad else None
        # a score of robot 1 depends on the hidden message of robot 0
        ag = L.agent
        h = torch.randn(1, 2, ag.hidden)
        s = torch.zeros(1, 2, 9)
        m = torch.randn(1, 2, 16, requires_grad=True)
        new, _ = ag.talk(h, s, m, s, m, torch.tensor([[[0., 1.], [1., 0.]]]))
        g, = torch.autograd.grad(new[0, 1].sum(), m)
        self.assertGreater(float(g[0, 0].abs().sum()), 0.0)

    def test_negotiation_loss_lets_the_better_robot_keep_the_task(self):
        _, _, _, ag = T45.build('v46')
        score = torch.zeros(1, 2, 2, requires_grad=True)
        v = torch.tensor([[[8.0, 1.0], [3.0, 2.0]]])                                     # robot 0 gains most on task 0
        opt = torch.optim.Adam([score], 0.05)
        for _ in range(600):
            w = torch.softmax(torch.cat([torch.zeros(1, 2, 1), score], -1), -1)
            loss = ag.step_loss(dict(w=w, shown=score, alive=torch.ones(1, 2)), v, torch.ones(1, 2, 2))
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertEqual(score.argmax(-1).tolist(), [[0, 1]])                            # robot 1 leaves task 0 to robot 0

    def test_best_scores_have_the_size_of_the_gains(self):
        _, _, _, ag = T45.build('v46')
        score = torch.zeros(1, 1, 3, requires_grad=True)
        v = torch.tensor([[[2.0, 0.5, -1.0]]])                                           # alone: score = own gain
        opt = torch.optim.Adam([score], 0.02)
        for _ in range(1500):
            w = torch.softmax(torch.cat([torch.zeros(1, 1, 1), score], -1), -1)
            loss = ag.step_loss(dict(w=w, shown=score, alive=torch.ones(1, 1)), v, torch.ones(1, 1, 3))
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertTrue(torch.allclose(score, v, atol=0.05), score)

    def test_negotiation_loss_does_not_make_everybody_wait(self):
        _, _, _, ag = T45.build('v46')
        score = (0.01 * torch.randn(1, 5, 1, generator=torch.Generator().manual_seed(0))).requires_grad_(True)
        opt = torch.optim.Adam([score], 0.05)                                            # five equal robots, one task
        for _ in range(600):
            w = torch.softmax(torch.cat([torch.zeros(1, 5, 1), score], -1), -1)
            loss = ag.step_loss(dict(w=w, shown=score, alive=torch.ones(1, 5)), torch.ones(1, 5, 1), torch.ones(1, 5, 1))
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertEqual(int((claim_check(score.detach(), torch.ones(1, 5, 1)) >= 0).sum()), 1)

    def test_short_training_and_children(self):
        from dycon45.install import rewrite_cmd
        self.assertEqual(rewrite_cmd(['python3', '-m', 'dycon.final_eval']), ['python3', '-m', 'dycon46.final_eval'])
        import yaml
        for name in ('v46', 'v46_twin'):
            with tempfile.TemporaryDirectory() as tmp:
                conf = yaml.safe_load((CONF / (name + '.yaml')).read_text())
                conf['training'] = dict(conf['training'], batch_size=16, buffer_size=2000)
                (Path(tmp) / 'small.yaml').write_text(yaml.safe_dump(conf))
                cmd = [sys.executable, '-B', '-m', 'dycon46.train', '--tag', 'v46_unittest', '--device', 'cpu', '--seed', '1001',
                       '--total_steps', '1200', '--n_envs', '2', '--checkpoint-every', '1000', '--train-only',
                       '--config', str(Path(tmp) / 'small.yaml'), '--output', str(Path(tmp) / 'run')]
                p = subprocess.run(cmd, capture_output=True, text=True, cwd=CONF.parents[1])
                self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-3000:])
                ck = sorted((Path(tmp) / 'run' / 'checkpoints').iterdir())[-1]
                p = subprocess.run([sys.executable, '-B', '-m', 'dycon46.evaluate', '--checkpoint', str(ck), '--scenario_set',
                                    'S5_scarce_inv3', '--episodes', '2', '--n_envs', '1', '--device', 'cpu',
                                    '--output', str(Path(tmp) / 'ev')], capture_output=True, text=True, cwd=CONF.parents[1])
                self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-3000:])


if __name__ == '__main__':
    unittest.main()
