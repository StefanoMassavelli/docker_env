"""Tests of the team role balance L_bal = -H(mean_i z_i) (user request, default on).

* -log 3 for an even 3-agent spread, 0 for a collapsed team, inactive agents / empty windows ignored;
* its gradient pushes a collapsed team apart;
* --no_role_balance removes the term (total loss equals the loss without it);
* runs saved before the term existed load with it off;
* D_role_spread on hand-built role sequences.
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    import torch
    from dycon_test_utils import cpu_config


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestBalance(unittest.TestCase):
    """balance_loss, learner wiring, config compatibility, D_role_spread."""

    def test_values(self):
        """Even spread -> -log 3; collapsed -> 0; inactive agents and empty windows ignored."""
        from dycon.modules.losses import balance_loss
        big = 50.0
        spread = torch.tensor([[[big, 0, 0], [0, big, 0], [0, 0, big], [big, 0, 0]]])
        alive = torch.tensor([[1.0, 1.0, 1.0, 0.0]])                     # 4th agent inactive
        loss, ent = balance_loss(spread, 1.0, alive)
        self.assertAlmostEqual(float(loss), -math.log(3), places=4)
        self.assertAlmostEqual(float(ent), math.log(3), places=4)
        collapsed = torch.tensor([[[big, 0, 0]] * 4])
        self.assertAlmostEqual(float(balance_loss(collapsed, 1.0, torch.ones(1, 4))[0]), 0.0, places=4)
        both = torch.cat([spread, collapsed])
        loss, _ = balance_loss(both, 1.0, torch.tensor([[1.0, 1, 1, 0], [0, 0, 0, 0]]))
        self.assertAlmostEqual(float(loss), -math.log(3), places=4)        # empty window ignored

    def test_gradient_spreads(self):
        """Gradient descent on L_bal moves a nearly collapsed team towards an even spread."""
        from dycon.modules.losses import balance_loss
        torch.manual_seed(0)
        logits = (torch.tensor([[[2.0, 0, 0]] * 3]) + 0.1 * torch.randn(1, 3, 3)).requires_grad_(True)
        alive = torch.ones(1, 3)
        before = float(balance_loss(logits, 1.0, alive)[1])
        opt = torch.optim.SGD([logits], lr=1.0)
        for _ in range(200):
            opt.zero_grad()
            balance_loss(logits, 1.0, alive)[0].backward()
            opt.step()
        after = float(balance_loss(logits, 1.0, alive)[1])
        self.assertGreater(after, before)
        self.assertGreater(after, 0.95 * math.log(3))

    def test_switch(self):
        """Default on; with it off the total loss has no L_bal; on, the difference is lambda * L_bal."""
        from dycon.config import from_cli
        self.assertTrue(cpu_config().loss.use_balance)
        self.assertFalse(from_cli(['--no_role_balance'])[0].loss.use_balance)
        from test_dycon_learner import filled_method
        stats = {}
        for on in (True, False):
            torch.manual_seed(0)
            np.random.seed(0)
            import random
            random.seed(0)
            cfg = cpu_config(training={'batch_size': 4}, loss={'use_balance': on})
            method = filled_method(cfg)
            method.learner.optimizer.step = lambda: None
            stats[on] = method.update(0.7, None, 0)
        self.assertIn('balance_loss', stats[True])
        self.assertNotIn('balance_loss', stats[False])
        lam = cpu_config().assumptions.role_balance_lambda
        self.assertAlmostEqual(stats[True]['total_loss'] - stats[False]['total_loss'],
                               lam * stats[True]['balance_loss'], places=5)

    def test_old_run_config(self):
        """A run saved without loss.use_balance / fast loads with both off."""
        from dycon.config import dump, load_run_config
        with tempfile.TemporaryDirectory() as tmp:
            dump(cpu_config(), tmp)
            path = Path(tmp) / 'effective_config.yaml'
            data = yaml.safe_load(path.read_text())
            self.assertTrue(load_run_config(path).loss.use_balance)
            data['loss'].pop('use_balance')
            data.pop('fast')
            path.write_text(yaml.safe_dump(data))
            cfg = load_run_config(path)
            self.assertFalse(cfg.loss.use_balance)
            self.assertFalse(cfg.fast)

    def test_role_spread(self):
        """0 when all agents share a role, log 3 when three agents hold three roles; inactive ignored."""
        from dycon.metrics import role_spread
        self.assertAlmostEqual(role_spread([[1, 1, 1, -1], [0, 0, -1, -1]]), 0.0)
        self.assertAlmostEqual(role_spread([[0, 1, 2, -1]]), math.log(3))
        self.assertTrue(math.isnan(role_spread([[-1, -1]])))


if __name__ == '__main__':
    unittest.main()
