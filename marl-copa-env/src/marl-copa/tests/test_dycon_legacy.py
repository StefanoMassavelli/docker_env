"""--legacy / scripts/dycon_train_old.sh (user, 2026-11-22): the old DyCon training.

Every plan option is forced off and none of the plan terms, role statistics or gradient ratios is computed;
the trained weights are the same as a current run with all those options off.
"""
import contextlib
import io
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import torch
    from dycon_test_utils import cpu_config

PLAN_KEYS = ('div_loss', 'cap_loss', 'ent_loss', 'plan_entropy_frac', 'div_frac_td', 'cap_frac_td', 'ent_frac_td',
             'div_grad_frac_td', 'cap_grad_frac_td', 'ent_grad_frac_td', 'M3_conflict_rate', 'same_role_frac',
             'role_overlap', 'role_mass_r0', 'lambda_div')


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestLegacy(unittest.TestCase):

    def test_flag_forces_old_settings(self):
        """--legacy: plan weights 0, gate none, coherence reset off, psi read off; steps / cone stay the defaults."""
        from dycon.config import from_cli, loss_weights
        default = from_cli(['--device', 'cpu'])[0]
        for argv in (['--legacy'], ['--legacy', '--obs-mode', 'B', '--ego']):
            cfg = from_cli(argv + ['--device', 'cpu'])[0]
            self.assertTrue(cfg.training.legacy)
            self.assertEqual(loss_weights(cfg), (0.0, 0.0, 0.0))
            self.assertEqual(cfg.loss.div_gate, 'none')
            self.assertFalse(cfg.loss.coh_reset_on_events)
            self.assertFalse(cfg.model.q_read_psi)
            self.assertEqual(cfg.training.total_steps, default.training.total_steps)
            self.assertEqual(cfg.obs.get('fov_range_m'), default.obs.get('fov_range_m'))
        # Off-values are accepted alongside --legacy.
        from_cli(['--legacy', '--lambda-div', '0', '--div-gate', 'none', '--no-q-read-psi', '--device', 'cpu'])

    def test_conflicting_flags_refused(self):
        """A flag that switches a plan option on is refused with --legacy."""
        from dycon.config import from_cli
        for extra in (['--lambda-div', '0.1'], ['--div-gate', 'invader'], ['--q-read-psi'], ['--coh-reset-on-events'],
                      ['--agent-id-embed'], ['--acc-margin', '0.05'], ['--lambda-ent', '0.02']):
            with self.assertRaises(SystemExit, msg=extra), contextlib.redirect_stderr(io.StringIO()):
                from_cli(['--legacy'] + extra)

    def test_saved_legacy_run_reloads_off(self):
        """A saved legacy config reloads with the options still off (validate applies them)."""
        import tempfile
        import yaml
        from dycon.config import load_run_config, loss_weights
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'effective_config.yaml'
            path.write_text(yaml.safe_dump({'training': {'legacy': True}, 'model': {'q_read_psi': False}, 'device': 'cpu'}))
            cfg = load_run_config(path)
            self.assertEqual(loss_weights(cfg), (0.0, 0.0, 0.0))
            self.assertEqual(cfg.loss.div_gate, 'none')

    def updated(self, cfg):
        from test_dycon_learner import filled_method
        torch.manual_seed(0)
        random.seed(0)
        method = filled_method(cfg)
        for _ in range(3):
            stats = method.update(0.7, None, 500)
        return method, stats

    def test_no_plan_work_and_same_weights(self):
        """Legacy: no plan / role / ratio keys; weights identical to a current run with every plan option off."""
        common = dict(training={'batch_size': 4, 'total_steps': 1000})
        legacy = cpu_config(training={'batch_size': 4, 'total_steps': 1000, 'legacy': True})
        off = cpu_config(loss={'lambda_div': 0.0, 'lambda_cap': 0.0, 'lambda_ent': 0.0, 'div_gate': 'none',
                               'coh_reset_on_events': False},
                         model={'q_read_psi': False}, assumptions={'grad_frac_every': 0}, **common)
        m_legacy, s_legacy = self.updated(legacy)
        m_off, s_off = self.updated(off)
        for key in PLAN_KEYS:
            self.assertNotIn(key, s_legacy, key)
        self.assertTrue(all(math.isfinite(v) for v in s_legacy.values()))
        self.assertIn('div_loss', s_off)                         # the current code still computes them
        for a, b in zip(m_legacy.learner.optimizer.param_groups[0]['params'],
                        m_off.learner.optimizer.param_groups[0]['params']):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(s_legacy['q_loss'], s_off['q_loss'])

    def test_script_adds_flag(self):
        """scripts/dycon_train_old.sh forwards everything to dycon_train.sh and appends --legacy."""
        text = (Path(__file__).resolve().parents[1] / 'scripts' / 'dycon_train_old.sh').read_text()
        self.assertIn('dycon_train.sh" "$@" --legacy', text)


if __name__ == '__main__':
    unittest.main()
