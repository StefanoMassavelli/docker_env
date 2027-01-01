"""Learner, configuration and metric tests for DyCon.

Learner
* one update runs for every on/off combination of L_acc / L_MI / L_coh;
* with every auxiliary loss switched off, the TD loss alone updates the
  consensus attention, g_theta, f_loc and W_psi (gradient through the rounds);
* the global state is consumed by the mixer (training only).
Configuration
* unknown keys are rejected; CLI flags map onto config keys; every assumption
  is reported; mode B is refused for the baselines; T_r anneals 1.0 -> 0.3.
Metrics
* JS / conflicts, role switches, agreement and recovery times and the M7 byte
  formula on hand-built inputs.
"""
import itertools
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    import torch
    from dycon_test_utils import cpu_config


def filled_method(cfg, episodes_steps=24, n_envs=2):
    """A DyCon method whose buffer holds windows from a short random rollout."""
    from dycon.config import derived
    from dycon.env.vec_env import VecEnv
    from dycon.methods import build, dims_from_obs
    from dycon.rollout import WindowRecorder
    venv = VecEnv(cfg, n_envs, 1000, in_process=True)
    obs = venv.reset()
    method = build(cfg, dims_from_obs(obs, cfg))
    rec = WindowRecorder(n_envs, derived(cfg).window, True, cfg.obs.mode,
                         hold_events=bool(cfg.loss.get('coh_reset_on_events', False)))
    rec.reset()
    method.policy.reset(obs)
    for t in range(episodes_steps):
        a, r = method.policy.act(obs, 0.5, 1.0)
        nobs, rew, _, _ = venv.step(a)
        rec.add(obs, a, rew, record=r)
        for w in rec.windows(t):
            method.push(w)
        obs = nobs
    venv.close()
    return method


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestLearner(unittest.TestCase):
    """DyConLearner.update."""

    def test_all_loss_switch_combinations(self):
        """Every combination of the three switches gives a finite update."""
        torch.manual_seed(0)
        for acc, mi, coh in itertools.product((True, False), repeat=3):
            cfg = cpu_config(training={'batch_size': 4}, loss={'use_acc': acc, 'use_mi': mi, 'use_coh': coh})
            method = filled_method(cfg)
            stats = method.update(0.7, None, 0)
            self.assertIsNotNone(stats)
            for k, v in stats.items():
                self.assertTrue(math.isfinite(v), (acc, mi, coh, k))

    def test_td_alone_trains_consensus(self):
        """With L_acc, L_MI and L_coh off, the TD gradient reaches every consensus module.

        The optimiser step is disabled so the gradients left by ``update`` can be
        inspected (RMSprop would turn tiny first gradients into invisible updates).
        """
        torch.manual_seed(0)
        cfg = cpu_config(training={'batch_size': 8}, loss={'use_acc': False, 'use_mi': False, 'use_coh': False})
        method = filled_method(cfg, episodes_steps=40, n_envs=4)
        method.learner.optimizer.step = lambda: None
        method.update(0.7, None, 0)
        cons = method.agent.consensus
        modules = dict(query=cons.query, key=cons.key, g_theta=cons.g_theta, W_psi=cons.W_psi, f_loc=cons.f_loc,
                       gru=method.agent.rnn, q_head=method.agent.q_head)
        for name, module in modules.items():
            total = sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
            self.assertGreater(total, 0, name)
        # The role posterior is only trained by L_MI, which is off here.
        post = sum(p.grad.abs().sum().item() for p in method.learner.posterior.parameters() if p.grad is not None)
        self.assertEqual(post, 0)

    def test_mode_B_update(self):
        """The learner also runs with onboard sensing (mode B)."""
        torch.manual_seed(0)
        cfg = cpu_config(training={'batch_size': 4}, obs={'mode': 'B'})
        stats = filled_method(cfg).update(0.7, None, 0)
        self.assertTrue(math.isfinite(stats['total_loss']))

    def test_target_update_copies_weights(self):
        """After update_targets the target agent equals the online agent."""
        cfg = cpu_config(training={'batch_size': 4})
        method = filled_method(cfg)
        method.update(0.7, None, 0)
        method.learner.update_targets()
        for a, b in zip(method.agent.state_dict().values(), method.learner.target_agent.state_dict().values()):
            self.assertTrue(torch.equal(a, b))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestConfig(unittest.TestCase):
    """dycon/config.py."""

    def test_unknown_key_rejected(self):
        """A typo in an override is an error, not a silently ignored value."""
        from dycon.config import load
        with self.assertRaises(ValueError):
            load(overrides={'consensus': {'kk': 3}})
        with self.assertRaises(ValueError):
            load(overrides={'not_a_section': 1})

    def test_cli_mapping(self):
        """CLI flags land on the documented keys."""
        from dycon.config import from_cli
        cfg, _ = from_cli(['--method', 'dycon', '--K', '1', '--r_c', '0.2', '--obs_mode', 'B', '--no_mi',
                           '--lambda_a', '0.1', '--seed', '1003', '--device', 'cpu'])
        self.assertEqual((cfg.consensus.K, cfg.env.r_c_frac, cfg.obs.mode, cfg.loss.use_mi, cfg.loss.lambda_a, cfg.seed),
                         (1, 0.2, 'B', False, 0.1, 1003))
        self.assertTrue(cfg.loss.use_acc and cfg.loss.use_coh)

    def test_brief_values(self):
        """Hyperparameters fixed by the brief are present with their values."""
        cfg = cpu_config()
        self.assertEqual((cfg.consensus.K, cfg.consensus.alpha, cfg.consensus.eps, cfg.consensus.tau_exp),
                         (3, 0.7, 0.5, 3))
        self.assertEqual((cfg.loss.lambda_a, cfg.loss.lambda_m, cfg.loss.lambda_c, cfg.loss.eta_H,
                          cfg.loss.mi_window, cfg.loss.coh_off_steps), (0.01, 0.001, 0.01, 0.1, 4, 4))
        tr = cfg.training
        self.assertEqual((tr.total_steps, tr.n_envs, tr.batch_size, tr.buffer_size, tr.target_update,
                          tr.checkpoint_every, tr.grad_clip), (7500000, 8, 256, 100000, 200, 100000, 10))
        # total_steps: user value 7.5M since 2026-11-21 (the brief says 5M).
        self.assertEqual(cfg.seeds, [1001, 1003, 1005, 1007, 1009])   # user 2026-11-25 (brief: 5 seeds)
        self.assertEqual(cfg.assumptions.max_parallel_runs, 5)
        self.assertEqual((cfg.loss.lambda_div, cfg.loss.lambda_cap), (0.0, 0.0))   # v2: plan losses off
        grid = cfg.loss.grid
        self.assertEqual(len(grid.lambda_a) * len(grid.lambda_m) * len(grid.lambda_c), 12)

    def test_assumption_report_lists_everything(self):
        """Every assumption key appears in the startup report."""
        from dycon.config import assumption_report
        cfg = cpu_config()
        report = assumption_report(cfg)
        for key in cfg.assumptions:
            self.assertIn(key, report)

    def test_mode_B_refused_for_aqmix_full(self):
        """A-QMIX-full sees everything, so onboard sensing does not apply to it."""
        from dycon.config import load
        with self.assertRaises(ValueError):
            load(overrides={'method': 'aqmix_full', 'obs': {'mode': 'B'}})

    def test_T_r_anneal(self):
        """T_r goes from 1.0 to 0.3 (linear or exponential) and stays at 0.3."""
        from dycon.config import anneal_T_r
        for shape in ('linear', 'exponential'):
            cfg = cpu_config(assumptions={'T_r_schedule': shape})
            self.assertAlmostEqual(anneal_T_r(cfg, 0), 1.0)
            self.assertAlmostEqual(anneal_T_r(cfg, cfg.training.total_steps), 0.3)
            self.assertAlmostEqual(anneal_T_r(cfg, 10 * cfg.training.total_steps), 0.3)
        self.assertAlmostEqual(anneal_T_r(cpu_config(), cpu_config().training.total_steps // 2), 0.65)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestMetrics(unittest.TestCase):
    """dycon/metrics.py on hand-built inputs."""

    def test_plan_step_stats(self):
        """Identical copies: JS 0, no conflicts; a flipped argmax counts as one conflict per direction."""
        from dycon.metrics import plan_step_stats
        P = np.tile(np.array([0.7, 0.2, 0.1]), (2, 2, 1))
        known = np.ones((2, 2))
        G = np.array([[0, 1], [1, 0]], dtype=float)
        js, nc, npair = plan_step_stats(P, known, G)
        self.assertAlmostEqual(js, 0.0, places=6)
        self.assertEqual((nc, npair), (0, 4))
        P[1, 0] = [0.1, 0.2, 0.7]
        js, nc, npair = plan_step_stats(P, known, G)
        self.assertGreater(js, 0.05)
        self.assertEqual(nc, 2)
        self.assertTrue(math.isnan(plan_step_stats(P, known, np.zeros((2, 2)))[0]))

    def test_episode_trace(self):
        """Switch rate, agreement time and recovery time on a scripted episode."""
        from dycon.metrics import EpisodeTrace
        tr = EpisodeTrace()
        G = np.array([[0, 1], [1, 0]], dtype=float)
        agree = np.tile(np.array([0.8, 0.1, 0.1]), (2, 2, 1))
        disagree = agree.copy()
        disagree[1, 0] = [0.1, 0.1, 0.8]
        rewards = [1.0] * 12 + [0.0, 0.0, 1.0, 1.0] + [1.0] * 4
        for t in range(20):
            since = t - 12 if t >= 12 else 1000      # one composition event at t = 12
            P = disagree if 12 <= t < 15 else agree  # agreement is reached 3 steps after the event
            z = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1] if t < 10 else [0.8, 0.1, 0.1]])
            tr.add(t, rewards[t], [1, 1], since, (P, np.ones((2, 2)), G, z), comm=(6, 100, 4))
        # Recovery window 2: pre-event rate mean(r[10:12]) = 1; post-event windows
        # t=12 [0], t=13 [0,0], t=14 [0,1], t=15 [1,1] -> back to 1 after 3 steps.
        s = tr.summary([], agreement_js=0.05, recovery_window=2)
        self.assertEqual(s['M5_agreement_time'], 3.0)
        self.assertEqual(s['M4_switch_rate'], 1 / 38)                 # agent 1 switches once in 19 x 2 pairs
        self.assertEqual(s['M6_recovery_time'], 3.0)
        self.assertEqual(s['M6_unresolved'], 0)
        # With a 10-step window the dip never leaves the post-event window before the end.
        s10 = tr.summary([], agreement_js=0.05, recovery_window=10)
        self.assertTrue(math.isnan(s10['M6_recovery_time']))
        self.assertEqual(s10['M6_unresolved'], 1)
        self.assertEqual(s['M7_bytes_per_step'], 100.0)
        self.assertEqual(s['M1_reward'], sum(rewards))

    def test_message_bytes_formula(self):
        """M7 = 4 K sum_i (1 + d_c + d_psi + m |S_i|) (+ separate age bytes)."""
        from dycon.comm import message_bytes
        payload, ages = message_bytes([2, 3], K=3, d_c=4, d_psi=8, m=3, bytes_per_float=4, age_bytes_per_row=1)
        self.assertEqual(payload, 4 * 3 * ((1 + 4 + 8 + 3 * 2) + (1 + 4 + 8 + 3 * 3)))
        self.assertEqual(ages, 3 * 5)


if __name__ == '__main__':
    unittest.main()
