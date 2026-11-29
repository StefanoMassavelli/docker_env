"""Plan agreement and role complementarity (user request 2026-11-19).

Audit (task 3a): which indices does L_acc compare?
* copies AGREE but rows DIFFER (complementary roles) -> L_acc = 0;
* rows IDENTICAL inside each copy but copies DISAGREE -> L_acc > 0;
  so L_acc compares the same row j across agents' copies (plan agreement), never row i with row j.

Terms, hand-computed values (hinge = v1 form; sharp = v2 default since 2026-11-21, TestSharp):
* L_acc^delta = mean max(0, JS - delta); delta = 0 is bit-identical to the brief's L_acc;
* L_div = mean over (copy, j != l) of max(0, <R[j], R[l]> - tau), R = P (hinge) or the straight-through
  one-hot rows (sharp): uniform rows cost > 0, complementary one-hot rows 0, identical ones the maximum 1;
* L_cap = mean over copies of sum_r max(0, s_r - ceil(f n))^2 (permutation-invariant over roles, upper bound only);
* L_ent = mean row entropy / ln m (1 uniform, 0 one-hot);
* all are unchanged by a permutation of the role axis and zeroed by the invader gate;
* div_temp changes only the backward pass; the gradient / value ratios, the plan guard and the drift flags;
* the three presets (off / div / div+cap) each run one finite update with the right terms active;
* warm-up ramp, coherence reset, slot-id embedding (off = same parameters as before);
* one learner update with every option on gives finite values and logs the new statistics.
"""
import contextlib
import io
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import torch
    from dycon_test_utils import cpu_config

JS_HALF = 0.5 * (0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)) + 0.5 * math.log(1 / 0.75)   # JS([.5,.5],[1,0])



# Plan losses on with the calibrated weights per mode (the default 2026-11-21..24; since 2026-11-25 the default is 0).
PLAN_ON = {'lambda_div': None, 'lambda_cap': None}

def plan(rows_per_copy):
    """[1, N, N, m] plan copies from nested lists; every row held, every agent connected."""
    P = torch.tensor([rows_per_copy], dtype=torch.float32)
    N = P.shape[1]
    return P, torch.ones(1, N, N), (1 - torch.eye(N)).unsqueeze(0), torch.ones(1, N)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestAudit(unittest.TestCase):
    """Which indices L_acc compares."""

    def test_agreement_not_conformity(self):
        """Complementary rows with agreeing copies cost nothing; disagreeing copies of identical rows cost ln 2."""
        from dycon.modules.losses import agreement_loss
        rows = [[1., 0.], [0., 1.]]                                   # agent 0 role A, agent 1 role B
        P, known, G, _ = plan([rows, rows])                            # both copies agree
        self.assertAlmostEqual(float(agreement_loss(P, known, G)), 0.0, places=6)
        P, known, G, _ = plan([[[1., 0.], [1., 0.]], [[0., 1.], [0., 1.]]])   # same role inside a copy, copies differ
        self.assertAlmostEqual(float(agreement_loss(P, known, G)), math.log(2), places=5)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestTerms(unittest.TestCase):
    """L_acc^delta, L_div, L_cap on hand-built plans."""

    def test_margin(self):
        """delta = 0 is bit-identical to the brief's formula; delta shifts and clips the JS."""
        from dycon.modules.losses import agreement_loss, pairwise_js
        P, known, G, _ = plan([[[.5, .5], [1., 0.]], [[1., 0.], [1., 0.]]])
        js, valid = pairwise_js(P, known, G)
        old = (js * valid).sum() / valid.sum().clamp_min(1.0)
        self.assertTrue(torch.equal(agreement_loss(P, known, G), old))
        self.assertTrue(torch.equal(agreement_loss(P, known, G, 0.0), old))
        # One (pair, row) with JS_HALF in each direction out of 4 triples -> mean JS_HALF / 2.
        self.assertAlmostEqual(float(old), JS_HALF / 2, places=5)
        self.assertAlmostEqual(float(agreement_loss(P, known, G, 0.1)), (JS_HALF - 0.1) / 2, places=5)
        self.assertAlmostEqual(float(agreement_loss(P, known, G, 0.3)), 0.0, places=7)
        loss, raw = agreement_loss(P, known, G, 0.1, raw=True)
        self.assertTrue(torch.equal(raw, old))

    def test_diversity(self):
        """Two identical one-hot rows of three: (4/3) / 6 = 2/9 per copy; uniform or distinct rows: 0."""
        from dycon.modules.losses import diversity_loss
        rows = [[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
        P, known, _, alive = plan([rows] * 3)
        self.assertAlmostEqual(float(diversity_loss(P, known, alive, 1 / 3)), 2 / 9, places=6)
        P, known, _, alive = plan([[[1 / 3] * 3] * 3] * 3)
        self.assertAlmostEqual(float(diversity_loss(P, known, alive, 1 / 3)), 0.0, places=6)
        P, known, _, alive = plan([[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]] * 3)
        self.assertEqual(float(diversity_loss(P, known, alive, 1 / 3)), 0.0)
        # Rows a copy does not hold are ignored: without row 1 no identical pair is left.
        P, known, _, alive = plan([rows] * 3)
        known[0, :, 1] = 0
        P = P * known.unsqueeze(-1)
        self.assertEqual(float(diversity_loss(P, known, alive, 1 / 3)), 0.0)

    def test_capacity(self):
        """ceil(0.5 n): n = 3 -> 2; three agents on one role cost (3 - 2)^2 = 1; n = 4 all alike -> 4."""
        from dycon.modules.losses import capacity_loss
        P, known, _, alive = plan([[[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]]] * 3)
        self.assertEqual(float(capacity_loss(P, known, alive, 0.5)), 0.0)
        P, known, _, alive = plan([[[1., 0., 0.]] * 3] * 3)
        self.assertAlmostEqual(float(capacity_loss(P, known, alive, 0.5)), 1.0, places=6)
        P, known, _, alive = plan([[[0., 0., 1.]] * 4] * 4)
        self.assertAlmostEqual(float(capacity_loss(P, known, alive, 0.5)), 4.0, places=6)
        P, known, _, alive = plan([[[.5, .5, 0.]] * 4] * 4)        # s = [2, 2, 0] <= 2: free
        self.assertEqual(float(capacity_loss(P, known, alive, 0.5)), 0.0)

    def test_role_permutation_invariance(self):
        """Permuting the role axis changes neither L_div nor L_cap."""
        from dycon.modules.losses import capacity_loss, diversity_loss
        g = torch.Generator().manual_seed(3)
        P = torch.softmax(torch.randn(2, 5, 5, 3, generator=g) * 3, -1)
        known = (torch.rand(2, 5, 5, generator=g) < 0.8).float()
        known = torch.clamp(known + torch.eye(5), 0, 1)
        P = P * known.unsqueeze(-1)
        alive = torch.ones(2, 5)
        for perm in ([1, 2, 0], [2, 1, 0], [0, 2, 1]):
            Pp = P[..., perm]
            self.assertAlmostEqual(float(diversity_loss(P, known, alive, 1 / 3)),
                                   float(diversity_loss(Pp, known, alive, 1 / 3)), places=6)
            self.assertAlmostEqual(float(capacity_loss(P, known, alive, 0.5)),
                                   float(capacity_loss(Pp, known, alive, 0.5)), places=6)

    def test_gate(self):
        """With the invader gate, steps without an active invader contribute nothing."""
        from dycon.modules.losses import capacity_loss, diversity_loss
        P, known, _, alive = plan([[[1., 0., 0.]] * 3] * 3)
        P, known, alive = P.repeat(2, 1, 1, 1), known.repeat(2, 1, 1), alive.repeat(2, 1)
        off, half = torch.zeros(2), torch.tensor([1., 0.])
        self.assertEqual(float(diversity_loss(P, known, alive, 1 / 3, off)), 0.0)
        self.assertEqual(float(capacity_loss(P, known, alive, 0.5, off)), 0.0)
        self.assertAlmostEqual(float(diversity_loss(P, known, alive, 1 / 3, half)),
                               float(diversity_loss(P[:1], known[:1], alive[:1], 1 / 3)), places=6)
        self.assertAlmostEqual(float(capacity_loss(P, known, alive, 0.5, half)), 1.0, places=6)

    def test_coherence_reset(self):
        """An agent whose held resource changed gets no L_coh at that step."""
        from dycon.modules.losses import coherence_loss
        z_t = torch.tensor([[[.9, .05, .05], [.1, .8, .1]]])
        z_p = torch.tensor([[[.05, .9, .05], [.1, .8, .1]]])
        one, since = torch.ones(1, 2), torch.tensor([10])
        base = coherence_loss(z_t, z_p, one, one, since, 4)
        self.assertGreater(float(base), 0.5)
        self.assertEqual(float(coherence_loss(z_t, z_p, one, one, since, 4, reset=torch.tensor([[1., 0.]]))), 0.0)
        self.assertTrue(torch.equal(coherence_loss(z_t, z_p, one, one, since, 4, reset=torch.zeros(1, 2)), base))

    def test_role_stats(self):
        """Same-dominant-role fraction, overlap, M3 conflicts and column sums on a hand-built step."""
        from dycon.modules.losses import role_stats
        z = torch.tensor([[[1., 0., 0.], [1., 0., 0.], [1., 0., 0.]], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]])
        P = z.unsqueeze(1).repeat(1, 3, 1, 1)                          # every copy = the team's rows
        known, alive = torch.ones(2, 3, 3), torch.ones(2, 3)
        G = (1 - torch.eye(3)).expand(2, 3, 3)
        st = role_stats(P, known, G, z, alive)
        self.assertEqual(float(st['same_role_frac']), 0.5)
        self.assertAlmostEqual(float(st['role_overlap']), 0.5, places=6)   # env 0: 1 for every pair, env 1: 0
        self.assertEqual(float(st['M3_conflict_rate']), 0.0)
        self.assertEqual(st['role_mass'].tolist(), [2.0, 0.5, 0.5])

    def test_warmup(self):
        """lambda ramps over div_warmup_frac of the TOTAL steps (user 2026-11-21), also with a freeze point."""
        from dycon.config import warmup_factor
        cfg = cpu_config(training={'total_steps': 1000}, loss={'div_warmup_frac': 0.25})
        self.assertEqual([warmup_factor(cfg, s) for s in (0, 125, 250, 900)], [0.0, 0.5, 1.0, 1.0])
        cfg = cpu_config(training={'total_steps': 1000, 'freeze_schedules_at': 500}, loss={'div_warmup_frac': 0.25})
        self.assertEqual(warmup_factor(cfg, 125), 0.5)                   # 0.25 x 1000, not 0.25 x 500
        self.assertEqual(warmup_factor(cpu_config(loss={'div_warmup_frac': 0.0}), 0), 1.0)
        default = cpu_config()                                            # 7.5M total -> ramp ends at 1.875M
        self.assertEqual(warmup_factor(default, 1875000), 1.0)
        self.assertEqual(warmup_factor(default, 937500), 0.5)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestModelAndLearner(unittest.TestCase):
    """Slot-id embedding and one learner update with every option."""

    DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)

    def test_id_embed(self):
        """Off: exactly the former parameters; on: an embedding and wider g_theta / f_loc inputs."""
        from dycon.modules.agent import DyConAgent
        torch.manual_seed(0)
        off = DyConAgent(cpu_config(), self.DIMS)
        torch.manual_seed(0)
        on = DyConAgent(cpu_config(model={'agent_id_embed': True}), self.DIMS)
        self.assertFalse(any('id_embed' in k for k in off.state_dict()))
        self.assertIn('consensus.id_embed.weight', on.state_dict())
        d = cpu_config().assumptions.agent_id_dim
        self.assertEqual(on.consensus.g_theta[0].in_features, off.consensus.g_theta[0].in_features + d)
        self.assertEqual(on.consensus.f_loc[0].in_features, off.consensus.f_loc[0].in_features + d)
        # Same initial weights for every module created before the embedding.
        self.assertTrue(torch.equal(off.encoder.agent_encode.weight, on.encoder.agent_encode.weight))

    def test_learner_with_every_option(self):
        """One update with margin, L_div, L_cap, invader gate, coherence reset and id embedding."""
        from test_dycon_learner import filled_method
        torch.manual_seed(0)
        cfg = cpu_config(training={'batch_size': 4, 'total_steps': 1000},
                         loss={'acc_margin': 0.05, 'lambda_div': 0.1, 'lambda_cap': 0.1, 'div_gate': 'invader',
                               'coh_reset_on_events': True, 'div_warmup_frac': 0.0},
                         model={'agent_id_embed': True})
        method = filled_method(cfg)
        stats = method.update(0.7, None, 500)
        for key in ('div_loss', 'cap_loss', 'acc_js', 'M3_conflict_rate', 'same_role_frac', 'role_overlap',
                    'role_mass_r0', 'role_mass_r1', 'role_mass_r2', 'lambda_div', 'lambda_cap'):
            self.assertIn(key, stats)
            self.assertTrue(math.isfinite(stats[key]), key)
        self.assertEqual(stats['lambda_div'], 0.1)

    def test_default_logs_new_statistics(self):
        """Plan losses on (calibrated weights): diagnostics logged; at step 0 the warm-up keeps the effective weights at 0."""
        from test_dycon_learner import filled_method
        torch.manual_seed(0)
        stats = filled_method(cpu_config(training={'batch_size': 4}, loss=PLAN_ON)).update(0.7, None, 0)
        for key in ('div_loss', 'cap_loss', 'same_role_frac', 'role_overlap', 'M3_conflict_rate'):
            self.assertIn(key, stats)
        self.assertNotIn('acc_js', stats)
        self.assertEqual((stats['lambda_div'], stats['lambda_cap'], stats['lambda_ent']), (0.0, 0.0, 0.0))

    def test_default_weights_after_warmup(self):
        """Calibrated weights (the 2026-11-21..24 default): after the warm-up the mode-A weights are in the loss; 0 = off."""
        from dycon.config import loss_weights
        from test_dycon_learner import filled_method
        torch.manual_seed(0)
        cfg = cpu_config(training={'batch_size': 4, 'total_steps': 1000}, loss=PLAN_ON)
        stats = filled_method(cfg).update(0.7, None, 500)                # past 0.25 x 1000
        self.assertEqual((stats['lambda_div'], stats['lambda_cap'], stats['lambda_ent']), loss_weights(cfg))
        self.assertEqual(stats['lambda_ent'], 0.0)                        # L_ent off by default (user, first test)
        for key in ('q_loss', 'div_loss', 'cap_loss', 'ent_loss', 'plan_entropy_frac', 'div_frac_td'):
            self.assertTrue(math.isfinite(stats[key]), key)
        torch.manual_seed(0)
        off = cpu_config(training={'batch_size': 4, 'total_steps': 1000}, loss={'lambda_div': 0.0, 'lambda_cap': 0.0})
        self.assertNotIn('lambda_div', filled_method(off).update(0.7, None, 500))
        torch.manual_seed(0)                                              # v2 default (2026-11-25): off as well
        self.assertNotIn('lambda_div', filled_method(cpu_config(training={'batch_size': 4, 'total_steps': 1000}))
                         .update(0.7, None, 500))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestNewDefaults(unittest.TestCase):
    """Defaults of 2026-11-21 (gate invader, coherence reset on, calibrated weights per observation mode);
    since 2026-11-25 (v2) the weights default to 0 and the calibrated ones are used with lambda_div / lambda_cap null."""

    def test_defaults_and_overrides(self):
        """Gate / reset / tau / cap fraction / warm-up defaults; per-mode weights; explicit values (0 = off)."""
        from dycon.config import from_cli, loss_weights
        cfg = from_cli([])[0]
        lo, a = cfg.loss, cfg.assumptions
        self.assertEqual((lo.div_gate, lo.coh_reset_on_events, lo.div_tau, lo.cap_max_frac, lo.div_warmup_frac),
                         ('invader', True, None, 0.5, 0.25))
        self.assertEqual((lo.div_form, lo.div_temp, lo.lambda_ent), ('sharp', None, 0.0))
        self.assertEqual((lo.lambda_div, lo.lambda_cap), (0.0, 0.0))                   # v2 default: off
        self.assertEqual(loss_weights(cfg), (0.0, 0.0, 0.0))
        self.assertEqual(loss_weights(cpu_config(loss=PLAN_ON)), (a.lambda_div_A, a.lambda_cap_A, 0.0))
        self.assertTrue(a.lambda_div_A > 0 and a.lambda_cap_A > 0 and a.lambda_div_B > 0 and a.lambda_cap_B > 0)
        self.assertTrue(a.lambda_ent_A > 0 and a.lambda_ent_B > 0)       # calibrated, used with lambda_ent: null
        for argv in (['--obs-mode', 'B'], ['--obs-mode', 'B', '--ego']):
            cfg_b = from_cli(argv)[0]
            self.assertEqual(loss_weights(cfg_b), (0.0, 0.0, 0.0))
            cfg_b.loss.lambda_div, cfg_b.loss.lambda_cap = None, None
            self.assertEqual(loss_weights(cfg_b), (a.lambda_div_B, a.lambda_cap_B, 0.0))
        self.assertEqual(loss_weights(from_cli(['--lambda-div', '0', '--lambda-cap', '0'])[0]), (0.0, 0.0, 0.0))
        self.assertEqual(loss_weights(from_cli(['--obs-mode', 'B', '--lambda-div', '0.3', '--lambda-ent', '0.1'])[0]),
                         (0.3, 0.0, 0.1))
        self.assertEqual(loss_weights(cpu_config(loss=dict(PLAN_ON, lambda_ent=None))),
                         (a.lambda_div_A, a.lambda_cap_A, a.lambda_ent_A))
        from dycon.config import div_tau
        self.assertEqual(div_tau(cfg), 0.0)
        self.assertAlmostEqual(div_tau(from_cli(['--div-form', 'hinge'])[0]), 1 / 3)
        self.assertEqual(div_tau(from_cli(['--div-form', 'hinge', '--div-tau', '0.2'])[0]), 0.2)
        self.assertEqual(from_cli(['--div-temp', '1.0'])[0].loss.div_temp, 1.0)
        for bad in (['--div-temp', '0'], ['--lambda-ent', '-0.1']):
            with self.assertRaises(ValueError):
                from_cli(bad)
        self.assertEqual(from_cli(['--div-gate', 'none'])[0].loss.div_gate, 'none')
        self.assertFalse(from_cli(['--no-coh-reset-on-events'])[0].loss.coh_reset_on_events)
        self.assertTrue(from_cli(['--coh-reset-on-events'])[0].loss.coh_reset_on_events)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            from_cli(['--coh-reset-on-events', '--no-coh-reset-on-events'])
        with self.assertRaises(ValueError):
            from_cli(['--lambda-div', '-1'])

    def test_report_and_notice(self):
        """The report names the calibrated weights; baselines get the DyCon-only notice for explicit flags only."""
        from dycon.config import assumption_report, from_cli
        cfg = from_cli([])[0]
        self.assertNotIn('(auto, mode A)', assumption_report(cfg))                    # v2 default: 0 = off
        cfg.loss.lambda_div, cfg.loss.lambda_cap = None, None
        report = assumption_report(cfg)
        self.assertIn('(auto, mode A)', report)
        self.assertIn('ends at step 1875000', report)
        for argv, expected in ((['--method', 'copa'], False), (['--method', 'aqmix', '--lambda-div', '0.5'], True),
                               (['--method', 'copa', '--no-coh-reset-on-events'], True)):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                from_cli(argv)
            self.assertEqual('DyCon plan only' in out.getvalue(), expected, argv)


def uniform_plan(n=3, m=3):
    """[1, n, n, m] plan copies with every row uniform (every row held, everyone active)."""
    P = torch.full((1, n, n, m), 1.0 / m)
    return P, torch.ones(1, n, n), torch.ones(1, n)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestSharp(unittest.TestCase):
    """Plan losses v2 (user, 2026-11-21): sharpened L_div / L_cap, L_ent, div_temp."""

    def test_diversity_sharp_cases(self):
        """(a) uniform rows cost > 0, (b) complementary one-hot rows 0, (c) identical one-hot rows the maximum 1."""
        from dycon.modules.losses import diversity_loss
        P, known, alive = uniform_plan()
        self.assertAlmostEqual(float(diversity_loss(P, known, alive, 1 / 3)), 0.0, places=6)   # v1 hinge: free (loophole)
        self.assertGreater(float(diversity_loss(P, known, alive, 0.0, form='sharp')), 0.0)          # (a)
        P, known, _, alive = plan([[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]] * 3)
        self.assertEqual(float(diversity_loss(P, known, alive, 0.0, form='sharp')), 0.0)            # (b)
        P, known, _, alive = plan([[[1., 0., 0.]] * 3] * 3)
        self.assertEqual(float(diversity_loss(P, known, alive, 0.0, form='sharp')), 1.0)            # (c)
        # Soft but clearly peaked rows are judged by their argmax: same as their one-hot version.
        P, known, _, alive = plan([[[.6, .3, .1], [.2, .7, .1], [.1, .1, .8]]] * 3)
        self.assertEqual(float(diversity_loss(P, known, alive, 0.0, form='sharp')), 0.0)

    def test_straight_through_gradient(self):
        """A flat row still gets a gradient (through the softmax), pushing the shared argmax down."""
        from dycon.modules.losses import capacity_loss, diversity_loss
        for fn, args in ((diversity_loss, (0.0,)), (capacity_loss, (0.5,))):
            L = torch.zeros(1, 3, 3, 3, requires_grad=True)
            P = torch.softmax(L, -1)
            known, alive = torch.ones(1, 3, 3), torch.ones(1, 3)
            fn(P, known, alive, *args, form='sharp').backward()
            self.assertGreater(float(L.grad.abs().sum()), 0.0, fn.__name__)
            self.assertTrue(bool((L.grad[..., 0] > 0).all()), fn.__name__)     # descent lowers role 0 (the argmax)

    def test_capacity_sharp(self):
        """Upper bound only on one-hot column sums; uniform rows whose argmaxes pile up are penalised."""
        from dycon.modules.losses import capacity_loss
        P, known, alive = uniform_plan()
        self.assertEqual(float(capacity_loss(P, known, alive, 0.5)), 0.0)              # v1: free
        self.assertEqual(float(capacity_loss(P, known, alive, 0.5, form='sharp')), 1.0)  # 3 on one role, bound 2
        P, known, _, alive = plan([[[.6, .4, 0.], [.6, .4, 0.], [.2, .7, .1]]] * 3)     # argmax 2 / 1 / 0: within
        self.assertEqual(float(capacity_loss(P, known, alive, 0.5, form='sharp')), 0.0)
        P, known, _, alive = plan([[[0., 0., 1.]] * 4] * 4)
        self.assertEqual(float(capacity_loss(P, known, alive, 0.5, form='sharp')), 4.0)

    def test_entropy(self):
        """L_ent: 1 for uniform rows, 0 for one-hot rows, 0 when gated off; unheld rows ignored."""
        from dycon.modules.losses import row_entropy_frac
        P, known, alive = uniform_plan()
        self.assertAlmostEqual(float(row_entropy_frac(P, known, alive)), 1.0, places=5)
        self.assertEqual(float(row_entropy_frac(P, known, alive, torch.zeros(1))), 0.0)
        Q, known, _, alive = plan([[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]] * 3)
        self.assertAlmostEqual(float(row_entropy_frac(Q, known, alive)), 0.0, places=6)
        mixed = torch.cat([P[:, :, :1], Q[:, :, 1:]], 2)                                # row 0 uniform in every copy
        known = torch.ones(1, 3, 3)
        self.assertAlmostEqual(float(row_entropy_frac(mixed, known, alive)), 1 / 3, places=5)
        known[:, :, 0] = 0
        self.assertAlmostEqual(float(row_entropy_frac(mixed, known, alive)), 0.0, places=6)

    def test_sharp_permutation_invariance(self):
        """Permuting the role axis changes neither sharp L_div, sharp L_cap nor L_ent."""
        from dycon.modules.losses import capacity_loss, diversity_loss, row_entropy_frac
        g = torch.Generator().manual_seed(5)
        P = torch.softmax(torch.randn(2, 5, 5, 3, generator=g) * 3, -1)
        known = torch.clamp((torch.rand(2, 5, 5, generator=g) < 0.8).float() + torch.eye(5), 0, 1)
        P = P * known.unsqueeze(-1)
        alive, gate = torch.ones(2, 5), torch.tensor([1., 1.])
        for perm in ([1, 2, 0], [2, 1, 0], [0, 2, 1]):
            Pp = P[..., perm]
            for fn, args in ((diversity_loss, (0.0, gate, 'sharp')), (capacity_loss, (0.5, gate, 'sharp'))):
                self.assertAlmostEqual(float(fn(P, known, alive, *args)), float(fn(Pp, known, alive, *args)), places=6)
            self.assertAlmostEqual(float(row_entropy_frac(P, known, alive, gate)),
                                   float(row_entropy_frac(Pp, known, alive, gate)), places=6)

    def test_div_temp_backward_only(self):
        """softmax(L / div_temp) as the soft part: same forward value, different gradient."""
        from dycon.modules.losses import diversity_loss
        g = torch.Generator().manual_seed(1)
        base = torch.randn(1, 3, 3, 3, generator=g) * 4
        known, alive = torch.ones(1, 3, 3), torch.ones(1, 3)
        out = []
        for temp in (None, 1.0):
            L = base.clone().requires_grad_(True)
            P = torch.softmax(L / 0.3, -1)
            soft = None if temp is None else torch.softmax(L / temp, -1)
            loss = diversity_loss(P, known, alive, 0.0, form='sharp', soft=soft)
            loss.backward()
            out.append((float(loss), L.grad.clone()))
        self.assertEqual(out[0][0], out[1][0])
        self.assertFalse(torch.allclose(out[0][1], out[1][1]))

    def test_ratios_logged(self):
        """Value and gradient ratios of an active term are finite and > 0; an off term is never in the loss."""
        from test_dycon_learner import filled_method
        torch.manual_seed(0)
        cfg = cpu_config(training={'batch_size': 4, 'total_steps': 1000},
                         loss={'lambda_div': 0.5, 'lambda_cap': 0.0, 'div_gate': 'none', 'div_warmup_frac': 0.0},
                         assumptions={'grad_frac_every': 1})
        stats = filled_method(cfg).update(0.7, None, 500)
        for key in ('div_frac_td', 'div_grad_frac_td', 'cap_frac_td', 'cap_grad_frac_td', 'ent_frac_td',
                    'ent_grad_frac_td', 'plan_entropy_frac'):
            self.assertTrue(math.isfinite(stats[key]), key)
        self.assertGreater(stats['div_grad_frac_td'], 0.0)
        self.assertTrue(math.isclose(stats['div_frac_td'], 0.5 * stats['div_loss'] / stats['q_loss'], rel_tol=1e-5))
        self.assertTrue(0.0 <= stats['plan_entropy_frac'] <= 1.0)
        self.assertEqual(stats['lambda_cap'], 0.0)

    def test_grad_ratios_leave_training_unchanged(self):
        """Measuring the gradient ratios (separate forward passes, forked RNG) changes no parameter."""
        import random
        from test_dycon_learner import filled_method
        params = []
        for every in (0, 1):
            cfg = cpu_config(training={'batch_size': 4, 'total_steps': 1000},
                             loss={'lambda_div': 0.5, 'div_gate': 'none', 'div_warmup_frac': 0.0},
                             assumptions={'grad_frac_every': every})
            torch.manual_seed(0)
            random.seed(0)
            method = filled_method(cfg)
            for _ in range(3):
                stats = method.update(0.7, None, 500)
            self.assertEqual('div_grad_frac_td' in stats, every == 1)
            params.append([p.detach().clone() for p in method.learner.optimizer.param_groups[0]['params']])
        for a, b in zip(*params):
            self.assertTrue(torch.equal(a, b))

    def test_presets(self):
        """off / div / div+cap: one finite CPU update each, with the expected effective weights."""
        from dycon.config import from_cli, loss_weights
        from test_dycon_learner import filled_method
        a = cpu_config().assumptions
        presets = {
            'off': (['--lambda-div', '0', '--lambda-cap', '0', '--lambda-ent', '0', '--div-gate', 'none',
                     '--no-coh-reset-on-events'], (0.0, 0.0, 0.0)),
            'default (v2)': ([], (0.0, 0.0, 0.0)),
            'div': (['--lambda-div', str(a.lambda_div_A)], (a.lambda_div_A, 0.0, 0.0)),
            'div+cap': (['--lambda-div', str(a.lambda_div_A), '--lambda-cap', str(a.lambda_cap_A)],
                        (a.lambda_div_A, a.lambda_cap_A, 0.0))}
        for name, (argv, weights) in presets.items():
            cfg = from_cli(argv + ['--device', 'cpu'])[0]
            self.assertEqual(loss_weights(cfg), weights, name)
            test_cfg = cpu_config(training={'batch_size': 4, 'total_steps': 1000},
                                  loss={k: cfg.loss[k] for k in ('lambda_div', 'lambda_cap', 'lambda_ent', 'div_gate',
                                                                 'coh_reset_on_events', 'div_form')})
            torch.manual_seed(0)
            stats = filled_method(test_cfg).update(0.7, None, 500)
            self.assertTrue(all(math.isfinite(v) for v in stats.values()), name)
            if name in ('off', 'default (v2)'):
                self.assertNotIn('lambda_div', stats)
            else:
                self.assertEqual((stats['lambda_div'], stats['lambda_cap'], stats['lambda_ent']), weights, name)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestGuard(unittest.TestCase):
    """PlanGuard warnings, drift flags (dycon/learner.py) and the metrics.csv drift tool (dycon/plan_ratios.py)."""

    def guard(self, **loss):
        from dycon.learner import PlanGuard
        base = dict(PLAN_ON, div_warmup_frac=0.25)
        base.update(loss)
        return PlanGuard(cpu_config(training={'total_steps': 1000000}, loss=base))

    def test_entropy_warning(self):
        """Counted from the end of the warm-up (250k here); warns once after > 100k steps above 0.9; re-armed."""
        g = self.guard()
        msgs = []
        for step in range(0, 350001, 10000):
            msgs += g.update(step, {'plan_entropy_frac': 0.95})
        self.assertEqual(msgs, [])                                   # 0-250k ignored, then exactly 100k
        msgs += g.update(360000, {'plan_entropy_frac': 0.95})
        self.assertEqual(len(msgs), 1)
        self.assertIn('since step 250,000', msgs[0])
        self.assertIn('near-uniform', msgs[0])
        self.assertEqual(g.update(370000, {'plan_entropy_frac': 0.5}), [])
        later = []
        for step in range(380000, 560001, 10000):
            later += g.update(step, {'plan_entropy_frac': 0.95})
        self.assertEqual(len(later), 1)

    def test_div_floor_and_drift(self):
        """After the warm-up a tiny div ratio warns once (div_above_1pct = 0); the drift table flags 1-30 %."""
        class Log:
            def __init__(self):
                self.rows = []

            def add_scalar(self, tag, value, step):
                self.rows.append((tag, value, step))
        g, log = self.guard(), Log()
        self.assertEqual(g.update(100000, {'div_frac_td': 0.001}, log), [])            # still in the warm-up
        msgs = g.update(300000, {'div_frac_td': 0.001, 'div_grad_frac_td': 0.5}, log)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(log.rows[-1][:2], ('div_above_1pct', 0.0))
        self.assertEqual(g.update(300100, {'div_frac_td': 0.001}, log), [])            # once only
        text = '\n'.join(g.drift_lines(300100, 'test'))
        self.assertIn('L_div', text)
        self.assertIn('DRIFT (value, grad)', text)
        self.assertIn('off: would-be', text)                                           # L_ent is off by default
        ok = self.guard()
        ok.update(300000, {'div_frac_td': 0.05, 'div_grad_frac_td': 0.1, 'cap_frac_td': 0.03, 'cap_grad_frac_td': 0.2})
        self.assertNotIn('DRIFT', '\n'.join(ok.drift_lines(300000, 'test')))

    def test_plan_ratios_flags(self):
        """dycon.plan_ratios: window means of a long-format metrics.csv and the drift flags."""
        import tempfile
        from dycon.plan_ratios import drift_flags, read_metrics, window_means
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metrics.csv'
            rows = ['env_steps,tag,value'] + ['%d,div_frac_td,%g' % (s, 0.004) for s in range(1000, 101000, 1000)] + \
                   ['%d,cap_frac_td,%g' % (s, 0.05) for s in range(1000, 101000, 1000)] + ['5,q_loss,nan']
            path.write_text('\n'.join(rows) + '\n')
            series = read_metrics(path, ('div_frac_td', 'cap_frac_td', 'q_loss'))
            m = window_means(series, 100000, 50000)
            self.assertAlmostEqual(m['div_frac_td'], 0.004)
            self.assertTrue(math.isnan(m['q_loss']))
        flags = drift_flags(m, {'div': True, 'cap': True, 'ent': False}, 0.01, 0.30)
        self.assertEqual(flags, {'div': ['value'], 'cap': []})


class TestDiagnosePlan(unittest.TestCase):
    """Helpers of dycon/diagnose_plan.py on hand-built steps (numpy only)."""

    def test_helpers(self):
        import numpy as np
        from dycon.diagnose_plan import defender_assigned, own_role_stats, pick_checkpoints, row_entropy
        P = np.array([[[1 / 3] * 3, [1., 0., 0.]], [[1., 0., 0.], [0., 1., 0.]]])
        known, alive = np.ones((2, 2)), np.ones(2)
        H = row_entropy(P, known, alive)
        self.assertEqual(len(H), 4)
        self.assertAlmostEqual(float(H[0]), 1.0, places=6)
        self.assertAlmostEqual(float(H[1:].max()), 0.0, places=6)
        self.assertEqual(len(row_entropy(P, known, np.array([1., 0.]))), 2)            # inactive copy owner ignored
        z_same = np.array([[.8, .1, .1], [.6, .2, .2], [.9, .05, .05]])
        z_mix = np.array([[.8, .1, .1], [.1, .8, .1], [.9, .05, .05]])
        self.assertEqual(own_role_stats(z_same, np.ones(3)), (1.0, 1.0))
        self.assertEqual(own_role_stats(z_mix, np.ones(3)), (0.0, 1 / 3))
        self.assertIsNone(own_role_stats(z_mix, np.array([1., 0., 0.])))
        self.assertTrue(defender_assigned(z_mix, np.ones(3), [1]))
        self.assertFalse(defender_assigned(z_mix, np.array([1., 0., 1.]), [1]))     # the defender is not active
        self.assertFalse(defender_assigned(z_same, np.ones(3), []))
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for s in (100, 4900, 5200, 7500):
                d = Path(tmp) / 'checkpoints' / ('step_%09d' % s)
                d.mkdir(parents=True)
                (d / 'agent.th').write_text('')
            picked = pick_checkpoints(tmp, ['5000', 'last'])
            self.assertEqual([(lab, st) for lab, st, _ in picked], [('5000', 4900), ('last', 7500)])


if __name__ == '__main__':
    unittest.main()
