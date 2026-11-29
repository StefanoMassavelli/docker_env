"""Tests of the colour / role readouts, the diagnostic target head, the GIF style and the terminal redraw.

Readouts (dycon/readout.py)
* behavioural colour and role on hand-made geometry;
* target-head labels on hand-made windows;
* naming of the latent roles (best permutation) and colour conflicts;
* D_* diagnostics of EpisodeTrace.

Target head
* it changes nothing in the policy: with L_target on or off the gradients of
  every policy / mixer / posterior parameter are identical;
* the replay windows carry a label; the loss trains the head;
* checkpoints without the head still load (head readout disabled).

Rendering / terminal
* agents are orange dots, the invader a black rhombus, the legend is drawn;
* the render script writes GIF and MP4;
* status lines are clipped to the terminal width (so redraws erase fully).
"""
import io
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

import numpy as np   # noqa: E402

from dycon import readout as R   # noqa: E402


def landmarks(positions_types, alive=None):
    """``e [8, 7]`` from 8 (x, y, type) tuples (type 0 home, 1-3 colours, 4 invader) and lm_alive."""
    e = np.zeros((8, 7), dtype=np.float32)
    for k, (x, y, ty) in enumerate(positions_types):
        e[k, :2] = (x, y)
        e[k, 2 + ty] = 1
    return e, np.ones(8, dtype=np.float32) if alive is None else np.asarray(alive, dtype=np.float32)


# home, red, green, blue, red, green, blue, invader
E, LM = landmarks([(0, 0, 0), (0.15, 0, 1), (0, 0.15, 2), (-0.15, 0, 3),
                   (0.9, 0.9, 1), (-0.9, 0.9, 2), (0.9, -0.9, 3), (0, -0.8, 4)])


def step(pos, vel, hold=None, alive=None, at=None, lm_alive=None):
    """One per-step readout dict for agents at ``pos`` moving with ``vel``."""
    pos, vel = np.asarray(pos, float), np.asarray(vel, float)
    n = len(pos)
    return dict(pos=pos, vel=vel, alive=np.ones(n) if alive is None else np.asarray(alive, float),
                hold=np.zeros(n, int) if hold is None else np.asarray(hold), e=E,
                lm_alive=LM if lm_alive is None else np.asarray(lm_alive, float),
                at=-np.ones(n, int) if at is None else np.asarray(at))


class TestBehaviouralReadout(unittest.TestCase):
    """Rule-based readout from positions only."""

    def test_committed_colour_and_role(self):
        """Heading to a visible resource -> its colour; holding -> deliver; towards invader -> defend."""
        s = step(pos=[(0, 0), (0, 0), (0, 0), (0, -0.3), (0, 0)],
                 vel=[(1, 0), (0, 1), (1, 0), (0, -1), (0, 0)],
                 hold=[0, 0, 2, 0, 0])
        r = R.readout(s, radius=0.2)
        self.assertEqual(r['colour'].tolist(), [R.RED, R.GREEN, R.NONE, R.NONE, R.NONE])
        self.assertEqual(r['target'].tolist(), [1, 2, -1, -1, -1])
        self.assertEqual(r['role'].tolist(), [R.COLLECT, R.COLLECT, R.DELIVER, R.DEFEND, R.IDLE])

    def test_invisible_or_behind_is_none(self):
        """Out of the radius, moving away, or a taken resource -> none."""
        s = step(pos=[(0, 0), (0, 0)], vel=[(-1, 0), (1, 0)])
        r = R.readout(s, radius=0.1)                                     # resources at 0.15: invisible
        self.assertEqual(r['colour'].tolist(), [R.NONE, R.NONE])
        r = R.readout(s, radius=0.2)
        self.assertEqual(r['colour'].tolist(), [R.BLUE, R.RED])          # blue is at (-0.15, 0)
        taken = LM.copy()
        taken[1] = 0
        r = R.readout(step(pos=[(0, 0)], vel=[(1, 0)], lm_alive=taken), radius=0.2)
        self.assertEqual(r['colour'].tolist(), [R.NONE])

    def test_inactive_agents(self):
        """Inactive slots have no colour and role -1."""
        r = R.readout(step(pos=[(0, 0)], vel=[(1, 0)], alive=[0]), radius=0.2)
        self.assertEqual((r['colour'][0], r['role'][0]), (R.NONE, -1))


class TestTargetLabel(unittest.TestCase):
    """Training label of the target head (window start, next W steps)."""

    def window(self, at_rows, pos_rows=None, hold0=0, vel0=(0, 0)):
        """Window of len(at_rows) + 1 steps for one agent."""
        steps = [step(pos=[(0.5, 0.5)], vel=[vel0], hold=[hold0])]
        for k, at in enumerate(at_rows):
            p = pos_rows[k] if pos_rows else (0.5, 0.5)
            steps.append(step(pos=[p], vel=[(0, 0)], at=[at]))
        return steps

    def test_collect_event_wins(self):
        """The first colour collected in the window is the label."""
        self.assertEqual(R.target_label(self.window([-1, 3, 1, -1]), 0.2).tolist(), [R.BLUE])

    def test_none_cases(self):
        """Holding at t, catching the invader, or defending at t -> none."""
        self.assertEqual(R.target_label(self.window([-1, 1, -1, -1], hold0=1), 0.2).tolist(), [R.NONE])
        self.assertEqual(R.target_label(self.window([-1, 4, 2, -1]), 0.2).tolist(), [R.NONE])
        defend = [step(pos=[(0, -0.3)], vel=[(0, -1)])] + self.window([-1] * 4)[1:]
        self.assertEqual(R.target_label(defend, 0.2).tolist(), [R.NONE])

    def test_closest_approach(self):
        """Without events: colour of the resource it gets closest to over the window."""
        path = [(0.6, -0.6), (0.75, -0.75), (0.85, -0.85), (0.6, -0.6)]   # towards the blue at (0.9, -0.9)
        self.assertEqual(R.target_label(self.window([-1] * 4, path), 0.2).tolist(), [R.BLUE])


class TestNamingAndConflicts(unittest.TestCase):
    """Latent-role naming and colour conflicts."""

    def test_name_roles_best_permutation(self):
        """Rows are latent roles; columns collect / defend / deliver."""
        conf = np.array([[1, 2, 30], [40, 0, 3], [5, 20, 1]])
        names, purity = R.name_roles(conf)
        self.assertEqual(names, ['deliver', 'collect', 'defend'])
        self.assertAlmostEqual(purity, 90 / conf.sum())
        names, purity = R.name_roles(np.zeros((3, 3)))
        self.assertTrue(math.isnan(purity))

    def test_colour_conflicts(self):
        """Three collectors on red (2 free reds) is a conflict; two is not."""
        role = np.array([R.COLLECT] * 3)
        self.assertEqual(R.colour_conflicts(np.array([R.RED] * 3), role, E, LM), 1)
        self.assertEqual(R.colour_conflicts(np.array([R.RED, R.RED, R.BLUE]), role, E, LM), 0)
        one_red = LM.copy()
        one_red[4] = 0
        self.assertEqual(R.colour_conflicts(np.array([R.RED, R.RED, R.BLUE]), role, E, one_red), 1)

    def test_episode_trace_diagnostics(self):
        """D_target_acc, D_colour_switch_rate and conflicts from hand-made steps."""
        from dycon.metrics import EpisodeTrace
        tr = EpisodeTrace()
        alive = np.ones(2)
        z = np.eye(3)[[0, 1]]
        P = np.ones((2, 2, 3)) / 3
        steps = [  # (behaviour colour, head colour, conflicts)
            ([R.RED, R.NONE], [R.RED, R.NONE], 0),
            ([R.RED, R.BLUE], [R.GREEN, R.BLUE], 1),
            ([R.RED, R.BLUE], [R.RED, R.BLUE], 0),
        ]
        for t, (cb, ch, nc) in enumerate(steps):
            read = dict(colour=np.array(cb), role=np.array([R.COLLECT, R.DEFEND]), conflicts=nc, head=np.array(ch))
            tr.add(t, 0.0, alive, 99, (P, np.ones((2, 2)), np.ones((2, 2)), z), (0, 0, 0), read)
        s = tr.summary([], 0.05, 10)
        self.assertAlmostEqual(s['D_target_acc'], 4 / 5)       # 5 non-none behaviour steps, 4 matched
        self.assertAlmostEqual(s['D_target_acc_all'], 5 / 6)
        self.assertEqual(s['D_colour_conflicts'], 1)
        self.assertAlmostEqual(s['D_colour_switch_rate'], 2 / 3)   # agent 0: R->G->R; agent 1: B->B
        np.testing.assert_array_equal(tr.confusion, [[3, 0, 0], [0, 3, 0], [0, 0, 0]])
        tr2 = EpisodeTrace()                                     # baseline: no head -> NaN
        tr2.add(0, 0.0, alive, 99, None, (0, 0, 0), dict(colour=np.array([0, 3]), role=np.array([0, 3]),
                                                          conflicts=0, head=None))
        s2 = tr2.summary([], 0.05, 10)
        self.assertTrue(math.isnan(s2['D_target_acc']))
        self.assertEqual(s2['D_colour_conflicts'], 0)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestTargetHead(unittest.TestCase):
    """The head is read-only with respect to the policy."""

    def filled(self, cfg):
        """Method with a buffer of labelled windows."""
        import torch
        from dycon.config import derived
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        from dycon.rollout import WindowRecorder
        torch.manual_seed(0)
        venv = VecEnv(cfg, 2, 1000, in_process=True)
        obs = venv.reset()
        method = build(cfg, dims_from_obs(obs, cfg))
        geo = derived(cfg)
        rec = WindowRecorder(2, geo.window, True, cfg.obs.mode,
                             lambda s: R.target_label(s, geo.rho_o, cfg.readout.cos_min))
        rec.reset()
        method.policy.reset(obs)
        for t in range(24):
            a, r = method.policy.act(obs, 0.5, 1.0)
            nobs, rew, _, _ = venv.step(a)
            rec.add(obs, a, rew, record=r)
            for w in rec.windows(t):
                self.assertEqual(w['target_label'].shape, (cfg.env.n_slots,))
                method.push(w)
            obs = nobs
        venv.close()
        return method

    def grads(self, method, use_target):
        """Gradients left by one update (optimiser step disabled), same batch and RNG."""
        import torch
        method.cfg.loss.use_target = use_target
        random.seed(1)
        torch.manual_seed(1)
        stats = method.update(0.7, None, 0)
        named = list(method.agent.named_parameters()) + \
            [('mixer.' + n, p) for n, p in method.learner.mixer.named_parameters()] + \
            [('post.' + n, p) for n, p in method.learner.posterior.named_parameters()]
        return stats, {n: (None if p.grad is None else p.grad.clone()) for n, p in named}

    def test_policy_gradients_unchanged(self):
        """L_target on or off: identical gradients for every non-head parameter; the head learns."""
        import torch
        cfg = cpu_config(training={'batch_size': 4})
        method = self.filled(cfg)
        method.learner.optimizer.step = lambda: None
        s_off, g_off = self.grads(method, False)
        s_on, g_on = self.grads(method, True)
        self.assertNotIn('target_loss', s_off)
        self.assertTrue(math.isfinite(s_on['target_loss']) and 0 <= s_on['target_acc'] <= 1)
        self.assertEqual(s_on['grad_norm'], s_off['grad_norm'])
        for name in g_on:
            if name.startswith('target_head.'):
                self.assertGreater(g_on[name].abs().sum().item(), 0, name)
                continue
            a, b = g_off[name], g_on[name]
            if a is None or b is None:
                self.assertTrue(a is None and b is None or (a if a is not None else b).abs().sum() == 0, name)
            else:
                self.assertTrue(torch.equal(a, b), name)

    def test_old_checkpoint_without_head_loads(self):
        """agent.th without target_head.* loads; the head readout is then disabled."""
        import torch
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        cfg = cpu_config()
        venv = VecEnv(cfg, 1, 0, in_process=True)
        method = build(cfg, dims_from_obs(venv.reset(), cfg), train=False)
        venv.close()
        with tempfile.TemporaryDirectory() as tmp:
            state = {k: v for k, v in method.agent.state_dict().items() if not k.startswith('target_head.')}
            torch.save(state, Path(tmp) / 'agent.th')
            with unittest.mock.patch('sys.stdout', new=io.StringIO()):
                method.load_for_eval(tmp)
            self.assertFalse(method.has_target_head)
            state['unknown.weight'] = torch.zeros(1)
            torch.save(state, Path(tmp) / 'agent.th')
            with self.assertRaises(RuntimeError):
                method.load_for_eval(tmp)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestRenderingStyle(unittest.TestCase):
    """GIF drawing and the render script."""

    def test_orange_agents_rhombus_invader(self):
        """Agent centres are orange; the invader is a black rhombus (corners of its box stay background)."""
        from dycon.dashboard import AGENT_COLOR, render_frame
        from dycon.env.dynamic_env import DynamicResourceEnv
        from dycon.env.scenario import load_set
        env = DynamicResourceEnv(cpu_config())
        obs = env.reset(load_set('val35')[0])
        inv = env.world.landmarks[7]
        inv.state.p_pos = np.array([0.0, 0.5])      # spawned at the edge (on the wall): move it to open ground
        img = np.asarray(render_frame(env, obs, roles=np.zeros(env.n, int), head=np.full(env.n, 3), step=0, ret=0.0,
                                      role_labels=['collect', 'defend', 'deliver'])).astype(int)

        def px(xy):
            return int((xy[0] + 1) / 2 * 700), int((1 - xy[1]) / 2 * 700)
        for a in env.world.agents:
            if a.alive:
                x, y = px(a.state.p_pos)
                self.assertLess(np.abs(img[y, x] - np.array(AGENT_COLOR)).sum(), 30)
        self.assertTrue(inv.alive)
        x, y = px(inv.state.p_pos)
        r = int(max(3, int(inv.size * 350)) * 1.6)
        self.assertLess(img[y, x].sum(), 60)                                 # centre: black
        self.assertGreater(img[min(y + r - 2, 699), min(x + r - 2, 699)].sum(), 150)   # box corner: not filled
        self.assertEqual(img.shape[:2], (740, 700))                         # arena 700 x 700 + legend strip
        self.assertLess(img[730].mean(), 80)                                 # legend strip below the arena

    def test_render_script_gif_and_mp4(self):
        """dycon.render writes a GIF and an MP4 for a stored scenario."""
        from dycon.config import dump
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        from dycon.render import main
        cfg = cpu_config(env={'max_steps': 4}, tag='unit')
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / 'ck'
            dump(cfg, ck)
            venv = VecEnv(cfg, 1, 0, in_process=True)
            build(cfg, dims_from_obs(venv.reset(), cfg)).save_eval(ck)
            venv.close()
            (ck / 'role_names.json').write_text(json.dumps(dict(role_names=['defend', 'collect', 'deliver'],
                                                                role_purity=0.8)))
            with unittest.mock.patch('sys.stdout', new=io.StringIO()):
                self.assertEqual(main(['--checkpoint', str(ck), '--scenario_set', 'S5', '--output', tmp + '/o']), 0)
                self.assertEqual(main(['--checkpoint', str(ck), '--scenario_set', 'val35', '--format', 'mp4',
                                       '--output', tmp + '/o']), 0)
            from PIL import Image
            with Image.open(Path(tmp) / 'o' / 'S5_0.gif') as gif:
                self.assertEqual(gif.n_frames, 5)
            self.assertGreater((Path(tmp) / 'o' / 'val35_0.mp4').stat().st_size, 1000)

    def test_role_display_names(self):
        """Weak matches are shown as 'role k (~name)'."""
        from dycon.dashboard import display_role_names, role_names_for
        self.assertEqual(display_role_names(None, math.nan, 3), ['role 0', 'role 1', 'role 2'])
        self.assertEqual(display_role_names(['defend', 'collect', 'deliver'], 0.9, 3), ['defend', 'collect', 'deliver'])
        self.assertEqual(display_role_names(['defend', 'collect', 'deliver'], 0.3, 3)[0], 'role 0 (~defend)')
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'meta.json').write_text(json.dumps(dict(step=1, roles=dict(role_names=['a', 'b', 'c'],
                                                                                    role_purity=0.7))))
            self.assertEqual(role_names_for(tmp), (['a', 'b', 'c'], 0.7))


class TestTerminalClipping(unittest.TestCase):
    """Status lines never wrap, so the in-place redraw erases the previous block."""

    def test_fit(self):
        """Lines longer than the terminal are cut to columns - 1."""
        from dycon.progress import fit
        self.assertEqual(fit('abc', 80), 'abc')
        self.assertEqual(len(fit('x' * 200, 80)), 79)

    def test_display_redraw_moves_up_drawn_rows(self):
        """The block is clipped to the width and the next redraw moves up exactly that many rows."""
        from unittest import mock
        from dycon import jobs
        from dycon.jobs import Display
        job = jobs.Job(name='dycon/seed1001', cmd=['true'], out=Path('/nonexistent'), log=Path('/nonexistent.log'),
                       total_steps=5000000)
        job.state = 'running'
        buf = io.StringIO()
        with mock.patch.object(jobs, 'terminal_columns', return_value=60), mock.patch('sys.stdout', new=buf):
            d = Display(tty=True, refresh=0)
            d.tty = True
            d.block([job], force=True)
            first = buf.getvalue()
            d.block([job], force=True)
        lines = first.rstrip('\n').split('\n')
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(len(line) <= 59 for line in lines))
        self.assertIn('\033[2F\033[J', buf.getvalue()[len(first):])


if HAS_TORCH:
    import unittest.mock   # noqa: E402,F401
    from dycon_test_utils import cpu_config   # noqa: E402

if __name__ == '__main__':
    unittest.main()
