"""Tests of the episode-length schedule (task 5).

* T(step) = clip(T0 + (Tmax - T0) step / total, T0, Tmax), config validation;
* dashboard GIFs last T(weights step) when the schedule is on, 145 steps otherwise;
* evaluation (Val selection, reported tests) always uses the fixed 145-step protocol,
  even in a run trained with --length_curriculum;
* the vector env applies a per-iteration length.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    from dycon_test_utils import cpu_config


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestLength(unittest.TestCase):
    """Schedule, GIFs, fixed evaluation."""

    def test_schedule(self):
        """60 at step 0, 300 at the end, linear in between, clipped; flag default off."""
        from dycon.config import episode_length, from_cli
        cfg = cpu_config(training={'total_steps': 1000})
        self.assertEqual([episode_length(cfg, s) for s in (0, 500, 1000, 5000)], [60, 180, 300, 300])
        self.assertFalse(cfg.length_curriculum)
        self.assertTrue(from_cli(['--length_curriculum'])[0].length_curriculum)
        with self.assertRaises(ValueError):
            cpu_config(assumptions={'length_T0': 400})

    def test_gif_length_follows_weights_step(self):
        """Step 0 -> 60-step GIF; schedule off -> 145."""
        from PIL import Image
        from dycon.config import dump
        from dycon.dashboard import render_task
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        cfg = cpu_config(tag='unit')
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / 'live'
            dump(cfg, live)
            venv = VecEnv(cfg, 1, 0, in_process=True)
            build(cfg, dims_from_obs(venv.reset(), cfg)).save_eval(live)
            venv.close()
            spec = cfg.dashboard.views.train.to_dict()
            for sched, expect in ((True, 60), (False, 145)):
                out = Path(tmp) / ('g%d.gif' % sched)
                res = render_task(str(live), 'train', spec, 7, 0, 1, str(out), 12, 0, sched)
                self.assertNotIn('error', res, res.get('error'))
                self.assertEqual(res['length'], expect)
                with Image.open(out) as gif:
                    self.assertEqual(gif.n_frames, expect + 1)

    def test_evaluation_stays_145(self):
        """A curriculum run is still evaluated on 145-step episodes; set_max_steps changes training envs only."""
        from dycon.env.scenario import load_set
        from dycon.env.vec_env import VecEnv
        from dycon.evaluate import evaluate_scenarios
        from dycon.methods import build, dims_from_obs
        cfg = cpu_config(length_curriculum=True)
        venv = VecEnv(cfg, 1, 0, in_process=True)
        method = build(cfg, dims_from_obs(venv.reset(), cfg), train=False)
        keep = []
        evaluate_scenarios(method, venv, load_set('val35')[:1], cfg, keep=keep)
        self.assertEqual(len(keep[0][1].reward), 145)
        venv.set_max_steps(60)
        obs = venv.reset()
        done = False
        for t in range(60):
            obs, _, done, _ = venv.step(np.zeros((1, cfg.env.n_slots), dtype=np.int64))
        self.assertTrue(bool(done[0]))
        self.assertEqual(cfg.env.max_steps, 145)                   # the run's config is untouched
        venv.close()


if __name__ == '__main__':
    unittest.main()
