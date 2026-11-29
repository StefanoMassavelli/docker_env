"""Tests of dycon/render_perception.py (task 1: how agents see the scene).

* the entities drawn at full strength are exactly the agent's input (mask m[i] in
  mode A, live tracks ob_mask[i] in mode B);
* the script writes one panel per agent, side by side, in both modes.
"""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    from dycon_test_utils import cpu_config


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestPerception(unittest.TestCase):
    """Highlighted entities = input entities."""

    def check(self, mode):
        """For every active agent at a few steps, perceived() equals the encoder's mask."""
        from dycon.env.scenario import load_set
        from dycon.render_perception import draw_panel, perceived, replay
        cfg = cpu_config(obs={'mode': mode})
        sc = load_set('val35')[0]
        for step in (0, 12, 30):
            env, obs = replay(cfg, sc, step)
            N = env.n
            for i in range(N):
                if not env.world.agents[i].alive:
                    continue
                agents, lms, age = perceived(env, obs, i, mode)
                mask = obs['m'][i] if mode == 'A' else obs['ob_mask'][i]
                np.testing.assert_array_equal(np.concatenate([agents, lms]), np.asarray(mask) > 0)
                if mode == 'A':
                    self.assertTrue(agents[i])                     # an agent always sees itself in mode A
                    self.assertIsNone(age)
                else:
                    self.assertFalse(agents[i])                    # no self-track in mode B
                    self.assertTrue((age[np.asarray(mask) > 0] <= cfg.assumptions.modeB_track_ttl).all())
            self.assertEqual(draw_panel(env, obs, int(np.where(obs['alive'] > 0)[0][0]), mode, 't').size, (520, 550))

    def test_mode_A_mask(self):
        """Mode A: highlighted entities are the row m[i] of the visibility mask."""
        self.check('A')

    def test_mode_B_tracks(self):
        """Mode B: highlighted entities are the live tracks, with ages within the TTL."""
        self.check('B')

    def test_script_side_by_side(self):
        """Two --agent flags give two panels side by side; an inactive agent is refused."""
        from PIL import Image
        from dycon.render_perception import main
        with tempfile.TemporaryDirectory() as tmp, mock.patch('sys.stdout', new=io.StringIO()):
            for mode in ('A', 'B'):
                out = Path(tmp) / ('p%s.png' % mode)
                self.assertEqual(main(['--set', 'val35', '--scenario', '0', '--step', '5', '--agent', '0',
                                       '--agent', '1', '--obs_mode', mode, '--output', str(out)]), 0)
                with Image.open(out) as img:
                    self.assertEqual(img.size, (2 * 520 + 10, 550))
            with self.assertRaises(SystemExit):
                main(['--set', 'S3', '--scenario', '0', '--step', '5', '--agent', '5', '--output', tmp + '/x.png'])


if __name__ == '__main__':
    unittest.main()
