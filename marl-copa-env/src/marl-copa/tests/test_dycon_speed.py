"""Tests of the training speed-ups (identical results) and the fast-math switch.

* the DyCon MHA (no NaN-check sync) gives bit-identical outputs to COPA's MHA, same parameter names;
* readout_batch == readout per environment;
* trees_numpy == tree_numpy (one host copy instead of many);
* the background Val worker gives exactly the summary of an inline evaluation of the same
  checkpoint with the training method, and results come back in checkpoint order;
* a tiny end-to-end training run writes val_history / best_val through the worker;
* fast math: default on, --no_fast off, no-op on the CPU.
"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402

if HAS_TORCH:
    import numpy as np
    import torch
    from dycon_test_utils import cpu_config


def rollout_obs(cfg, steps=40, n_envs=3):
    """Observations of a short random rollout (several envs)."""
    from dycon.env.vec_env import VecEnv
    venv = VecEnv(cfg, n_envs, 4321, in_process=True)
    obs = venv.reset()
    rng = np.random.default_rng(0)
    out = []
    for _ in range(steps):
        obs, _, _, _ = venv.step(rng.integers(0, 5, (n_envs, cfg.env.n_slots)))
        out.append(obs)
    venv.close()
    return out


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestIdentical(unittest.TestCase):
    """Speed-ups that must not change any number."""

    def test_mha_bit_identical(self):
        """Same weights, same inputs -> exactly the same output; state dicts interchangeable."""
        from dycon import paths
        paths.setup()
        from modules.attention import MHA as CopaMHA
        from dycon.modules.encoder import MHA
        torch.manual_seed(0)
        ref = CopaMHA(16, 16, 2)
        new = MHA(16, 16, 2)
        new.load_state_dict(ref.state_dict())
        self.assertEqual(list(new.state_dict()), list(ref.state_dict()))
        x = torch.randn(5, 9, 16)
        m = (torch.rand(5, 4, 9) > 0.4).float()
        m[:, :, 0] = 1
        self.assertTrue(torch.equal(new(x, m), ref(x, m)))

    def test_readout_batch(self):
        """Batched readout equals the per-environment readout."""
        from dycon.config import derived
        from dycon.readout import readout, readout_batch
        cfg = cpu_config()
        rho = derived(cfg).rho_o
        keys = ('pos', 'vel', 'alive', 'hold', 'e', 'lm_alive')
        n_roles = set()
        for obs in rollout_obs(cfg):
            got = readout_batch(obs, rho, 0.5)
            for b in range(obs['alive'].shape[0]):
                one = readout({k: obs[k][b] for k in keys}, rho, 0.5)
                for k in ('colour', 'target', 'role'):
                    np.testing.assert_array_equal(got[k][b], one[k])
                n_roles.update(one['role'].tolist())
        self.assertGreater(len(n_roles), 1)

    def test_trees_numpy(self):
        """One copy per dtype gives the same arrays (values, dtypes, shapes, key order)."""
        from dycon.rollout import tree_numpy, trees_numpy
        ds = [dict(a=torch.randn(2, 3), b=torch.arange(4)), dict(c=torch.ones(()), d=torch.zeros(2, dtype=torch.bool)),
              dict(e=torch.randn(1, 2, 2))]
        for got, d in zip(trees_numpy(ds), ds):
            ref = tree_numpy(d)
            self.assertEqual(list(got), list(ref))
            for k in ref:
                self.assertEqual(got[k].dtype, ref[k].dtype)
                np.testing.assert_array_equal(got[k], ref[k])

    def test_val_worker_equals_inline(self):
        """Worker result == inline evaluation of the same weights with the training method; order kept."""
        from dycon.config import dump
        from dycon.env.scenario import load_set
        from dycon.env.vec_env import VecEnv
        from dycon.evaluate import evaluate_scenarios, summarize
        from dycon.methods import build, dims_from_obs
        from dycon.val_worker import ValWorker
        cfg = cpu_config(env={'max_steps': 6}, evaluation={'n_envs': 4})
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            dump(cfg, run)
            venv = VecEnv(cfg, cfg.evaluation.n_envs, cfg.seed, in_process=True)
            threads = torch.get_num_threads()
            torch.set_num_threads(1)                 # as in dycon.train and the worker (CPU reduction order)
            self.addCleanup(torch.set_num_threads, threads)
            torch.manual_seed(3)
            method = build(cfg, dims_from_obs(venv.reset(), cfg), train=True)
            ref = summarize(evaluate_scenarios(method, venv, load_set(cfg.evaluation.val_set), cfg,
                                               dict(method=cfg.method, seed=cfg.seed)))
            venv.close()
            for step in (10, 20):
                ck = run / 'checkpoints' / ('step_%09d' % step)
                ck.mkdir(parents=True)
                method.save(ck)
            worker = ValWorker(cfg, run, strategy=True)
            try:
                worker.submit(10, run / 'checkpoints' / 'step_000000010')
                worker.submit(20, run / 'checkpoints' / 'step_000000020')
                res = worker.ready(wait=True)
            finally:
                worker.close()
            self.assertEqual([r['step'] for r in res], [10, 20])
            diff = {k: (res[0]['summary'][k], ref[k]) for k in ref if res[0]['summary'][k] != ref[k]}
            self.assertEqual(diff, {})
            self.assertIsNotNone(res[0]['role_names'])
            self.assertTrue((run / 'strategy' / 'step_000000020.npz').exists())

    def test_inline_fallback(self):
        """Without a worker process the same function runs inline."""
        from dycon.val_worker import ValWorker
        cfg = cpu_config(env={'max_steps': 6})
        from dycon.config import dump
        from dycon.env.vec_env import VecEnv
        from dycon.methods import build, dims_from_obs
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            dump(cfg, run)
            venv = VecEnv(cfg, 1, 0, in_process=True)
            method = build(cfg, dims_from_obs(venv.reset(), cfg), train=True)
            venv.close()
            ck = run / 'checkpoints' / 'step_000000005'
            ck.mkdir(parents=True)
            method.save(ck)
            worker = ValWorker(cfg, run, background=False)
            worker.submit(5, ck)
            self.assertEqual([r['step'] for r in worker.ready()], [5])


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestTrainingRun(unittest.TestCase):
    """End to end: a tiny run evaluates its checkpoints through the worker."""

    def test_tiny_run(self):
        """2 checkpoints -> 2 Val rows, best_val, role names."""
        from dycon import train
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            code = train.main(['--tag', 'unit', '--output', str(out), '--device', 'cpu', '--total_steps', '96',
                               '--n_envs', '2', '--config', str(self.small_config(tmp))])
            self.assertEqual(code, 0)
            with open(out / 'val_history.csv') as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 1 + 2)
            self.assertTrue((out / 'best_val' / 'agent.th').exists())
            self.assertTrue(any((out / 'checkpoints').glob('step_*/role_names.json')))

    @staticmethod
    def small_config(tmp):
        """User YAML for a tiny run (short episodes, small batch, frequent checkpoints)."""
        p = Path(tmp) / 'small.yaml'
        p.write_text('env:\n  max_steps: 24\ntraining:\n  batch_size: 4\n  checkpoint_every: 48\n'
                     'evaluation:\n  n_envs: 4\ninherited_from_copa:\n  update_every: 16\n')
        return p


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestFastFlag(unittest.TestCase):
    """cfg.fast switch."""

    def test_flag(self):
        """Default on, --no_fast off; nothing happens on the CPU."""
        from dycon.config import from_cli
        from dycon.fast import enable_fast
        cfg = cpu_config()
        self.assertTrue(cfg.fast)
        self.assertFalse(from_cli(['--no_fast'])[0].fast)
        self.assertFalse(enable_fast(cfg, object()))


if __name__ == '__main__':
    unittest.main()
