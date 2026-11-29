"""Minimal vectorised environment for :class:`~dycon.env.dynamic_env.DynamicResourceEnv`.

COPA's ``SubprocVecEnv`` only forwards a fixed set of commands; DyCon's env
needs scenario resets, per-step dicts and event logs, so this module provides a
small generic version. Each worker owns one environment and executes method
calls sent over a pipe. Observation dicts from all workers are stacked into
arrays with a leading environment axis ``[B, ...]``.

Create the vector env *before* initialising CUDA in the parent process: the
workers are forked and CUDA must not be initialised before a fork.
"""
import multiprocessing as mp

import numpy as np


def _make_env(cfg_dict, worker_seed):
    """Build one environment inside a worker (top-level so it can be pickled)."""
    from dycon import paths
    paths.setup()
    from dycon.config import Cfg
    from dycon.env.dynamic_env import DynamicResourceEnv
    return DynamicResourceEnv(Cfg(cfg_dict), worker_seed)


def _worker(remote, cfg_dict, worker_seed):
    """Worker loop: receive ``(method, args)``, call it on the env, send the result back."""
    env = _make_env(cfg_dict, worker_seed)
    while True:
        method, args = remote.recv()
        if method == 'close':
            remote.close()
            break
        try:
            remote.send(('ok', getattr(env, method)(*args)))
        except Exception as error:      # forward the error to the parent instead of hanging
            import traceback
            remote.send(('error', traceback.format_exc() + repr(error)))


def stack(dicts):
    """Stack a list of per-env observation dicts into one dict of [B, ...] arrays."""
    return {k: np.stack([d[k] for d in dicts]) for k in dicts[0]}


class VecEnv:
    """``n`` dynamic environments, in subprocesses (n > 1) or in-process (n == 1).

    Args:
        cfg: DyCon configuration.
        n: Number of environments.
        base_seed: Worker ``r`` samples training scenarios with ``base_seed + 1000 * r``.
        in_process: Force in-process execution (tests, debugging).
    """
    def __init__(self, cfg, n, base_seed, in_process=False):
        """Start the workers (or build the local environments)."""
        self.n = int(n)
        cfg_dict = cfg.to_dict()
        seeds = [base_seed + 1000 * r for r in range(self.n)]
        self.local = in_process or self.n == 1
        if self.local:
            self.envs = [_make_env(cfg_dict, s) for s in seeds]
        else:
            ctx = mp.get_context('fork')
            self.remotes, self.procs = [], []
            for s in seeds:
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker, args=(child, cfg_dict, s), daemon=True)
                proc.start()
                child.close()
                self.remotes.append(parent)
                self.procs.append(proc)
        self.closed = False

    def call(self, method, args_per_env):
        """Call ``method(*args)`` on every env; ``args_per_env`` is a list of argument tuples."""
        if self.local:
            return [getattr(env, method)(*args) for env, args in zip(self.envs, args_per_env)]
        for remote, args in zip(self.remotes, args_per_env):
            remote.send((method, args))
        results = []
        for remote in self.remotes:
            status, value = remote.recv()
            if status == 'error':
                raise RuntimeError('Environment worker failed:\n' + value)
            results.append(value)
        return results

    def set_max_steps(self, T):
        """Episode length ``T`` for every env (length curriculum); call between episodes."""
        self.call('set_max_steps', [(int(T),)] * self.n)

    def reset(self, scenarios=None):
        """Reset every env (``scenarios[b]`` or a fresh training scenario if None)."""
        scenarios = scenarios if scenarios is not None else [None] * self.n
        return stack(self.call('reset', [(s,) for s in scenarios]))

    def step(self, actions):
        """Step every env with ``actions [B, N]``.

        Returns:
            ``(obs, rewards [B], dones [B], infos list)``.
        """
        results = self.call('step', [(a,) for a in np.asarray(actions)])
        obs, rew, done, info = zip(*results)
        return stack(obs), np.array(rew, dtype=np.float64), np.array(done), list(info)

    def event_logs(self):
        """Full event log of the current episode of every env."""
        return self.call('event_log', [()] * self.n)

    def close(self):
        """Stop the workers."""
        if self.closed:
            return
        if not self.local:
            for remote in self.remotes:
                remote.send(('close', None))
            for proc in self.procs:
                proc.join(timeout=5)
        self.closed = True
