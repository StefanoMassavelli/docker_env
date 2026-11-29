"""Background validation: evaluate checkpoints on Val in a separate process while training continues.

Training used to stop at every checkpoint for the Val evaluation (~37 s, about 13 % of a
5M-step run) and that evaluation ran on the training process's own random streams.
Now ``dycon.train`` saves the checkpoint, hands its directory to :class:`ValWorker` and
goes on training; the worker loads the checkpoint's weights exactly as
``dycon.evaluate`` does (``build(train=False)`` + ``load_for_eval``), runs the greedy
Val episodes, and returns the summary. The trainer applies the results in checkpoint
order (``val_history.csv``, TensorBoard, ``best_val/``, ``role_names.json``,
strategy matrix).

* Val numbers are those ``dycon.evaluate`` gives for the checkpoint (greedy, stored
  scenarios, eager execution, no fast math), and they no longer depend on, or
  disturb, the training process's state.
* One persistent worker (``spawn`` start method, so it is safe after CUDA is
  initialised); jobs are processed first-in first-out. It exits when the trainer
  closes it, or by itself within 5 s if the trainer process disappears.
* The worker ignores SIGINT (Ctrl+C is handled by the trainer, which stops it).
* If the worker dies, the remaining checkpoints are evaluated inline by
  :func:`evaluate_checkpoint` in the trainer (same function, same numbers).
* Second job kind ``periodic`` (``--eval-every``, user request 2026-11-19): the periodic
  evaluation of saved execution weights (:func:`dycon.periodic_eval.evaluate_point`, the
  final-eval procedure on the first 200 S5 scenarios). Jobs are keyed by ``(kind, step)`` and
  released in submission order.
"""
import multiprocessing as mp
import os
import queue
import signal
import traceback
from pathlib import Path


def evaluate_checkpoint(cfg, ckpt, step, run_dir, strategy=False, envs=None):
    """Val evaluation of one saved checkpoint (the work of one job).

    Args:
        cfg: Run configuration (``cfg.fast`` is ignored: evaluation is always eager).
        ckpt: Checkpoint directory (``agent.th`` etc.).
        step: Environment step of the checkpoint.
        run_dir: Run directory (the strategy matrix is written under it).
        strategy: Also record the strategy matrix (DyCon only).
        envs: Optional cache dict holding a ``VecEnv`` built for ``cfg`` (reused across jobs).

    Returns:
        Dict ``step, summary, n, confusion, role_names, role_purity, error``.
    """
    import numpy as np
    from dycon.env.scenario import load_set
    from dycon.env.vec_env import VecEnv
    from dycon.evaluate import evaluate_scenarios, summarize
    from dycon.methods import build, dims_from_obs
    from dycon.readout import name_roles
    envs = {} if envs is None else envs
    if 'val' not in envs:
        envs['val'] = VecEnv(cfg, cfg.evaluation.n_envs, cfg.seed, in_process=envs.get('in_process', False))
    venv = envs['val']
    method = build(cfg, dims_from_obs(venv.reset(), cfg), train=False)
    method.load_for_eval(ckpt)
    confusion = np.zeros((cfg.model.n_roles, 3))
    rows = evaluate_scenarios(method, venv, load_set(cfg.evaluation.val_set), cfg,
                              dict(method=cfg.method, seed=cfg.seed), confusion=confusion)
    out = dict(step=int(step), summary=summarize(rows), n=len(rows), confusion=confusion.tolist(),
               role_names=None, role_purity=None, error=None)
    if method.dycon:
        out['role_names'], out['role_purity'] = name_roles(confusion)
        if strategy:
            from dycon.strategy import record_checkpoint
            try:
                record_checkpoint(method, cfg, run_dir, step, out['role_names'])
            except Exception as error:      # a visual aid must never stop anything
                out['error'] = 'strategy recording failed: %r' % error
    return out


def run_job(kind, cfg, path, step, run_dir, strategy=False, envs=None):
    """One job: ``val`` (checkpoint on Val) or ``periodic`` (weights on the periodic-evaluation scenarios)."""
    if kind == 'periodic':
        from dycon.periodic_eval import evaluate_point, point_dir
        result = evaluate_point(cfg, path, step, point_dir(run_dir, step), envs)
        return dict(kind='periodic', step=int(step), result=result)
    out = evaluate_checkpoint(cfg, path, step, run_dir, strategy, envs)
    out['kind'] = 'val'
    return out


def _serve(cfg, run_dir, strategy, jobs, results, parent):
    """Worker loop: evaluate jobs until ``None`` arrives or the trainer (pid ``parent``) is gone."""
    import os
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from dycon import paths
    paths.setup()
    from dycon.config import Cfg
    cfg = Cfg(cfg)
    import torch
    torch.set_num_threads(1)
    envs = {}
    try:
        while True:
            try:
                job = jobs.get(timeout=5)
            except queue.Empty:
                if os.getppid() != parent:          # trainer killed (e.g. SIGKILL): do not linger
                    break
                continue
            if job is None:
                break
            kind, step, ckpt = job
            try:
                results.put(run_job(kind, cfg, ckpt, step, run_dir, strategy, envs))
            except Exception:
                results.put(dict(kind=kind, step=int(step), fatal=traceback.format_exc()))
    finally:
        if 'val' in envs:
            envs['val'].close()


class ValWorker:
    """Owns the background evaluator process.

    Args:
        cfg: Run configuration.
        run_dir: Run directory.
        strategy: Record the strategy matrix with every evaluation.
        background: False = evaluate inline at :meth:`submit` (tests / fallback).
    """
    def __init__(self, cfg, run_dir, strategy=False, background=True):
        """Start the worker process (nothing is evaluated yet)."""
        self.cfg, self.run_dir, self.strategy = cfg, Path(run_dir), strategy
        self.pending = []                     # submitted (kind, step) keys, in order
        self.paths = {}                       # (kind, step) -> weights / checkpoint directory
        self.done = {}                        # (kind, step) -> result, waiting to be released in order
        self.inline_envs = {'in_process': True}
        self.proc = None
        if background:
            ctx = mp.get_context('spawn')
            self.jobs, self.results = ctx.Queue(), ctx.Queue()
            # Not a daemon: it starts its own env worker processes. It exits on None (close), and by
            # itself if the trainer disappears without closing it.
            self.proc = ctx.Process(target=_serve, args=(cfg.to_dict(), str(run_dir), strategy, self.jobs,
                                                         self.results, os.getpid()), name='dycon-val')
            self.proc.start()
            import atexit
            atexit.register(self.close)       # never keep the interpreter alive on an early failure

    def submit(self, step, ckpt, kind='val'):
        """Queue the Val evaluation of a saved checkpoint (``kind='periodic'``: a periodic evaluation)."""
        key = (kind, int(step))
        self.pending.append(key)
        self.paths[key] = str(ckpt)
        if self.proc is not None and self.proc.is_alive():
            self.jobs.put((kind, int(step), str(ckpt)))
        else:
            self._inline(key)

    def _inline(self, key):
        """Evaluate in this process (no worker, or the worker died)."""
        kind, step = key
        self.done[key] = run_job(kind, self.cfg, self.paths[key], step, self.run_dir, self.strategy, self.inline_envs)

    def _collect(self, timeout):
        """Move finished results from the queue into ``done``; handle a dead worker."""
        if self.proc is None:
            return
        while True:
            try:
                r = self.results.get(timeout=timeout)
            except queue.Empty:
                break
            timeout = 0
            key = (r.get('kind', 'val'), r['step'])
            if 'fatal' in r:
                print('[val] %s evaluation of step %d failed in the worker; retrying inline:\n%s'
                      % (key[0], r['step'], r['fatal']), flush=True)
                self._inline(key)
            else:
                self.done[key] = r
        if not self.proc.is_alive():
            missing = [k for k in self.pending if k not in self.done]
            if missing:
                print('[val] the evaluation worker stopped (exit code %s); evaluating %d job(s) inline'
                      % (self.proc.exitcode, len(missing)), flush=True)
                for k in missing:
                    self._inline(k)

    def ready(self, wait=False):
        """Finished results in checkpoint order (only those whose predecessors are done too).

        Args:
            wait: Block until every submitted job is finished.
        """
        out = []
        while True:
            self._collect(timeout=1.0 if wait and self.pending and self.pending[0] not in self.done else 0)
            while self.pending and self.pending[0] in self.done:
                key = self.pending.pop(0)
                self.paths.pop(key, None)
                out.append(self.done.pop(key))
            if not wait or not self.pending:
                return out

    def close(self):
        """Stop the worker (pending jobs are dropped; call :meth:`ready` with ``wait=True`` first)."""
        if self.proc is None:
            return
        try:
            if self.proc.is_alive():
                self.jobs.put(None)
                self.proc.join(30)
        finally:
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(5)
            self.proc = None
