"""Plug DyCon v4.2 into the DyCon trainer / evaluator on top of :mod:`dycon4.install` (idempotent; no file edited).

1. Applies :func:`dycon4.install.install` (v4 section, v4 agent factory, job exploration, child rewrite).
2. ``dycon.config.load``: the base data also gains the ``v5:`` and ``v42:`` sections of ``dycon42/config/defaults.yaml``
   (both ``enabled: false``), so every other run loads as before. The ``v5:`` section is the one of the archived
   ``dycon5`` (user 2026-12-17: v5 archived, ``archive/v5/``); v4.2 builds its agent through v5's latent path.
3. Results root ``<results root>/<TAG>`` = :func:`dycon.paths.results_root` ``('v4.2')``: ``$DYCON_RESULTS_ROOT`` or
   ``results/<YYYY-MM-DD>_v4.2/data`` (user 2026-12-17, was ``results_v42/``).
4. Agent factory: :class:`dycon42.explicit.V42Agent` when ``cfg.v42.enabled``, else v4's; a v5-only config
   (``v5.enabled`` without ``v42.enabled``) is refused (archived).
5. Child commands ``-m dycon.X`` / ``dycon4.X`` / ``dycon5.X`` become ``-m dycon42.X`` for the entry modules.
6. Intent labels: :class:`IntentRecorder` (as the deleted DyCon_Mag1's) pushes every window ``v42.int_delay`` steps
   late with ``intent_label [N]`` = the map slot within ``r_reach`` of the agent's position 12 steps after the window
   start (:func:`intent_labels`).
7. Learner: ``L += lambda_job L_job + lambda_pred L_pred + lambda_int L_int`` for a v42 agent (:func:`dycon42.agent.v42_losses`).
8. Strategy matrix: :func:`dycon.strategy.replay` records the v42 claim tables (:func:`dycon42.viz.replay`).
9. Replay memory (user 2026-12-14, after the RAM incident): every window is stored compactly (:func:`compact_window`:
   float32 arrays except the reward become float16; the learner casts the batch back to float32).
"""
import collections
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
V42_DEFAULTS = PKG / 'config' / 'defaults.yaml'
V42_CONFIG = PKG / 'config' / 'v42.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)
KEEP_F32 = ('r', 'r_ind', 's0_jseed', 's0_tstep')   # rewards and integer-valued floats (hash seed, step) stay exact


def compact_window(w):
    """Window dict with every float32 / float64 array (except :data:`KEEP_F32`) stored as float16, in place.

    Every other array that is a view is copied, so no window keeps its step's whole state block alive.
    Halves the replay memory; ``dycon.learner.DyConLearner._batch_to_torch`` casts every non-integer field back to
    float32. Values are positions in [-1, 1], ages, masks, hidden states and messages: float16 keeps 3 significant
    digits (position error <= 5e-4 sim units), well below the observation noise.
    """
    for k, v in w.items():
        if not isinstance(v, np.ndarray):
            continue
        if k not in KEEP_F32 and v.dtype in (np.float32, np.float64):
            w[k] = v.astype(np.float16)
        elif v.base is not None:
            # a view (e.g. s0_* = one row of the step's whole state block) would keep its base alive in the replay:
            # 266 KB per window measured for Mag2 (2026-12-14) -> store an independent copy
            w[k] = v.copy()
    return w


def v42_root():
    """Folder of new v4.2 runs: :func:`dycon.paths.results_root` ``('v4.2')``."""
    from dycon.paths import results_root
    return results_root('v4.2')


def v42_defaults(section='v42'):
    """One section (``v42`` or ``v5``) of ``dycon42/config/defaults.yaml``."""
    import yaml
    return yaml.safe_load(V42_DEFAULTS.read_text())[section]


def intent_labels(item, r_reach):
    """``[N]`` int64: map slot within ``r_reach`` of each agent's position at this step (-1 if none / inactive)."""
    own = np.asarray(item['o'])[:, 2:4]
    ent = np.asarray(item['e'])[:8, :2]
    d = np.linalg.norm(own[:, None, :] - ent[None, :, :], axis=-1)               # [N, 8]
    lab = d.argmin(-1)
    ok = (d.min(-1) < r_reach) & (np.asarray(item['alive']) > 0)
    return np.where(ok, lab, -1).astype(np.int64)


def rewrite_cmd(cmd):
    """``-m dycon.X | dycon4.X | dycon5.X`` -> ``-m dycon42.X`` for the entry modules (in place; returns cmd)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.', 'dycon5.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = 'dycon42.' + mod[len(pre):]
    return cmd


def legacy_sections(d):
    """Configs written before the 2026-12-15 rename (DyCon v6 -> v4.2) have a ``v6:`` section: read it as ``v42:``."""
    if isinstance(d, dict) and 'v6' in d:
        d = dict(d)
        old = d.pop('v6') or {}
        d['v42'] = {**old, **(d.get('v42') or {})}
    return d


def with_v42_config(argv):
    """argv with ``--config dycon42/config/v42.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(V42_CONFIG)]
    return argv


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon4 import install as v4_install
    v4_install.install()
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, strategy, train

    # 2. Config.
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4``, ``v5`` and ``v42`` sections."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v42_defaults('v5')
        data['v42'] = v42_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, legacy_sections(yaml.safe_load(Path(path).read_text()) or {}))
        if overrides:
            data = C.merge(data, legacy_sections(overrides))
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = v42_root()

    def results_dir(tag):
        """``<v4.2 results root>/<TAG>``."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 4. Agent factory.
    v4_factory = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802
        """``V42Agent`` if ``cfg.v42.enabled`` (``v42.jobs: latent`` is refused by its check), else the v4 factory."""
        g = cfg.get('v42') or {}
        if g.get('enabled'):
            from dycon42.agent import V42_STATE_KEYS
            from dycon42.explicit import V42Agent
            learner.STATE_KEYS = rollout.STATE_KEYS = V42_STATE_KEYS
            IntentRecorder.delay = int(g.get('int_delay', 8))
            IntentRecorder.r_reach = float(g.get('r_reach', 0.1))
            IntentRecorder.t_end = int(cfg.env.max_steps)
            return V42Agent(cfg, dims)
        IntentRecorder.delay = 0
        if (cfg.get('v5') or {}).get('enabled'):
            raise ValueError('DyCon v5 is archived (user 2026-12-17), see archive/v5/; not runnable from dycon42')
        return v4_factory(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes run the dycon42 entry modules.
    v4_run_jobs = jobs.run_jobs

    def run_jobs(job_list, *args, **kwargs):
        for job in job_list:
            rewrite_cmd(job.cmd)
        return v4_run_jobs(job_list, *args, **kwargs)
    jobs.run_jobs = run_seeds.run_jobs = run_jobs
    v4_build = run_seeds.build_jobs

    def build_jobs(*args, **kwargs):
        job_list, root = v4_build(*args, **kwargs)
        for job in job_list:
            rewrite_cmd(job.cmd)
        return job_list, root
    run_seeds.build_jobs = build_jobs

    # 6. Intent labels: delayed window push (the deleted DyCon_Mag1's recorder, configured from the v42 section).
    base_rec = rollout.WindowRecorder

    class IntentRecorder(base_rec):
        """:class:`dycon.rollout.WindowRecorder` that, for a v42 run (``delay > 0``), pushes windows ``delay`` steps
        late with ``intent_label``; unchanged otherwise."""
        delay = 0
        r_reach = 0.1
        t_end = None

        def reset(self):
            super().reset()
            if self.delay:
                self.steps = [collections.deque(maxlen=self.W + 2 + self.delay) for _ in range(self.B)]
                if 'lm_alive' not in self.keys:          # true landmark activity: the L_map label (training only)
                    self.keys = self.keys + ('lm_alive',)

        def label(self, seq, start):
            """Intent label of the window that starts at ``seq[start]`` (``seq[-1]`` = 12 steps later); v4.5 replaces it."""
            return intent_labels(seq[-1], self.r_reach)

        def windows(self, t):
            return [compact_window(w) for w in self._windows(t)]

        def _windows(self, t):
            D = self.delay
            if not D:
                return super().windows(t)
            if t == 0 or t % (self.W - 1) != 0:
                return []
            backs = []
            if t - D >= self.W - 1:
                backs.append((D, True))
            if self.t_end is not None and t == self.t_end - 1:
                backs += [(bk, False) for bk in range(D - (self.W - 1), -1, -(self.W - 1)) if t - bk >= self.W - 1]
            out = []
            for b in range(self.B):
                seq = list(self.steps[b])
                for back, labelled in backs:
                    end = len(seq) - back
                    win, pre = seq[end - self.W:end], seq[:end - self.W][-2:]
                    w = {k: np.stack([s[k] for s in win]) for k in self.keys + ('a', 'r') if k in win[0]}
                    w['delay'] = win[0]['delay']
                    if self.label_fn is not None:
                        w['target_label'] = self.label_fn([s['readout'] for s in win])
                    if self.dycon:
                        w.update({'s0_' + k: v for k, v in win[0]['state'].items()})
                        w.update(self._history(pre, win[0]))
                    n = np.asarray(win[0]['alive']).shape[0]
                    w['intent_label'] = self.label(seq, end - self.W) if labelled else \
                        np.full(n, -1, dtype=np.int64)
                    out.append(w)
            return out
    rollout.WindowRecorder = IntentRecorder
    rollout.LONG_KEYS.add('intent_label')

    # 7. Learner: v42 losses.
    base_terms = learner.DyConLearner.loss_terms

    def loss_terms(self, b, T_r, step):
        """Base terms + ``lambda_job L_job + lambda_pred L_pred + lambda_int L_int`` for a v42 agent."""
        ag = self.agent
        if not getattr(ag, 'v42', False):
            return base_terms(self, b, T_r, step)
        from dycon42.agent import v42_losses
        ag._stash.clear()
        ag.collect = True
        try:
            loss, named, extra = base_terms(self, b, T_r, step)
        finally:
            ag.collect = False
        l_job, l_pred, l_int, acc = v42_losses(ag, b)
        l_map = None
        if ag.lmerge is not None and ag.lambda_map > 0 and 'lm_alive' in b and ag._stash[0].get('map_soft') is not None:
            from dycon42.lmerge import map_loss
            l_map = map_loss([(s['map_soft'], s['alive']) for s in ag._stash], b['e'], b['lm_alive'])
        rounds = sum(s['rounds_mean'] for s in ag._stash) / max(1, len(ag._stash)) if ag._stash and \
            'rounds_mean' in ag._stash[0] else None
        ag._stash.clear()
        loss = loss + ag.lambda_job6 * l_job + ag.lambda_pred * l_pred + ag.lambda_int * l_int
        if l_map is not None:
            loss = loss + ag.lambda_map * l_map
        named = dict(named, job_loss=l_job, pred_loss=l_pred, int_loss=l_int, int_acc=acc, total_loss=loss)
        if l_map is not None:
            named['map_loss'] = l_map
        if rounds is not None:
            named['rounds_used'] = rounds
        return loss, named, extra
    learner.DyConLearner.loss_terms = loss_terms

    # 8. Strategy matrix of a v42 agent: the claim tables.
    base_replay = strategy.replay

    def replay(agent, cfg, scenario):
        """:func:`dycon.strategy.replay`, with the v42 claim tables for a v42 agent."""
        if getattr(agent, 'v42', False):
            from dycon42 import viz
            return viz.replay(agent, cfg, scenario)
        return base_replay(agent, cfg, scenario)
    strategy.replay = replay
    _STATE['done'] = True
