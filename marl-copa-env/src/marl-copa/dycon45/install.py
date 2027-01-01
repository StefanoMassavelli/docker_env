"""Plug DyCon v4.5 into the DyCon trainer / evaluator on top of :mod:`dycon44.install` (idempotent).

1. Applies :func:`dycon44.install.install` (which applies v4 to v4.4), so this entry also runs every older version.
2. ``dycon.config.load``: the base data also gains the ``v45:`` section (``enabled: false``: other runs load as before).
3. Results root: :func:`dycon.paths.results_root` ``('v4.5')``.
4. Agent factory: :class:`dycon45.agent.V45Agent` when ``cfg.v45.enabled``.
5. Child commands of the entry modules become ``-m dycon45.X``.
6. Intent labels: the first landmark the robot really used in the 12 steps after the window start (``touch`` of the
   environment, recorded before a taken resource reappears elsewhere); v4.2's label missed 98 to 99 % of the pick-ups.
7. Learner: ``L += lambda_val L_val + lambda_pred L_pred + lambda_int L_int`` (:func:`dycon45.agent.value_losses`).
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
V45_DEFAULTS = PKG / 'config' / 'defaults.yaml'
V45_CONFIG = PKG / 'config' / 'v45.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False, package='dycon45')             # package: whose entry modules the child processes run
LATER = {}                  # config sections of later versions: name -> default values (dycon46/install.py)


def v45_defaults():
    """The ``v45`` section of ``dycon45/config/defaults.yaml``."""
    import yaml
    return yaml.safe_load(V45_DEFAULTS.read_text())['v45']


def rewrite_cmd(cmd):
    """``-m dycon.X`` or ``dycon4*.X`` -> ``-m dycon45.X`` (v4.6: ``dycon46.X``) for the entry modules (in place)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.', 'dycon5.', 'dycon42.', 'dycon43.', 'dycon44.', 'dycon45.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = _STATE['package'] + '.' + mod[len(pre):]
    return cmd


def with_v45_config(argv):
    """argv with ``--config dycon45/config/v45.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(V45_CONFIG)]
    return argv


def first_touch(steps):
    """``[N]`` int64: the first ``touch`` >= 0 of each robot in ``steps`` (observations in time order), -1 if none."""
    import numpy as np
    t = np.stack([np.asarray(s['touch']) for s in steps])                  # [S, N]
    hit = t >= 0
    return np.where(hit.any(0), t[hit.argmax(0), np.arange(t.shape[1])], -1).astype(np.int64)


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon42 import install as v42_install
    from dycon43 import install as v43_install
    from dycon44 import install as v44_install
    v44_install.install()
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, train
    from dycon.paths import results_root
    from dycon4 import install as v4_install

    # 2. Config (dycon44's load + the v45 section; the merge refuses keys missing from the base).
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4``, ``v5``, ``v42``, ``v43``, ``v44`` and ``v45`` sections."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v42_install.v42_defaults('v5')
        data['v42'] = v42_install.v42_defaults()
        data['v43'] = v43_install.v43_defaults()
        data['v44'] = v44_install.v44_defaults()
        data['v45'] = v45_defaults()
        data.update(LATER)
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, v42_install.legacy_sections(yaml.safe_load(Path(path).read_text()) or {}))
        if overrides:
            data = C.merge(data, v42_install.legacy_sections(overrides))
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = results_root('v4.5')

    def results_dir(tag):
        """``<v4.5 results root>/<TAG>``."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 4. Agent factory, 6. intent labels (the recorder is dycon42's IntentRecorder).
    v44_factory = learner.DyConAgent
    rec = rollout.WindowRecorder
    rec.touch_labels = False
    base_reset, base_label = rec.reset, rec.label

    def reset(self):
        base_reset(self)
        if self.touch_labels and 'touch' not in self.keys:
            self.keys = self.keys + ('touch',)

    def label(self, seq, start):
        """First landmark each robot used after ``seq[start]`` (0 home, k = landmark k, -1 none)."""
        return first_touch(seq[start + 1:]) if self.touch_labels else base_label(self, seq, start)
    rec.reset, rec.label = reset, label

    def DyConAgent(cfg, dims):   # noqa: N802
        """The v4.5 agent if ``cfg.v45.enabled``, else v4.4's factory."""
        g = cfg.get('v45') or {}
        rec.touch_labels = bool(g.get('enabled'))
        if not g.get('enabled'):
            return v44_factory(cfg, dims)
        from dycon45.agent import V45_STATE_KEYS, V45Agent
        learner.STATE_KEYS = rollout.STATE_KEYS = V45_STATE_KEYS
        rec.delay, rec.t_end = int(g.int_delay), int(cfg.env.max_steps)
        if (cfg.get('v46') or {}).get('enabled'):
            from dycon46.agent import V46Agent
            return V46Agent(cfg, dims)
        return V45Agent(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes run the dycon45 entry modules.
    v44_run_jobs = jobs.run_jobs

    def run_jobs(job_list, *args, **kwargs):
        for job in job_list:
            rewrite_cmd(job.cmd)
        return v44_run_jobs(job_list, *args, **kwargs)
    jobs.run_jobs = run_seeds.run_jobs = run_jobs
    v44_build = run_seeds.build_jobs

    def build_jobs(*args, **kwargs):
        job_list, root = v44_build(*args, **kwargs)
        for job in job_list:
            rewrite_cmd(job.cmd)
        return job_list, root
    run_seeds.build_jobs = build_jobs

    # 7. Learner.
    v44_terms = learner.DyConLearner.loss_terms

    def loss_terms(self, b, T_r, step):
        """The base terms (TD) + the three losses of a v4.5 agent."""
        ag = self.agent
        if not getattr(ag, 'v45', False):
            return v44_terms(self, b, T_r, step)
        from dycon45.agent import value_losses
        ag._stash.clear()
        ag.collect = not ag.hand
        try:
            loss, named, extra = v44_terms(self, b, T_r, step)
        finally:
            ag.collect = False
        if ag._stash:
            l, stats = value_losses(ag, self, b)
            loss = loss + ag.lambda_val * l['val_loss'] + ag.lambda_pred5 * l['pred_loss'] + ag.lambda_int5 * l['int_loss']
            if 'neg_loss' in l:                                                       # v4.6
                loss = loss + ag.lambda_neg * l['neg_loss']
            named = dict(named, **l, **stats, total_loss=loss)
        ag._stash.clear()
        return loss, named, extra
    learner.DyConLearner.loss_terms = loss_terms

    _STATE['done'] = True
