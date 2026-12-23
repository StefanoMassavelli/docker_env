"""Plug DyCon v4.3 into the DyCon trainer / evaluator on top of :mod:`dycon42.install` (idempotent; no file edited).

1. Applies :func:`dycon42.install.install` (v4, v5, v42 sections, v4.2 factory, intent labels, v4.2 losses).
2. ``dycon.config.load``: the base data also gains the ``v43:`` section of ``dycon43/config/defaults.yaml``
   (``enabled: false``), so every other run loads as before.
3. Results root: :func:`dycon.paths.results_root` ``('v4.3')`` (``$DYCON_RESULTS_ROOT`` or
   ``results/<YYYY-MM-DD>_v4.3/data``).
4. Agent factory: :class:`dycon43.agent.V43Agent` when ``cfg.v43.enabled``, else v4.2's factory.
5. Child commands ``-m dycon.X`` / ``dycon4.X`` / ``dycon5.X`` / ``dycon42.X`` become ``-m dycon43.X`` for the
   entry modules.
6. Learner: the per-step counters ``cons_disagree`` and ``diam_gt_K`` of the online unroll join the logged metrics.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
V43_DEFAULTS = PKG / 'config' / 'defaults.yaml'
V43_CONFIG = PKG / 'config' / 'v43.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)


def v43_defaults():
    """The ``v43`` section of ``dycon43/config/defaults.yaml``."""
    import yaml
    return yaml.safe_load(V43_DEFAULTS.read_text())['v43']


def rewrite_cmd(cmd):
    """``-m dycon.X | dycon4.X | dycon5.X | dycon42.X`` -> ``-m dycon43.X`` for the entry modules (in place)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.', 'dycon5.', 'dycon42.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = 'dycon43.' + mod[len(pre):]
    return cmd


def with_v43_config(argv):
    """argv with ``--config dycon43/config/v43.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(V43_CONFIG)]
    return argv


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon42 import install as v42_install
    v42_install.install()
    import torch
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, train
    from dycon.paths import results_root
    from dycon4 import install as v4_install

    # 2. Config (dycon42's load + the v43 section; the merge refuses keys missing from the base).
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4``, ``v5``, ``v42`` and ``v43`` sections."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v42_install.v42_defaults('v5')
        data['v42'] = v42_install.v42_defaults()
        data['v43'] = v43_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, v42_install.legacy_sections(yaml.safe_load(Path(path).read_text()) or {}))
        if overrides:
            data = C.merge(data, v42_install.legacy_sections(overrides))
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = results_root('v4.3')

    def results_dir(tag):
        """``<v4.3 results root>/<TAG>``."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 4. Agent factory (the window recorder is dycon42's IntentRecorder, configured as dycon42's factory does).
    v42_factory = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802
        """``V43Agent`` if ``cfg.v43.enabled``, else v4.2's factory."""
        if not (cfg.get('v43') or {}).get('enabled'):
            return v42_factory(cfg, dims)
        from dycon42.agent import V42_STATE_KEYS
        from dycon43.agent import V43Agent
        learner.STATE_KEYS = rollout.STATE_KEYS = V42_STATE_KEYS
        rec = rollout.WindowRecorder
        rec.delay, rec.r_reach = int(cfg.v42.int_delay), float(cfg.v42.r_reach)
        rec.t_end = int(cfg.env.max_steps)
        return V43Agent(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes run the dycon43 entry modules.
    v42_run_jobs = jobs.run_jobs

    def run_jobs(job_list, *args, **kwargs):
        for job in job_list:
            rewrite_cmd(job.cmd)
        return v42_run_jobs(job_list, *args, **kwargs)
    jobs.run_jobs = run_seeds.run_jobs = run_jobs
    v42_build = run_seeds.build_jobs

    def build_jobs(*args, **kwargs):
        job_list, root = v42_build(*args, **kwargs)
        for job in job_list:
            rewrite_cmd(job.cmd)
        return job_list, root
    run_seeds.build_jobs = build_jobs

    # 6. Learner: the consensus counters of the online unroll.
    v42_terms = learner.DyConLearner.loss_terms

    def loss_terms(self, b, T_r, step):
        """v4.2's terms + the means of ``cons_disagree`` / ``diam_gt_K`` over the unrolled steps (v4.3 agent)."""
        buf = getattr(self.agent, '_cons', None)
        if buf is None:
            return v42_terms(self, b, T_r, step)
        buf.clear()
        loss, named, extra = v42_terms(self, b, T_r, step)
        if buf:
            dis, diam = torch.stack(buf).mean(0)
            named = dict(named, cons_disagree=dis, diam_gt_K=diam)
        buf.clear()
        return loss, named, extra
    learner.DyConLearner.loss_terms = loss_terms
    _STATE['done'] = True
