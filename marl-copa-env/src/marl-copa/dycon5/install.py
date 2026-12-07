"""Plug DyCon v5 into the DyCon trainer / evaluator on top of :mod:`dycon4.install` (idempotent; no file edited).

1. Applies :func:`dycon4.install.install` (v4 section, v4 agent factory, L_job, job exploration, child rewrite).
2. ``dycon.config.load``: the base data also gains the ``v5:`` section of ``dycon5/config/defaults.yaml``
   (``enabled: false``), so v5 runs validate and v4 / v2 runs still load as before.
3. Results root ``results_v5/<TAG>`` (instead of ``results_v4``).
4. Agent factory: :class:`dycon5.agent.V5Agent` when ``cfg.v5.enabled``, else the v4 factory.
5. Child commands ``-m dycon.X`` / ``-m dycon4.X`` become ``-m dycon5.X`` for the entry modules.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
V5_DEFAULTS = PKG / 'config' / 'defaults.yaml'
V5_CONFIG = PKG / 'config' / 'v5_eb.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)


def v5_root():
    """``src/marl-copa/results_v5``."""
    from dycon.paths import ROOT
    return ROOT / 'results_v5'


def v5_defaults():
    """The ``v5`` mapping of ``dycon5/config/defaults.yaml``."""
    import yaml
    return yaml.safe_load(V5_DEFAULTS.read_text())['v5']


def rewrite_cmd(cmd):
    """``[..., '-m', 'dycon.X' | 'dycon4.X', ...]`` -> ``'dycon5.X'`` for the entry modules (in place; returns cmd)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = 'dycon5.' + mod[len(pre):]
    return cmd


def with_v5_config(argv):
    """argv with ``--config dycon5/config/v5_eb.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(V5_CONFIG)]
    return argv


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon4 import install as v4_install
    v4_install.install()
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, train

    # 2. Config: v4 and v5 sections in the base data of every load.
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4`` and ``v5`` sections."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v5_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, yaml.safe_load(Path(path).read_text()) or {})
        if overrides:
            data = C.merge(data, overrides)
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = v5_root()

    def results_dir(tag):
        """``src/marl-copa/results_v5/<TAG>`` (DyCon v5 runs)."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 4. Agent factory.
    v4_factory = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802
        """``V5Agent`` if ``cfg.v5.enabled`` else the v4 factory."""
        if (cfg.get('v5') or {}).get('enabled'):
            from dycon4.agent import V4_STATE_KEYS
            from dycon5.agent import V5Agent
            learner.STATE_KEYS = rollout.STATE_KEYS = V4_STATE_KEYS
            return V5Agent(cfg, dims)
        return v4_factory(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes run the dycon5 entry modules.
    v4_run_jobs = jobs.run_jobs

    def run_jobs(job_list, *args, **kwargs):
        """The v4 ``run_jobs`` with the child commands rewritten to ``-m dycon5.*``."""
        for job in job_list:
            rewrite_cmd(job.cmd)
        return v4_run_jobs(job_list, *args, **kwargs)
    jobs.run_jobs = run_seeds.run_jobs = run_jobs
    v4_build = run_seeds.build_jobs

    def build_jobs(*args, **kwargs):
        """The v4 ``build_jobs`` with ``-m dycon5.train``."""
        job_list, root = v4_build(*args, **kwargs)
        for job in job_list:
            rewrite_cmd(job.cmd)
        return job_list, root
    run_seeds.build_jobs = build_jobs
    _STATE['done'] = True
