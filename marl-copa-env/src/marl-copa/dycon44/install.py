"""Plug DyCon v4.4 into the DyCon trainer / evaluator on top of :mod:`dycon43.install` (idempotent).

1. Applies :func:`dycon43.install.install` (which applies v4.2's; the consensus counters are v4.3's).
2. ``dycon.config.load``: the base data also gains the ``v44:`` section (``enabled: false``: other runs load as before).
3. Results root: :func:`dycon.paths.results_root` ``('v4.4')``.
4. Agent factory: :class:`dycon44.agent.V44RuleAgent` / ``V44LearnedAgent`` when ``cfg.v44.enabled``.
5. Child commands of the entry modules become ``-m dycon44.X``.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
V44_DEFAULTS = PKG / 'config' / 'defaults.yaml'
V44_CONFIG = PKG / 'config' / 'v44_rule.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)


def v44_defaults():
    """The ``v44`` section of ``dycon44/config/defaults.yaml``."""
    import yaml
    return yaml.safe_load(V44_DEFAULTS.read_text())['v44']


def rewrite_cmd(cmd):
    """``-m dycon.X | dycon4.X | dycon5.X | dycon42.X | dycon43.X`` -> ``-m dycon44.X`` for the entry modules (in place)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.', 'dycon5.', 'dycon42.', 'dycon43.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = 'dycon44.' + mod[len(pre):]
    return cmd


def with_v44_config(argv):
    """argv with ``--config dycon44/config/v44_rule.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(V44_CONFIG)]
    return argv


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon42 import install as v42_install
    from dycon43 import install as v43_install
    v43_install.install()
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, train
    from dycon.paths import results_root
    from dycon4 import install as v4_install

    # 2. Config (dycon43's load + the v44 section; the merge refuses keys missing from the base).
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4``, ``v5``, ``v42``, ``v43`` and ``v44`` sections."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v42_install.v42_defaults('v5')
        data['v42'] = v42_install.v42_defaults()
        data['v43'] = v43_install.v43_defaults()
        data['v44'] = v44_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, v42_install.legacy_sections(yaml.safe_load(Path(path).read_text()) or {}))
        if overrides:
            data = C.merge(data, v42_install.legacy_sections(overrides))
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = results_root('v4.4')

    def results_dir(tag):
        """``<v4.4 results root>/<TAG>``."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 4. Agent factory (the window recorder is dycon42's IntentRecorder, configured as dycon42's factory does).
    v43_factory = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802
        """The v4.4 agent if ``cfg.v44.enabled``, else v4.3's factory."""
        if not (cfg.get('v44') or {}).get('enabled'):
            return v43_factory(cfg, dims)
        from dycon42.agent import V42_STATE_KEYS
        from dycon44.agent import V44LearnedAgent, V44RuleAgent
        learner.STATE_KEYS = rollout.STATE_KEYS = V42_STATE_KEYS
        rec = rollout.WindowRecorder
        rec.delay, rec.r_reach = int(cfg.v42.int_delay), float(cfg.v42.r_reach)
        rec.t_end = int(cfg.env.max_steps)
        return (V44LearnedAgent if str(cfg.v44.consensus) == 'learned' else V44RuleAgent)(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes run the dycon44 entry modules.
    v43_run_jobs = jobs.run_jobs

    def run_jobs(job_list, *args, **kwargs):
        for job in job_list:
            rewrite_cmd(job.cmd)
        return v43_run_jobs(job_list, *args, **kwargs)
    jobs.run_jobs = run_seeds.run_jobs = run_jobs
    v43_build = run_seeds.build_jobs

    def build_jobs(*args, **kwargs):
        job_list, root = v43_build(*args, **kwargs)
        for job in job_list:
            rewrite_cmd(job.cmd)
        return job_list, root
    run_seeds.build_jobs = build_jobs

    _STATE['done'] = True
