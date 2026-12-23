"""Plug DyCon v4 into the unchanged DyCon trainer / evaluator (idempotent monkey-patching; no file in dycon/ edited).

Called on import by every v4 entry module (``dycon4.train``, ``run_seeds``, ``evaluate``, ``final_eval``,
``periodic_eval``). Processes started from them inherit the patches: the Val worker (``spawn``) re-imports
the parent's ``-m`` module, i.e. a ``dycon4`` entry module, and the env workers are forked.

1. ``dycon.config.load``: the base data gains the ``v4:`` section of ``dycon4/config/defaults.yaml``
   (``enabled: false``), so a v4 run's ``effective_config.yaml`` validates, and a v2 run loads as v2.
2. Results root ``<results root>/<TAG>`` = :func:`dycon.paths.results_root` ``('v4')``: ``$DYCON_RESULTS_ROOT`` or
   ``results/<YYYY-MM-DD>_v4/data`` (``dycon.config.results_dir``, its copies in ``dycon.run_seeds`` /
   ``dycon.train``, ``dycon.final_eval.RESULTS`` and the defaults bound to it). The vanilla tools reject
   the unknown ``v4`` key, so they must never meet a v4 run.
3. ``dycon.learner.DyConAgent``: a factory building :class:`dycon4.agent.V4Agent` when ``cfg.v4.enabled``
   (and the replay windows then also carry the ``map`` state), the original agent otherwise.
4. ``dycon.jobs.run_jobs`` (and its copy in ``dycon.run_seeds``): child commands
   ``-m dycon.train|final_eval|periodic_eval|evaluate`` become ``-m dycon4.<same>``.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
V4_DEFAULTS = PKG / 'config' / 'defaults.yaml'
V4_CONFIG = PKG / 'config' / 'v4.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)


def v4_root():
    """Folder of new v4 runs: :func:`dycon.paths.results_root` ``('v4')``."""
    from dycon.paths import results_root
    return results_root('v4')


def v4_defaults():
    """The ``v4`` mapping of ``dycon4/config/defaults.yaml``."""
    import yaml
    return yaml.safe_load(V4_DEFAULTS.read_text())['v4']


def rewrite_cmd(cmd):
    """``[..., '-m', 'dycon.X', ...]`` -> ``'dycon4.X'`` for the v4 entry modules (in place; returns cmd)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m' and str(cmd[n + 1]).startswith('dycon.') and cmd[n + 1][6:] in ENTRY_MODULES:
            cmd[n + 1] = 'dycon4.' + cmd[n + 1][6:]
    return cmd


def has_flag(argv, flag):
    """``--flag`` or ``--flag=value`` present in ``argv``."""
    return any(a == flag or str(a).startswith(flag + '=') for a in argv)


def with_v4_config(argv):
    """argv (``sys.argv[1:]`` when None) with ``--config dycon4/config/v4.yaml`` unless a config is given."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(V4_CONFIG)]
    return argv


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, train
    from dycon.modules.agent import STATE_KEYS as BASE_KEYS

    # 1. Config: the v4 section exists in the base data of every load.
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4`` section of ``dycon4/config/defaults.yaml``."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, yaml.safe_load(Path(path).read_text()) or {})
        if overrides:
            data = C.merge(data, overrides)
        return C.validate(C.Cfg(data))
    load.__doc__ = (C.load.__doc__ or '') + '\n(dycon4: plus the v4 section.)'
    C.load = load

    # 2. Results root.
    old_root = final_eval.RESULTS
    new_root = v4_root()

    def results_dir(tag):
        """``<v4 results root>/<TAG>`` (DyCon v4 runs)."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 3. Agent factory (+ the replay windows carry the map of a v4 agent).
    base_agent = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802 (replaces the class name used by DyConLearner)
        """``V4Agent`` if ``cfg.v4.enabled`` else the original ``DyConAgent``."""
        v4 = cfg.get('v4') or {}
        if v4.get('enabled') and v4.get('baseline', 'none') == 'aq':     # fair baseline: A-QMIX + memory / comm
            from dycon4.aqmix_comm import AQ_STATE_KEYS, AQAgent
            learner.STATE_KEYS = rollout.STATE_KEYS = AQ_STATE_KEYS
            return AQAgent(cfg, dims)
        if v4.get('enabled') and not v4.get('plan_to_q', True) and v4.get('aux_q', False):   # auxQ arm (2026-12-11)
            from dycon4.agent import V4_STATE_KEYS
            from dycon4.agent_auxq import V4AuxQAgent
            learner.STATE_KEYS = rollout.STATE_KEYS = V4_STATE_KEYS
            return V4AuxQAgent(cfg, dims)
        if v4.get('enabled') and not v4.get('plan_to_q', True):         # noplanQ arm (2026-12-10)
            from dycon4.agent import V4_STATE_KEYS
            from dycon4.agent_noplan import V4NoPlanQAgent
            learner.STATE_KEYS = rollout.STATE_KEYS = V4_STATE_KEYS
            return V4NoPlanQAgent(cfg, dims)
        if v4.get('enabled'):
            from dycon4.agent import V4_STATE_KEYS, V4Agent
            learner.STATE_KEYS = rollout.STATE_KEYS = V4_STATE_KEYS
            return V4Agent(cfg, dims)
        learner.STATE_KEYS = rollout.STATE_KEYS = BASE_KEYS
        return base_agent(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 4. Child processes run the dycon4 entry modules.
    base_run_jobs = jobs.run_jobs

    def run_jobs(job_list, *args, **kwargs):
        """:func:`dycon.jobs.run_jobs` with the child commands rewritten to ``-m dycon4.*``."""
        for job in job_list:
            rewrite_cmd(job.cmd)
        return base_run_jobs(job_list, *args, **kwargs)
    jobs.run_jobs = run_seeds.run_jobs = run_jobs
    base_build = run_seeds.build_jobs

    def build_jobs(*args, **kwargs):
        """:func:`dycon.run_seeds.build_jobs` with ``-m dycon4.train`` (also what ``--dry_run`` prints)."""
        job_list, root = base_build(*args, **kwargs)
        for job in job_list:
            rewrite_cmd(job.cmd)
        return job_list, root
    run_seeds.build_jobs = build_jobs

    import torch

    # 5. v4.2 job exploration: the policy writes the current exploration eps into the carried state (jeps) before
    #    each step, so the replay window stores it and the learner replays the same explored jobs.
    base_act = rollout.DyConPolicy.act

    def act(self, obs, epsilon, *args, **kwargs):
        """:meth:`DyConPolicy.act` with ``state['jeps'] = epsilon`` (v4 agents only)."""
        if 'jeps' in self.state:
            self.state = dict(self.state, jeps=torch.full_like(self.state['jeps'], float(epsilon)))
        _STATE['full_mask'] = bool(getattr(self.agent, 'needs_full_mask', False))   # 7.: ms only for this step
        try:
            return base_act(self, obs, epsilon, *args, **kwargs)
        finally:
            _STATE['full_mask'] = False
    rollout.DyConPolicy.act = act

    # 6. v4.2 value-guided job loss: added to the learner's loss (the agent collects L_job of its online unroll).
    base_terms = learner.DyConLearner.loss_terms

    def loss_terms(self, b, T_r, step):
        """:meth:`DyConLearner.loss_terms` + ``lambda_job * mean(L_job)`` for a v4 agent with ``lambda_job > 0``."""
        if getattr(self.agent, 'aux_q', False):                          # auxQ arm: + the aux critic's TD loss
            return aux_terms(self, b, T_r, step)
        buf = getattr(self.agent, '_job_losses', None)
        if buf is None or not getattr(self.agent, 'lambda_job', 0.0):
            return base_terms(self, b, T_r, step)
        buf.clear()
        loss, named, extra = base_terms(self, b, T_r, step)
        if buf:
            l_job = torch.stack(buf).mean()
            loss = loss + self.agent.lambda_job * l_job
            named = dict(named, job_loss=l_job)
        buf.clear()
        return loss, named, extra
    def aux_terms(self, b, T_r, step):
        """auxQ arm (dycon4/agent_auxq.py): base terms + ``lambda_job * L_job(q_aux)`` + ``lambda_aux * L_TD(q_aux)``."""
        from dycon4.agent_auxq import aux_td_loss
        agents = (self.agent, self.target_agent)
        for ag in agents:
            ag._aux_q.clear()
            ag.collect_aux = True
        self.agent._job_losses.clear()
        try:
            loss, named, extra = base_terms(self, b, T_r, step)
            l_aux = aux_td_loss(self, b)
        finally:
            for ag in agents:
                ag.collect_aux = False
        loss = loss + self.agent.lambda_aux * l_aux
        named = dict(named, aux_q_loss=l_aux)
        buf = self.agent._job_losses
        if buf and self.agent.lambda_job > 0:
            l_job = torch.stack(buf).mean()
            loss = loss + self.agent.lambda_job * l_job
            named['job_loss'] = l_job
        for ag in agents:
            ag._aux_q.clear()
        buf.clear()
        named['total_loss'] = loss
        return loss, named, extra
    learner.DyConLearner.loss_terms = loss_terms

    # 7. Fair baseline A-QMIX-full + memory / comm (v4.baseline: aq, full_mask): the agent also gets the global
    #    mask ms (an observability oracle by design, like stock A-QMIX-full). Only while such an agent's policy
    #    acts (the flag is set around DyConPolicy.act, step 5) and in the learner for such an agent (_step_obs).
    base_view = rollout.local_view

    def local_view(obs, mode):
        """:func:`dycon.rollout.local_view` (+ ``ms`` for an A-QMIX-full baseline agent)."""
        out = base_view(obs, mode)
        if _STATE.get('full_mask') and 'ms' in obs:
            out['ms'] = obs['ms']
        return out
    rollout.local_view = learner.local_view = local_view
    base_step_obs = learner.DyConLearner._step_obs

    def _step_obs(self, b, t):
        """:meth:`DyConLearner._step_obs` (+ ``ms`` of step t for an A-QMIX-full baseline agent)."""
        obs = base_step_obs(self, b, t)
        if getattr(self.agent, 'needs_full_mask', False):
            obs['ms'] = b['ms'][:, t]
        return obs
    learner.DyConLearner._step_obs = _step_obs
    _STATE['done'] = True
