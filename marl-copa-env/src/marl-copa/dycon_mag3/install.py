"""Plug Magnet3 into the DyCon trainer / evaluator on top of :mod:`dycon_mag2.install` (idempotent; no file edited).

1. Applies :func:`dycon_mag2.install.install` (v4, v5, mag1, mag2 sections, factories, Mag2 recorder).
2. ``dycon.config.load``: the base data also gains the ``mag3:`` section (``dycon_mag3/config/defaults.yaml``, off).
3. Results root ``results_mag3/<TAG>``.
4. Agent factory: :class:`dycon_mag3.agent.Mag3Agent` when ``cfg.mag3.enabled``.
5. Child commands ``-m dycon.X | dycon4.X | dycon5.X | dycon_mag2.X`` become ``-m dycon_mag3.X`` for the entry modules.
6. Recorder: Mag2's (windows ``int_delay`` steps late, ``r_ind``, compact) + the true landmark activity ``lm_alive`` and
   the hindsight labels of the window start (:func:`hindsight_labels`): ``arr_slot [N]``, ``arr_tau [N]`` (first slot
   each agent reached and after how many steps) and ``first_by [8]`` (who reached each slot first).
7. Learner: ``L += lambda_fmax L_fmax + lambda_cal (L_pres + L_T + L_who) + lambda_map L_map``
   (:func:`dycon_mag3.agent.mag3_losses`).
"""
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
MAG3_DEFAULTS = PKG / 'config' / 'defaults.yaml'
MAG3_CONFIG = PKG / 'config' / 'mag3.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)


def mag3_root():
    """``src/marl-copa/results_mag3``."""
    from dycon.paths import ROOT
    return ROOT / 'results_mag3'


def mag3_defaults():
    import yaml
    return yaml.safe_load(MAG3_DEFAULTS.read_text())['mag3']


def rewrite_cmd(cmd):
    """``-m dycon.X | dycon4.X | dycon5.X | dycon_mag2.X`` -> ``-m dycon_mag3.X`` for the entry modules (in place)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.', 'dycon5.', 'dycon_mag2.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = 'dycon_mag3.' + mod[len(pre):]
    return cmd


def with_mag3_config(argv):
    """argv with ``--config dycon_mag3/config/mag3.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(MAG3_CONFIG)]
    return argv


def hindsight_labels(steps, r_reach):
    """Labels of the window start ``steps[0]`` from the steps after it (training only).

    Returns ``(arr_slot [N] int64, arr_tau [N] float32, first_by [8] int64)``: the first map slot (1..7) each agent
    reached and the number of steps it took (-1 / 0 if none); for each slot, the agent that reached it first (-1 if
    nobody). Reached = within ``r_reach`` of the slot's true position while the landmark is active.
    """
    n = np.asarray(steps[0]['alive']).shape[0]
    arr_slot = np.full(n, -1, np.int64)
    arr_tau = np.zeros(n, np.float32)
    first_by = np.full(8, -1, np.int64)
    alive0 = np.asarray(steps[0]['alive']) > 0
    for tau, s in enumerate(steps[1:], 1):
        own = np.asarray(s['o'])[:, 2:4]
        ent = np.asarray(s['e'])[:8, :2]
        act = np.asarray(s['lm_alive'])[:8] > 0
        d = np.linalg.norm(own[:, None, :] - ent[None, :, :], axis=-1)                # [N, 8]
        hit = (d < r_reach) & act[None, :] & (np.asarray(s['alive']) > 0)[:, None] & alive0[:, None]
        hit[:, 0] = False                                                              # home is not an option here
        for i, k in zip(*np.nonzero(hit)):
            if arr_slot[i] < 0:
                arr_slot[i], arr_tau[i] = k, tau
            if first_by[k] < 0:
                first_by[k] = i
    return arr_slot, arr_tau, first_by


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon_mag2 import install as m2
    m2.install()
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, train
    from dycon4 import install as v4_install
    from dycon5 import install as v5_install
    from dycon_mag1.install import mag1_defaults

    # 2. Config.
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4``, ``v5``, ``mag1``, ``mag2`` and ``mag3`` sections."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v5_install.v5_defaults()
        data['mag1'] = mag1_defaults()
        data['mag2'] = m2.mag2_defaults()
        data['mag3'] = mag3_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, yaml.safe_load(Path(path).read_text()) or {})
        if overrides:
            data = C.merge(data, overrides)
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = mag3_root()

    def results_dir(tag):
        """``src/marl-copa/results_mag3/<TAG>``."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 6. Recorder (defined before the factory, which configures it).
    base_rec = rollout.WindowRecorder                                    # Mag2Recorder

    class Mag3Recorder(base_rec):
        """Mag2's recorder + ``lm_alive`` and the hindsight labels (only for a Mag3 run, ``delay > 0``)."""
        delay = 0
        mag3 = False

        def reset(self):
            super().reset()
            if self.mag3 and 'lm_alive' not in self.keys:
                self.keys = self.keys + ('lm_alive',)

        def _windows(self, t):
            out = super()._windows(t)
            if not (self.mag3 and self.delay and out):
                return out
            D = self.delay
            backs = []
            if t - D >= self.W - 1:
                backs.append((D, True))
            if self.t_end is not None and t == self.t_end - 1:
                backs += [(bk, False) for bk in range(D - (self.W - 1), -1, -(self.W - 1)) if t - bk >= self.W - 1]
            n_w = 0
            for b in range(self.B):                                      # same order as Mag2Recorder._windows
                seq = list(self.steps[b])
                for back, labelled in backs:
                    w = out[n_w]
                    n_w += 1
                    start = len(seq) - back - self.W
                    if labelled:
                        w['arr_slot'], w['arr_tau'], w['first_by'] = hindsight_labels(seq[start:], self.r_reach)
                    else:
                        n = np.asarray(seq[start]['alive']).shape[0]
                        w['arr_slot'], w['arr_tau'] = np.full(n, -1, np.int64), np.zeros(n, np.float32)
                        w['first_by'] = np.full(8, -1, np.int64)
            return out
    rollout.WindowRecorder = Mag3Recorder
    rollout.LONG_KEYS.update({'arr_slot', 'first_by'})

    # 4. Agent factory.
    prev_factory = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802
        """``Mag3Agent`` if ``cfg.mag3.enabled`` else the Mag2 factory."""
        g = cfg.get('mag3') or {}
        if g.get('enabled'):
            from dycon_mag3.agent import MAG3_STATE_KEYS, Mag3Agent
            learner.STATE_KEYS = rollout.STATE_KEYS = MAG3_STATE_KEYS
            g2 = cfg.mag2
            Mag3Recorder.delay = int(g2.get('int_delay', 8))
            Mag3Recorder.r_reach = float(g2.get('r_reach', 0.1))
            Mag3Recorder.t_end = int(cfg.env.max_steps)
            Mag3Recorder.mag3 = True
            return Mag3Agent(cfg, dims)
        Mag3Recorder.delay, Mag3Recorder.mag3 = 0, False
        return prev_factory(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes run the dycon_mag3 entry modules.
    prev_run_jobs = jobs.run_jobs

    def run_jobs(job_list, *args, **kwargs):
        for job in job_list:
            rewrite_cmd(job.cmd)
        return prev_run_jobs(job_list, *args, **kwargs)
    jobs.run_jobs = run_seeds.run_jobs = run_jobs
    prev_build = run_seeds.build_jobs

    def build_jobs(*args, **kwargs):
        job_list, root = prev_build(*args, **kwargs)
        for job in job_list:
            rewrite_cmd(job.cmd)
        return job_list, root
    run_seeds.build_jobs = build_jobs

    # 7. Learner: Mag3 losses.
    base_terms = learner.DyConLearner.loss_terms

    def loss_terms(self, b, T_r, step):
        """Base terms + the Mag3 field losses for a Mag3 agent."""
        ag = self.agent
        if not getattr(ag, 'mag3', False):
            return base_terms(self, b, T_r, step)
        from dycon_mag3.agent import mag3_losses
        ag._stash.clear()
        ag.collect = True
        try:
            loss, named, extra = base_terms(self, b, T_r, step)
        finally:
            ag.collect = False
        L = mag3_losses(ag, b)
        ag._stash.clear()
        loss = loss + ag.lambda_fmax * L['fmax'] + ag.lambda_cal * (L['pres'] + L['T'] + L['who']) + \
            ag.lambda_map * L['map']
        named = dict(named, fmax_loss=L['fmax'], pres_loss=L['pres'], arr_loss=L['T'], who_loss=L['who'],
                     map_loss=L['map'], total_loss=loss, tau_f=ag.tau().detach())
        return loss, named, extra
    learner.DyConLearner.loss_terms = loss_terms
    _STATE['done'] = True
