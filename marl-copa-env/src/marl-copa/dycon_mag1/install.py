"""Plug DyCon_Mag1 into the DyCon trainer / evaluator on top of :mod:`dycon5.install` (idempotent; no file edited).

1. Applies :func:`dycon5.install.install` (v4 + v5 sections, factories, L_job, job exploration, child rewrite).
2. ``dycon.config.load``: the base data also gains the ``mag1:`` section of ``dycon_mag1/config/defaults.yaml``
   (``enabled: false``), so every other run loads as before.
3. Results root ``results_mag1/<TAG>``.
4. Agent factory: :class:`dycon_mag1.agent.Mag1Agent` when ``cfg.mag1.enabled`` (state keys + ``u``), else v5's.
5. Child commands ``-m dycon.X`` / ``dycon4.X`` / ``dycon5.X`` become ``-m dycon_mag1.X`` for the entry modules.
6. Intent labels (design 5.8): :class:`IntentRecorder` replaces ``dycon.rollout.WindowRecorder``; for a Mag1 run it
   pushes every window ``mag1.int_delay`` steps late with ``intent_label [N]`` = the map slot within ``r_reach`` of the
   agent's own position at the newest step (window start + delay + 4), -1 if none / inactive; at the episode's last
   step the remaining windows are pushed with -1 ("no label"). Global state in a loss only (CTDE), as the reward.
7. Learner: ``L += lambda_res L_res + lambda_int L_int`` for a Mag1 agent (:func:`dycon_mag1.agent.mag1_losses`).
"""
import collections
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
MAG1_DEFAULTS = PKG / 'config' / 'defaults.yaml'
MAG1_CONFIG = PKG / 'config' / 'mag1.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)


def mag1_root():
    """``src/marl-copa/results_mag1``."""
    from dycon.paths import ROOT
    return ROOT / 'results_mag1'


def mag1_defaults():
    import yaml
    return yaml.safe_load(MAG1_DEFAULTS.read_text())['mag1']


def rewrite_cmd(cmd):
    """``-m dycon.X | dycon4.X | dycon5.X`` -> ``-m dycon_mag1.X`` for the entry modules (in place; returns cmd)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.', 'dycon5.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = 'dycon_mag1.' + mod[len(pre):]
    return cmd


def with_mag1_config(argv):
    """argv with ``--config dycon_mag1/config/mag1.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(MAG1_CONFIG)]
    return argv


def intent_labels(item, r_reach):
    """``[N]`` int64: map slot within ``r_reach`` of each agent's position at this step (-1 if none / inactive)."""
    own = np.asarray(item['o'])[:, 2:4]
    ent = np.asarray(item['e'])[:8, :2]
    d = np.linalg.norm(own[:, None, :] - ent[None, :, :], axis=-1)               # [N, 8]
    lab = d.argmin(-1)
    ok = (d.min(-1) < r_reach) & (np.asarray(item['alive']) > 0)
    return np.where(ok, lab, -1).astype(np.int64)


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon4 import install as v4_install
    from dycon5 import install as v5_install
    v5_install.install()
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, train

    # 2. Config.
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4``, ``v5`` and ``mag1`` sections."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v5_install.v5_defaults()
        data['mag1'] = mag1_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, yaml.safe_load(Path(path).read_text()) or {})
        if overrides:
            data = C.merge(data, overrides)
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = mag1_root()

    def results_dir(tag):
        """``src/marl-copa/results_mag1/<TAG>``."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 4. Agent factory.
    v5_factory = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802
        """``Mag1Agent`` if ``cfg.mag1.enabled`` else the v5 factory."""
        g = cfg.get('mag1') or {}
        if g.get('enabled'):
            from dycon_mag1.agent import MAG1_STATE_KEYS, Mag1Agent
            learner.STATE_KEYS = rollout.STATE_KEYS = MAG1_STATE_KEYS
            IntentRecorder.delay = int(g.get('int_delay', 8))
            IntentRecorder.r_reach = float(g.get('r_reach', 0.1))
            IntentRecorder.t_end = int(cfg.env.max_steps)
            return Mag1Agent(cfg, dims)
        IntentRecorder.delay = 0
        return v5_factory(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes run the dycon_mag1 entry modules.
    v5_run_jobs = jobs.run_jobs

    def run_jobs(job_list, *args, **kwargs):
        for job in job_list:
            rewrite_cmd(job.cmd)
        return v5_run_jobs(job_list, *args, **kwargs)
    jobs.run_jobs = run_seeds.run_jobs = run_jobs
    v5_build = run_seeds.build_jobs

    def build_jobs(*args, **kwargs):
        job_list, root = v5_build(*args, **kwargs)
        for job in job_list:
            rewrite_cmd(job.cmd)
        return job_list, root
    run_seeds.build_jobs = build_jobs

    # 6. Intent labels: delayed window push.
    base_rec = rollout.WindowRecorder

    class IntentRecorder(base_rec):
        """:class:`dycon.rollout.WindowRecorder` that, for a Mag1 run (``delay > 0``), pushes windows ``delay``
        steps late with ``intent_label``; unchanged otherwise."""
        delay = 0
        r_reach = 0.1
        t_end = None

        def reset(self):
            super().reset()
            if self.delay:
                self.steps = [collections.deque(maxlen=self.W + 2 + self.delay) for _ in range(self.B)]

        def windows(self, t):
            D = self.delay
            if not D:
                return super().windows(t)
            if t == 0 or t % (self.W - 1) != 0:
                return []
            backs = []                                     # (steps back from t of the window's last step, labelled)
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
                    w['intent_label'] = intent_labels(seq[-1], self.r_reach) if labelled else \
                        np.full(n, -1, dtype=np.int64)
                    out.append(w)
            return out
    rollout.WindowRecorder = IntentRecorder
    rollout.LONG_KEYS.add('intent_label')

    # 7. Learner: Mag1 losses.
    base_terms = learner.DyConLearner.loss_terms

    def loss_terms(self, b, T_r, step):
        """Base terms (+ L_job etc. of the lower layers) + ``lambda_res L_res + lambda_int L_int`` for Mag1."""
        ag = self.agent
        if not getattr(ag, 'mag1', False):
            return base_terms(self, b, T_r, step)
        import torch.nn.functional as F
        from dycon_mag1.agent import mag1_losses
        ag._stash.clear()
        ag.collect = True
        try:
            loss, named, extra = base_terms(self, b, T_r, step)
        finally:
            ag.collect = False
        l_res, l_int, acc = mag1_losses(ag, b)
        ag._stash.clear()
        loss = loss + ag.lambda_res * l_res + ag.lambda_int * l_int
        named = dict(named, res_loss=l_res, int_loss=l_int, int_acc=acc, total_loss=loss,
                     eta=F.softplus(ag.theta_eta).detach(), beta=F.softplus(ag.theta_beta).detach(),
                     tau_f=F.softplus(ag.theta_tau).detach())
        return loss, named, extra
    learner.DyConLearner.loss_terms = loss_terms
    _STATE['done'] = True
