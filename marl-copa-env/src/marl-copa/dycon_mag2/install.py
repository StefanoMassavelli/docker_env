"""Plug Magnet2 into the DyCon trainer / evaluator on top of :mod:`dycon5.install` (idempotent; no file edited).

1. Applies :func:`dycon5.install.install` (v4 + v5 sections, factories, child rewrite).
2. ``dycon.config.load``: the base data also gains the ``mag1:`` (off) and ``mag2:`` sections
   (``dycon_mag1/config/defaults.yaml``, ``dycon_mag2/config/defaults.yaml``), so every other run loads as before.
3. Results root ``results_mag2/<TAG>``.
4. Agent factory: :class:`dycon_mag2.agent.Mag2Agent` when ``cfg.mag2.enabled`` (state keys + ``u``, ``cov``).
5. Child commands ``-m dycon.X`` / ``dycon4.X`` / ``dycon5.X`` become ``-m dycon_mag2.X`` for the entry modules.
6. Recorder: windows pushed ``mag2.int_delay`` steps late with ``intent_label`` (Mag1's) and the per-agent reward
   ``r_ind [W, N]`` (from the next step's ``at`` event: pick-up 10 c, delivery 1, catch 4); stored compactly (float16,
   :func:`dycon42.install.compact_window`).
7. Learner: ``L += lambda_field L_field + lambda_int L_int`` (:func:`dycon_mag2.agent.mag2_losses`).
"""
import collections
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
MAG2_DEFAULTS = PKG / 'config' / 'defaults.yaml'
MAG2_CONFIG = PKG / 'config' / 'mag2.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)


def mag2_root():
    """``src/marl-copa/results_mag2``."""
    from dycon.paths import ROOT
    return ROOT / 'results_mag2'


def mag2_defaults():
    import yaml
    return yaml.safe_load(MAG2_DEFAULTS.read_text())['mag2']


def rewrite_cmd(cmd):
    """``-m dycon.X | dycon4.X | dycon5.X`` -> ``-m dycon_mag2.X`` for the entry modules (in place; returns cmd)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.', 'dycon5.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = 'dycon_mag2.' + mod[len(pre):]
    return cmd


def with_mag2_config(argv):
    """argv with ``--config dycon_mag2/config/mag2.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(MAG2_CONFIG)]
    return argv


def individual_rewards(at, c, alive):
    """``[N]`` float32 reward of each agent's last reward call from the env's ``at`` code (COPA's rules):
    1-3 = pick-up of that colour (10 x skill), 0 = delivery (1), 4 = invader caught (4), -1 = nothing."""
    at = np.asarray(at)
    c = np.asarray(c, dtype=np.float32)
    r = np.zeros(at.shape, dtype=np.float32)
    pick = (at >= 1) & (at <= 3)
    r[pick] = 10.0 * c[np.nonzero(pick)[0], at[pick] - 1]
    r[at == 0] = 1.0
    r[at == 4] = 4.0
    return r * (np.asarray(alive) > 0)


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
    from dycon_mag1.install import intent_labels, mag1_defaults
    from dycon42.install import compact_window

    # 2. Config.
    def load(path=None, overrides=None):
        """:func:`dycon.config.load` with the ``v4``, ``v5``, ``mag1`` and ``mag2`` sections."""
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v5_install.v5_defaults()
        data['mag1'] = mag1_defaults()
        data['mag2'] = mag2_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, yaml.safe_load(Path(path).read_text()) or {})
        if overrides:
            data = C.merge(data, overrides)
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = mag2_root()

    def results_dir(tag):
        """``src/marl-copa/results_mag2/<TAG>``."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 4. Agent factory.
    v5_factory = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802
        """``Mag2Agent`` if ``cfg.mag2.enabled`` else the v5 factory."""
        g = cfg.get('mag2') or {}
        if g.get('enabled'):
            from dycon_mag2.agent import MAG2_STATE_KEYS, Mag2Agent
            learner.STATE_KEYS = rollout.STATE_KEYS = MAG2_STATE_KEYS
            Mag2Recorder.delay = int(g.get('int_delay', 8))
            Mag2Recorder.r_reach = float(g.get('r_reach', 0.1))
            Mag2Recorder.t_end = int(cfg.env.max_steps)
            return Mag2Agent(cfg, dims)
        Mag2Recorder.delay = 0
        return v5_factory(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes run the dycon_mag2 entry modules.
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

    # 6. Recorder: delayed push, intent labels, per-agent rewards, compact storage.
    base_rec = rollout.WindowRecorder

    class Mag2Recorder(base_rec):
        """:class:`dycon.rollout.WindowRecorder` that, for a Mag2 run (``delay > 0``), pushes windows ``delay`` steps
        late with ``intent_label`` and ``r_ind``; unchanged otherwise (except the compact storage)."""
        delay = 0
        r_reach = 0.1
        t_end = None

        def reset(self):
            super().reset()
            if self.delay:
                self.steps = [collections.deque(maxlen=self.W + 2 + self.delay) for _ in range(self.B)]

        def add(self, obs, actions, rewards, record=None, m_used=None):
            super().add(obs, actions, rewards, record=record, m_used=m_used)
            if self.delay and 'at' in obs:
                for b in range(self.B):
                    # obs['at'] = each agent's reward call of the PREVIOUS step
                    self.steps[b][-1]['ri_prev'] = individual_rewards(obs['at'][b], obs['c'][b], obs['alive'][b])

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
                    w['intent_label'] = intent_labels(seq[-1], self.r_reach) if labelled else \
                        np.full(n, -1, dtype=np.int64)
                    nxt = seq[end - self.W + 1:end + 1]               # reward of step t is reported at step t + 1
                    w['r_ind'] = np.stack([s.get('ri_prev', np.zeros(n, np.float32)) for s in nxt] +
                                          [np.zeros(n, np.float32)] * (self.W - len(nxt)))
                    out.append(w)
            return out
    rollout.WindowRecorder = Mag2Recorder
    rollout.LONG_KEYS.add('intent_label')

    # 7. Learner: Mag2 losses.
    base_terms = learner.DyConLearner.loss_terms

    def loss_terms(self, b, T_r, step):
        """Base terms + ``lambda_field L_field + lambda_int L_int`` for a Mag2 agent."""
        ag = self.agent
        if not getattr(ag, 'mag2', False):
            return base_terms(self, b, T_r, step)
        from dycon_mag2.agent import mag2_losses
        ag._stash.clear()
        ag.collect = True
        try:
            loss, named, extra = base_terms(self, b, T_r, step)
        finally:
            ag.collect = False
        l_field, l_int, acc = mag2_losses(ag, b)
        ag._stash.clear()
        loss = loss + ag.lambda_field * l_field + ag.lambda_int * l_int
        named = dict(named, field_loss=l_field, int_loss=l_int, int_acc=acc, total_loss=loss,
                     tau_f=ag.tau().detach())
        return loss, named, extra
    learner.DyConLearner.loss_terms = loss_terms
    _STATE['done'] = True
