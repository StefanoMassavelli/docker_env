"""Plug DyCon_Umbra1 into the DyCon trainer / evaluator on top of :mod:`dycon5.install` (idempotent; no file edited).

1. Applies :func:`dycon5.install.install`.
2. ``dycon.config.load``: the base data also gains the ``umbra1:`` section of ``dycon_umbra1/config/defaults.yaml``
   (``enabled: false``).
3. Results root ``results_umbra1/<TAG>``.
4. Agent factory: :class:`dycon_umbra1.agent.Umbra1Agent` when ``cfg.umbra1.enabled``, else v5's.
5. Child commands ``-m dycon[45]?.X`` become ``-m dycon_umbra1.X`` for the entry modules.
6. Policy (training and every evaluation): epsilon-greedy over valid targets (the agent's ``epsilon_greedy``), the
   one-round claim protocol on the last round's links, then the navigator turns the post-claim target into a force.
   The carried previous action and the record's ``option`` are the post-claim target.
7. Replay windows store the post-claim target as ``a`` and, for an Umbra1 run, the hindsight LP duals of the window's
   first step (``dual [8]``, ``dual_mask [8]``, :func:`dycon_umbra1.oracle.window_duals`; global state, CTDE).
8. Learner: for an Umbra1 agent the loss is ``L_TD + beta_dual L_dual + gamma_distill L_distill`` (no plan terms):
   the online unroll uses the teacher's prices with probability ``1 - alpha`` (alpha 0 -> 1 over
   ``alpha_anneal_frac`` of the training), else the students'; the TD target is the target network's utility of
   the POST-CLAIM greedy choice (claim protocol replayed on the stored links), mixed by the unchanged COPA mixer.
"""
import random
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
UMBRA1_DEFAULTS = PKG / 'config' / 'defaults.yaml'
UMBRA1_CONFIG = PKG / 'config' / 'umbra1.yaml'
ENTRY_MODULES = ('train', 'final_eval', 'periodic_eval', 'evaluate', 'run_seeds')

_STATE = dict(done=False)


def umbra1_root():
    from dycon.paths import ROOT
    return ROOT / 'results_umbra1'


def umbra1_defaults():
    import yaml
    return yaml.safe_load(UMBRA1_DEFAULTS.read_text())['umbra1']


def rewrite_cmd(cmd):
    """``-m dycon.X | dycon4.X | dycon5.X`` -> ``-m dycon_umbra1.X`` for the entry modules (in place; returns cmd)."""
    for n in range(len(cmd) - 1):
        if cmd[n] == '-m':
            mod = str(cmd[n + 1])
            for pre in ('dycon.', 'dycon4.', 'dycon5.'):
                if mod.startswith(pre) and mod[len(pre):] in ENTRY_MODULES:
                    cmd[n + 1] = 'dycon_umbra1.' + mod[len(pre):]
    return cmd


def with_umbra1_config(argv):
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    if not has_flag(argv, '--config'):
        argv += ['--config', str(UMBRA1_CONFIG)]
    return argv


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon4 import install as v4_install
    from dycon5 import install as v5_install
    v5_install.install()
    import torch
    import torch.nn.functional as F
    import yaml
    import dycon.config as C
    from dycon import final_eval, jobs, learner, rollout, run_seeds, train

    # 2. Config.
    def load(path=None, overrides=None):
        data = yaml.safe_load(C.DEFAULT_PATH.read_text())
        data['v4'] = v4_install.v4_defaults()
        data['v5'] = v5_install.v5_defaults()
        data['umbra1'] = umbra1_defaults()
        if path is not None and Path(path).resolve() != C.DEFAULT_PATH:
            data = C.merge(data, yaml.safe_load(Path(path).read_text()) or {})
        if overrides:
            data = C.merge(data, overrides)
        return C.validate(C.Cfg(data))
    C.load = load

    # 3. Results root.
    old_root = final_eval.RESULTS
    new_root = umbra1_root()

    def results_dir(tag):
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    # 4. Agent factory.
    v5_factory = learner.DyConAgent

    def DyConAgent(cfg, dims):   # noqa: N802
        u = cfg.get('umbra1') or {}
        if u.get('enabled'):
            from dycon_umbra1.agent import UMBRA_STATE_KEYS, Umbra1Agent
            learner.STATE_KEYS = rollout.STATE_KEYS = UMBRA_STATE_KEYS
            DualRecorder.cfg_u = u
            DualRecorder.prm = None
            from dycon4.tasks import MapParams
            DualRecorder.prm = MapParams.from_cfg(cfg)
            DualRecorder.total = int(cfg.training.total_steps)
            return Umbra1Agent(cfg, dims)
        DualRecorder.cfg_u = None
        return v5_factory(cfg, dims)
    learner.DyConAgent = DyConAgent

    # 5. Child processes.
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

    # 5b. No diagnostic colour head: the evaluators must not read ``target_logits``.
    from dycon import methods
    base_init, base_load = methods.DyConMethod.__init__, methods.DyConMethod.load_for_eval

    def m_init(self, *args, **kwargs):
        base_init(self, *args, **kwargs)
        if getattr(getattr(self, 'agent', None), 'umbra1', False):
            self.has_target_head = False
    methods.DyConMethod.__init__ = m_init

    def m_load(self, *args, **kwargs):
        out = base_load(self, *args, **kwargs)
        if getattr(self.agent, 'umbra1', False):
            self.has_target_head = False
        return out
    methods.DyConMethod.load_for_eval = m_load

    # 6. Policy: claim round + navigator.
    base_act = rollout.DyConPolicy.act

    def act(self, obs, epsilon, *args, **kwargs):
        if not getattr(self.agent, 'umbra1', False):
            return base_act(self, obs, epsilon, *args, **kwargs)
        from dycon_umbra1.candidates import navigate
        from dycon_umbra1.claim import resolve
        choice, record = base_act(self, obs, epsilon, *args, **kwargs)
        ag = self.agent
        dev = self.state['h'].device
        aux = record['aux']
        util = torch.as_tensor(aux['util'], device=dev)
        valid = torch.as_tensor(aux['valid'], device=dev)
        goal = torch.as_tensor(aux['goal'], device=dev)
        alive = torch.as_tensor(np.asarray(obs['alive']), device=dev).float()
        ch = torch.as_tensor(choice, device=dev).long()
        if ag.claim_on:
            link = torch.as_tensor(np.asarray(obs['links'])[:, -1], device=dev).float()
            ch = resolve(ch, util, valid, link, alive)
        ch = ch * alive.long()
        o = torch.as_tensor(np.asarray(obs['o']), device=dev).float()
        c_raw = torch.as_tensor(np.asarray(obs['c']), device=dev).float()
        g = goal.gather(2, ch.view(*ch.shape, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
        prim = navigate(o[..., 2:4], o[..., 0:2], g, c_raw, float(ag.cfg_u.r_slow)) * alive.long()
        self.state['a'] = ch
        opt = ch.cpu().numpy()
        record['option'] = opt
        record['aux']['job'] = np.where(np.asarray(obs['alive']) > 0, opt, -1)
        record['aux']['target'] = g.cpu().numpy()
        record['aux'] = {k: v for k, v in record['aux'].items() if k not in ('util', 'goal')}
        return prim.cpu().numpy(), record
    rollout.DyConPolicy.act = act

    # 7. Replay windows: the option as the action; hindsight duals.
    base_rec = rollout.WindowRecorder

    class DualRecorder(base_rec):
        cfg_u = None
        prm = None
        total = 1
        beta_t = 0.0

        def add(self, obs, actions, rewards, record=None, m_used=None):
            if record is not None and 'option' in record:
                actions = record['option']
            if self.cfg_u is not None:
                n = max(float(np.asarray(obs['alive']).sum()) / max(len(rewards), 1), 1.0)
                DualRecorder.beta_t = 0.999 * DualRecorder.beta_t + 0.001 * float(np.mean(rewards)) / n
            return super().add(obs, actions, rewards, record, m_used)

        def windows(self, t):
            out = super().windows(t)
            if self.cfg_u is None or not out:
                return out
            from dycon_umbra1.oracle import window_duals
            for b, w in enumerate(out):
                first = list(self.steps[b])[-self.W]
                d, mk = window_duals(first, t - (self.W - 1), max(DualRecorder.beta_t, 0.0), self.cfg_u,
                                     self.prm.speed, self.prm.breach)
                w['dual'], w['dual_mask'] = d, mk
            return out
    rollout.WindowRecorder = DualRecorder

    # 8. Learner.
    base_terms = learner.DyConLearner.loss_terms

    def loss_terms(self, b, T_r, step):
        ag = self.agent
        if not getattr(ag, 'umbra1', False):
            return base_terms(self, b, T_r, step)
        tg = self.target_agent
        cfg_u = ag.cfg_u
        T = b['a'].shape[1] - 1
        frac = max(float(cfg_u.alpha_anneal_frac), 1e-9)
        alpha = min(1.0, step / (frac * max(self.cfg.training.total_steps, 1)))
        teach = random.random() > alpha
        lam_s = torch.stack([ag.teacher(b['o'][:, t], b['e'][:, t], b['c'][:, t], b['ms'][:, t], b['alive'][:, t])
                             for t in range(T + 1)])                                      # [T+1,B,8]
        ag._stash.clear()
        ag.collect, ag._step = True, 0
        ag.price_override = lam_s if teach else None
        try:
            online = self._unroll(ag, b, T_r, T)
        finally:
            ag.collect, ag.price_override = False, None
        Q = torch.stack([self._mix(self.mixer, b, t, q.gather(-1, b['a'][:, t].unsqueeze(-1)).squeeze(-1).clamp_min(-1e4))
                         for t, (q, _) in enumerate(online)], -1)
        with torch.no_grad():
            tg.claim_in_q, tg._step = True, 0
            tg.price_override = lam_s.detach() if teach else None
            try:
                target = self._unroll(tg, b, T_r, T + 1)
            finally:
                tg.claim_in_q, tg.price_override = False, None
            NQ = torch.stack([self._mix(self.target_mixer, b, t, q.max(-1)[0].clamp_min(-1e4))
                              for t, (q, _) in enumerate(target)], -1)
            y = b['r'][:, :-1] + self.cfg.training.gamma * NQ[:, 1:]
        l_td = F.mse_loss(Q, y)
        zero = torch.zeros((), device=Q.device)
        l_dual = l_dis = zero
        if 'dual' in b:
            mk = b['dual_mask']
            l_dual = ((lam_s[0] - b['dual']) ** 2 * mk).sum(-1).mean()
        if ag._stash:
            student, fresh = ag._stash[0]
            l_dis = (fresh * (student - lam_s[0].detach().unsqueeze(1)) ** 2).sum(-1).mean()
        ag._stash.clear()
        loss = l_td + float(cfg_u.beta_dual) * l_dual + float(cfg_u.gamma_distill) * l_dis
        named = dict(q_loss=l_td, dual_loss=l_dual, distill_loss=l_dis, total_loss=loss,
                     price_alpha=torch.tensor(alpha), teacher_used=torch.tensor(float(teach)),
                     teacher_price=lam_s[0][:, 1:].mean().detach())
        extra = dict(use_target=False, l_tg=zero, td=l_td, div=0.0, cap=0.0, ent=0.0, lam=(0.0, 0.0, 0.0),
                     base=(0.0, 0.0, 0.0), warm=0.0)
        return loss, named, extra
    learner.DyConLearner.loss_terms = loss_terms
    _STATE['done'] = True
