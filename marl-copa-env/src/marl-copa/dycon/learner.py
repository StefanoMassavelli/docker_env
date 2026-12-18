"""CTDE learner of DyCon.

Training (centralised): the per-agent Q-values of the actions taken are mixed
by COPA's unmodified monotonic A-QMIX mixer, ``Q_tot = f_{h_team}(Q^1..Q^n)``,
whose hypernetworks see the global state ``s_t`` (all observations, entities,
characteristics) and the global mask ``M*`` (``ms``). **This is the only place
where the global state is used**; it never reaches the agent.

One update (brief, "Loss"):

    L = L_TD + lambda_a L_acc + lambda_m L_MI + lambda_c L_coh  [+ lambda_bal L_bal]

(``L_bal`` = team role balance, user request, ``loss.use_balance``; see
:func:`dycon.modules.losses.balance_loss`.)

User options (2026-11-19, revised 2026-11-21; NOT in the brief): ``L_acc`` with a margin (``loss.acc_margin``,
default 0), ``+ w(step) (lambda_div L_div + lambda_cap L_cap + lambda_ent L_ent)`` with the warm-up ``w`` of
:func:`dycon.config.warmup_factor` (over the total steps) and the invader gate (``loss.div_gate``, global
``ms``: loss only), and ``L_coh`` switched off at pick-up / delivery steps (``loss.coh_reset_on_events``).
Plan losses v2 (default): L_div / L_cap on straight-through one-hot rows (``loss.div_form = sharp``, tau 0,
optional ``loss.div_temp``); L_ent (row entropy) off by default. Weights: :func:`dycon.config.loss_weights`
(calibrated per observation mode when null). Logged every update (no gradient): ``acc_js`` (raw),
``div_loss``, ``cap_loss``, ``ent_loss``, ``plan_entropy_frac``, ``<term>_frac_td`` and (every
``assumptions.grad_frac_every`` updates) ``<term>_grad_frac_td`` (:func:`ratio_weights`), ``M3_conflict_rate``,
``same_role_frac``, ``role_overlap`` and ``role_mass_r<k>`` (see :func:`dycon.modules.losses.role_stats`).
:class:`PlanGuard` (fed by :mod:`dycon.train`) prints the entropy / L_div warnings and the drift table.

* windows of T + 1 = 5 steps are sampled from the replay buffer; each window
  stores the carried agent state at its first step and the messages of the
  two steps before it (for delayed messages);
* the online agent re-runs all K consensus rounds with gradients at every
  step of the window (``z`` comes from the K rounds), so the TD gradient
  reaches the attention weights, g_theta, f_loc and W_psi;
* the target agent / mixer (refreshed every ``target_update`` updates) give
  ``max_a Q_tot`` at t + 1 (COPA's one-step TD target, no terminal masking:
  windows never cross an episode end);
* ``L_acc``, ``L_coh`` are averaged over the T steps that have a TD error;
  ``L_MI`` uses the role at the window start and the trajectory t+1..t+T;
* diagnostic ``L_target`` (weight ``lambda_t``): the read-only colour head at the
  window start against the label built from the window's own steps
  (:func:`dycon.readout.target_label`). Its inputs are detached, so it trains
  the head only; it is added to the total loss for convenience (one optimiser).
"""
import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import RMSprop

from dycon import paths
from dycon.config import COPA_METHODS
from dycon.modules.agent import DyConAgent, STATE_KEYS
from dycon.config import div_tau, loss_weights, warmup_factor
from dycon.env.dynamic_env import INVADER_LANDMARK
from dycon.modules.losses import (RolePosterior, agreement_loss, balance_loss, capacity_loss, coherence_loss,
                                  diversity_loss, mi_loss, role_stats, row_entropy_frac, target_loss)
from dycon.rollout import MSG_KEYS, LONG_KEYS, local_view

paths.setup()
from modules.mixer import Mixer                    # noqa: E402  (unmodified COPA)
from modules.replay_buffer import ReplayBuffer     # noqa: E402  (unmodified COPA)


PLAN_TERMS = ('div', 'cap', 'ent')


class VDNMixer(nn.Module):
    """VDN mixing (Sunehag et al. 2018): ``Q_tot`` = sum of the active agents' Q; no parameters, same call as ``Mixer``."""
    def forward(self, o, e, c, qa, ms):
        return (qa * ms.sum(-1).gt(0).float()).sum(-1)


def build_mixer(cfg, dims):
    """``model.mixer``: aqmix (COPA's A-QMIX hypernetwork mixer, default) or vdn (arm v42_vdn, user 2026-12-17)."""
    if cfg.model.get('mixer', 'aqmix') == 'vdn':
        return VDNMixer()
    return Mixer(copa_namespace(cfg, dims, 'aqmix'))


def ratio_weights(cfg, warm):
    """Weights of the logged ratios ``<term>_frac_td`` / ``<term>_grad_frac_td`` (L_div, L_cap, L_ent).

    The effective weight (base x warm-up) of an active term; for a term that is off (weight 0) the calibrated
    weight of the observation mode (``assumptions.<key>_A`` / ``_B``) x warm-up, i.e. what it WOULD contribute
    if it were switched on (logging only, never added to the loss).
    """
    mode = 'B' if cfg.obs.mode == 'B' else 'A'
    out = []
    for key, base in zip(('lambda_div', 'lambda_cap', 'lambda_ent'), loss_weights(cfg)):
        w = base if base > 0 else float(cfg.assumptions.get('%s_%s' % (key, mode), 0.0))
        out.append(w * warm)
    return tuple(out)


class PlanGuard:
    """Logging-only checks of the plan losses during training (user, 2026-11-21); never changes the training.

    * warns once when ``plan_entropy_frac`` stays above ``assumptions.plan_entropy_warn`` for more than
      ``plan_entropy_window`` consecutive environment steps (re-armed when it drops back): the plans are
      near-uniform, the case in which ``--lambda-ent`` is justified. Counted only from the end of the loss
      warm-up: the plans start uniform and, with no plan loss at all, stay above 0.9 of ln m until ~1M
      (mode A) / ~2M (B+ego) steps (tr_A1 / tr_Bego1), so an earlier warning carries no information;
    * after the warm-up, logs ``div_above_1pct`` (1 if the running mean of ``div_frac_td`` over the last
      100 updates is >= ``div_min_frac``) and warns once when it is 0 while L_div is on;
    * :meth:`drift_lines`: running means of the value and gradient ratios of L_div / L_cap / L_ent, with
      ``DRIFT`` on an active term outside [``drift_min_frac``, ``drift_max_frac``] of |L_TD| (printed by
      :mod:`dycon.train` at 1M steps and at the end).
    """
    KEYS = tuple('%s_%s' % (t, k) for t in PLAN_TERMS for k in ('frac_td', 'grad_frac_td'))

    def __init__(self, cfg, history=100):
        """Thresholds from ``cfg.assumptions``; which terms are on from :func:`loss_weights`."""
        from collections import deque
        a = cfg.assumptions
        self.h_warn = float(a.get('plan_entropy_warn', 0.9))
        self.h_window = int(a.get('plan_entropy_window', 100000))
        self.div_min = float(a.get('div_min_frac', 0.01))
        self.lo, self.hi = float(a.get('drift_min_frac', 0.01)), float(a.get('drift_max_frac', 0.30))
        self.warm_end = float(cfg.loss.get('div_warmup_frac', 0.0)) * cfg.training.total_steps
        self.active = dict(zip(PLAN_TERMS, (w > 0 for w in loss_weights(cfg))))
        self.recent = deque(maxlen=history)
        self.high_since = None
        self.h_warned = False
        self.div_warned = False

    def means(self):
        """Running means of the ratios over the last updates (missing keys skipped)."""
        out = {}
        for key in self.KEYS:
            vals = [r[key] for r in self.recent if key in r]
            if vals:
                out[key] = sum(vals) / len(vals)
        return out

    def update(self, step, stats, logger=None):
        """Feed the stats of one update; returns the warning lines to print (often none)."""
        self.recent.append({k: stats[k] for k in self.KEYS if k in stats})
        msgs = []
        h = stats.get('plan_entropy_frac')
        if h is not None and step >= self.warm_end:
            if h > self.h_warn:
                if self.high_since is None:
                    self.high_since = step
                if not self.h_warned and step - self.high_since > self.h_window:
                    self.h_warned = True
                    msgs.append('[plan guard] WARNING: plan_entropy_frac > %g for %s steps (since step %s): the plans are '
                                'near-uniform; consider --lambda-ent' % (self.h_warn, '{:,}'.format(step - self.high_since),
                                                                         '{:,}'.format(self.high_since)))
            else:
                self.high_since, self.h_warned = None, False
        if step >= self.warm_end and self.active['div']:
            mean = self.means().get('div_frac_td')
            if mean is not None:
                above = mean >= self.div_min
                if logger is not None:
                    logger.add_scalar('div_above_1pct', float(above), step)
                if not above and not self.div_warned:
                    self.div_warned = True
                    msgs.append('[plan guard] WARNING: after the warm-up lambda_div * L_div is %.3f %% of |L_TD| (< %g %%)'
                                % (100 * mean, 100 * self.div_min))
        return msgs

    def drift_lines(self, step, label):
        """The calibration-drift table (value and gradient ratios, % of |L_TD|) with DRIFT flags."""
        m = self.means()
        lines = ['[plan drift] %s (step %s; running mean of the last %d updates; %% of |L_TD|; band %g-%g %%)'
                 % (label, '{:,}'.format(step), len(self.recent), 100 * self.lo, 100 * self.hi)]
        for t in PLAN_TERMS:
            v, g = m.get(t + '_frac_td'), m.get(t + '_grad_frac_td')
            flag = ''
            if self.active[t]:
                bad = [n for n, x in (('value', v), ('grad', g)) if x is not None and not self.lo <= x <= self.hi]
                flag = ('  DRIFT (%s)' % ', '.join(bad)) if bad else '  ok'
            else:
                flag = '  (off: would-be ratio at the calibrated weight)'
            lines.append('  L_%-3s value %s  grad %s%s' % (t, '-' if v is None else '%7.3f %%' % (100 * v),
                                                          '-' if g is None else '%7.3f %%' % (100 * g), flag))
        return lines


def copa_namespace(cfg, dims, method):
    """COPA-style config object with the fields COPA's modules read.

    Used to build the unmodified ``Mixer`` (DyCon) and the baselines' ``Agent``,
    ``QLearner`` and ``Coach``. Values come from the DyCon config (brief) or
    from ``inherited_from_copa``.
    """
    from types import SimpleNamespace
    inh = cfg.inherited_from_copa
    ns = SimpleNamespace(
        method=COPA_METHODS.get(method, 'aqmix'), device=cfg.device,
        attribute_dim=dims['attribute_dim'], observation_dim=dims['observation_dim'],
        entity_dim=dims['entity_dim'], n_actions=dims['n_actions'],
        agent_hidden_dim=cfg.model.hidden, n_heads=cfg.model.n_head,
        coach_hidden_dim=inh.coach_hidden_dim, mixer_hidden_dim=inh.mixer_hidden_dim,
        mixer_embed_dim=inh.mixer_embed_dim, centralized_every=inh.centralized_every,
        vi_lambda=inh.vi_lambda, imaginary_lambda=inh.imaginary_lambda,
        lr=cfg.training.lr, optim_alpha=cfg.training.rms_alpha, optim_eps=cfg.training.rms_eps,
        gamma=cfg.training.gamma, grad_norm_clip=cfg.training.grad_clip,
        update_target_every=cfg.training.target_update, buffer_size=cfg.training.buffer_size,
        batch_size=cfg.training.batch_size, max_steps=cfg.env.max_steps,
        update_every=inh.update_every, has_consensus=False)
    ns.has_coach = 'coach' in ns.method
    if ns.has_coach and cfg.assumptions.copa_batch_adjustment:
        # COPA's own rule (copa/config/config.py), kept for the baselines (flagged).
        ns.batch_size = int(ns.batch_size * 8 / ns.centralized_every)
    return ns


class WindowBuffer(ReplayBuffer):
    """COPA's FIFO ring buffer, storing one dict of numpy arrays per window."""
    def push(self, window):
        """Store one window dict."""
        super().push(window)

    def sample(self, batch_size):
        """Sample ``batch_size`` windows and stack each field into [batch, ...]."""
        batch = [entry[0] for entry in random.sample(self.buffer, batch_size)]
        return {k: np.stack([w[k] for w in batch]) for k in batch[0]}


class DyConLearner:
    """Owns the DyCon agent, the mixer, their targets, the role posterior and the optimiser.

    Args:
        cfg: DyCon configuration.
        dims: Environment sizes (observation_dim, attribute_dim, entity_dim, n_actions).
    """
    def __init__(self, cfg, dims):
        """Build networks, target copies, a single RMSprop optimiser and the buffer."""
        self.cfg, self.dims = cfg, dims
        self.device = torch.device(cfg.device)
        self.mode = cfg.obs.mode
        self.agent = DyConAgent(cfg, dims).to(self.device)
        self.mixer = build_mixer(cfg, dims).to(self.device)
        self.posterior = RolePosterior(cfg, dims).to(self.device)
        self.target_agent = copy.deepcopy(self.agent)
        self.target_mixer = copy.deepcopy(self.mixer)
        for net in (self.target_agent, self.target_mixer):
            for p in net.parameters():
                p.requires_grad = False
        self.params = list(self.agent.parameters()) + list(self.mixer.parameters()) + list(self.posterior.parameters())
        self.params = [p for p in self.params if p.requires_grad]
        head = {id(p) for p in self.agent.target_head.parameters()}
        self.head_params = [p for p in self.params if id(p) in head]          # diagnostic colour head
        self.policy_params = [p for p in self.params if id(p) not in head]    # everything that acts
        tr = cfg.training
        self.optimizer = RMSprop(self.params, lr=tr.lr, alpha=tr.rms_alpha, eps=tr.rms_eps)
        self.buffer = WindowBuffer(tr.buffer_size)
        self.t = 0

    # ------------------------------------------------------------- utilities
    def _batch_to_torch(self, batch):
        """Window dict of numpy arrays -> tensors on the device."""
        return {k: torch.as_tensor(v).to(self.device).long() if (k in LONG_KEYS or k == 's0_a')
                else torch.as_tensor(v).to(self.device).float() for k, v in batch.items()}

    def _step_obs(self, b, t):
        """Local observation dict of window step ``t`` (what the agent may see)."""
        obs = {k: b[k][:, t] for k in ('o', 'e', 'c', 'm', 'alive', 'links', 'rc') if k in b}
        for k in ('ob_self', 'ob_tok', 'ob_mask'):
            if k in b:
                obs[k] = b[k][:, t]
        obs['delay'] = b['delay']
        return local_view(obs, self.mode)

    @staticmethod
    def _history(b):
        """Message history before the window: ``[msgs(start-2), msgs(start-1)]`` (most recent last)."""
        K = b['hist_L'].shape[2] if b['hist_L'].dim() > 2 else 0
        out = []
        for d in (1, 0):   # index 1 = start-2 (older), index 0 = start-1
            out.append([{key: b['hist_' + key][:, d, k] for key in MSG_KEYS} for k in range(K)])
        return out

    def _mix(self, mixer, b, t, qa):
        """COPA's A-QMIX mixing at window step t, with COPA's input preprocessing.

        Uses the GLOBAL state (o, e, c of all agents) and the global mask M* = ms.
        """
        ms = b['ms'][:, t]
        alive = ms.sum(-1, keepdim=True).gt(0).float()
        o = b['o'][:, t] * alive
        c = (b['c'][:, t] - 0.5) * alive
        return mixer(o, b['e'][:, t], c, qa, ms)

    def _unroll(self, agent, b, T_r, steps):
        """Run ``agent`` over the first ``steps`` window steps from the stored start state.

        Returns:
            Lists over steps of ``(q, aux, alive)``.
        """
        state = {k: b['s0_' + k] for k in STATE_KEYS}
        hist = self._history(b)
        out = []
        for t in range(steps):
            q, state, msgs, aux = agent.forward_step(self._step_obs(b, t), state, hist, T_r)
            state['a'] = b['a'][:, t]
            hist = (hist + [msgs])[-2:]
            out.append((q, aux))
        return out

    # ---------------------------------------------------------------- update
    def plan_params(self):
        """Parameters of the plan head (the consensus that produces the plan logits L): gradient ratios."""
        return [p for p in self.agent.consensus.parameters() if p.requires_grad]

    def loss_terms(self, b, T_r, step):
        """Every loss term of one batch of windows (with gradients), shared by :meth:`update` and the diagnostics.

        Args:
            b: Batch of windows on the device (:meth:`_batch_to_torch`).
            T_r: Role temperature.
            step: Environment step (warm-up of the plan losses).

        Returns:
            ``(loss, named, extra)``: the policy loss (L_target not included), a dict of the logged scalar
            tensors, and ``extra`` with the head terms (``use_target``, ``l_tg``), the unweighted plan terms
            (``td``, ``div``, ``cap``, ``ent``) and the effective / base weights (``lam``, ``base``).
        """
        cfg = self.cfg
        T = b['a'].shape[1] - 1
        # Online unroll over t = 0..T-1 (with gradients).
        online = self._unroll(self.agent, b, T_r, T)
        lo = cfg.loss
        margin = float(lo.get('acc_margin', 0.0))
        form = lo.get('div_form', 'sharp')
        tau = div_tau(cfg)
        div_temp = lo.get('div_temp') if form == 'sharp' else None
        cap_frac = float(lo.get('cap_max_frac', 0.5))
        gate_on = lo.get('div_gate', 'invader') == 'invader'
        reset_on = bool(lo.get('coh_reset_on_events', False)) and 'hold_change' in b
        # Old training (--legacy, scripts/dycon_train_old.sh): none of the plan terms, statistics or gradient
        # ratios added since 2026-11-19 is computed at all (not merely weighted 0). Same numbers, less work.
        legacy = bool(cfg.training.get('legacy', False))
        Q, l_acc, l_coh, acc_js, l_div, l_cap, l_ent, h_plan = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        stats_t = []
        inv_frac = []
        z_prev, alive_prev = b['s0_z'], b['s0_alive']
        for t, (q, aux) in enumerate(online):
            qa = q.gather(-1, b['a'][:, t].unsqueeze(-1)).squeeze(-1)
            Q.append(self._mix(self.mixer, b, t, qa))
            alive = b['alive'][:, t]
            acc_t, js_t = agreement_loss(aux['P'], aux['known'], b['G'][:, t], margin, raw=True)
            l_acc, acc_js = l_acc + acc_t, acc_js + js_t
            l_coh = l_coh + coherence_loss(aux['z'], z_prev, alive, alive_prev, b['since_event'][:, t],
                                           cfg.loss.coh_off_steps, reset=b['hold_change'][:, t] if reset_on else None)
            z_prev, alive_prev = aux['z'], alive
            if 'inv_report' in aux:                      # --invader-psi: share of alive agents holding a report
                inv_frac.append((aux['inv_report'][..., 0] * alive).sum() / alive.sum().clamp_min(1))
            if legacy:
                continue
            # Invader active at this step (global alive mask M*, used inside the loss only: CTDE).
            gate = None
            if gate_on:
                ms = b['ms'][:, t]
                gate = ms[:, :, ms.shape[1] + INVADER_LANDMARK].amax(-1)
            soft = None
            if div_temp is not None:                     # sharp backward through softmax(L / div_temp)
                soft = F.softmax(aux['L'] / float(div_temp), dim=-1) * aux['known'].unsqueeze(-1)
            l_div = l_div + diversity_loss(aux['P'], aux['known'], alive, tau, gate, form, soft)
            l_cap = l_cap + capacity_loss(aux['P'], aux['known'], alive, cap_frac, gate, form, soft)
            l_ent = l_ent + row_entropy_frac(aux['P'], aux['known'], alive, gate)
            h_plan = h_plan + row_entropy_frac(aux['P'].detach(), aux['known'], alive)
            stats_t.append(role_stats(aux['P'], aux['known'], b['G'][:, t], aux['z'], alive))
        Q = torch.stack(Q, -1)                                            # [batch, T]
        l_acc, l_coh, acc_js = l_acc / T, l_coh / T, acc_js / T
        if legacy:
            warm, base, lam = 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        else:
            l_div, l_cap, l_ent, h_plan = l_div / T, l_cap / T, l_ent / T, h_plan / T
            warm = warmup_factor(cfg, step)
            base = loss_weights(cfg)             # (div, cap, ent): explicit, or calibrated per observation mode (null)
            lam = tuple(w * warm for w in base)
        # Target: max_a Q_tot at t = 1..T (target agent re-runs its own consensus).
        with torch.no_grad():
            target = self._unroll(self.target_agent, b, T_r, T + 1)
            NQ = torch.stack([self._mix(self.target_mixer, b, t, q.max(-1)[0]) for t, (q, _) in enumerate(target)], -1)
            r = b['r'][:, :-1]
            if cfg.reconnect.mode == 'shaping':
                # Training-only potential-based shaping (dycon/reconnect.py); logged rewards / M1 untouched.
                from dycon.reconnect import shaped_rewards
                r = shaped_rewards(r, b['pos'], b['alive'], cfg.training.gamma,
                                   cfg.assumptions.reconnect_shaping_weight)
            td_target = r + cfg.training.gamma * NQ[:, 1:]
        l_td = F.mse_loss(Q, td_target)
        # L_MI: role at the window start, posterior from the agent's own steps 1..T.
        if cfg.loss.use_mi:
            post = self.posterior([self._step_obs(b, t) for t in range(1, T + 1)],
                                  [b['a'][:, t] for t in range(1, T + 1)])
            l_mi, nll, ent = mi_loss(online[0][1]['own_logits'], T_r, post, b['alive'][:, 0], cfg.loss.eta_H)
        else:
            l_mi = nll = ent = torch.zeros((), device=self.device)
        # L_bal (user request): the team's mean role distribution should be spread.
        use_bal = bool(cfg.loss.get('use_balance', False))
        l_bal, team_ent = balance_loss(online[0][1]['own_logits'], T_r, b['alive'][:, 0])
        # L_target (diagnostic): the head reads detached inputs, so this term only trains the head.
        use_target = cfg.loss.use_target and 'target_label' in b
        if use_target:
            l_tg, acc_tg = target_loss(online[0][1]['target_logits'], b['target_label'], b['alive'][:, 0])
        else:
            l_tg = acc_tg = torch.zeros((), device=self.device)
        loss = l_td
        if cfg.loss.use_acc:
            loss = loss + cfg.loss.lambda_a * l_acc
        if cfg.loss.use_mi:
            loss = loss + cfg.loss.lambda_m * l_mi
        if cfg.loss.use_coh:
            loss = loss + cfg.loss.lambda_c * l_coh
        if use_bal:
            loss = loss + cfg.assumptions.role_balance_lambda * l_bal
        for w, term in zip(lam, (l_div, l_cap, l_ent)):
            if w > 0:
                loss = loss + w * term
        named = dict(q_loss=l_td, acc_loss=l_acc, coh_loss=l_coh, mi_loss=l_mi, mi_nll=nll, role_entropy=ent,
                     total_loss=loss, team_role_entropy=team_ent)
        if use_bal:
            named['balance_loss'] = l_bal
        if use_target:
            named.update(target_loss=l_tg, target_acc=acc_tg)
        if margin > 0:
            named['acc_js'] = acc_js
        if inv_frac:
            named['inv_report_frac'] = torch.stack(inv_frac).mean().detach()
        if legacy:
            return loss, named, dict(use_target=use_target, l_tg=l_tg, td=l_td, div=0.0, cap=0.0, ent=0.0, lam=lam,
                                     base=base, warm=warm)
        named.update(div_loss=l_div.detach(), cap_loss=l_cap.detach(), ent_loss=l_ent.detach(), plan_entropy_frac=h_plan)
        td_abs = l_td.detach().abs().clamp_min(1e-12)
        for key, w, term in zip(PLAN_TERMS, ratio_weights(cfg, warm), (l_div, l_cap, l_ent)):
            named[key + '_frac_td'] = w * term.detach() / td_abs
        for key in ('M3_conflict_rate', 'same_role_frac', 'role_overlap'):
            named[key] = torch.stack([st[key] for st in stats_t]).mean()
        mass = torch.stack([st['role_mass'] for st in stats_t]).mean(0)
        for r in range(mass.shape[0]):
            named['role_mass_r%d' % r] = mass[r]
        extra = dict(use_target=use_target, l_tg=l_tg, td=l_td, div=l_div, cap=l_cap, ent=l_ent, lam=lam, base=base,
                     warm=warm)
        return loss, named, extra

    def grad_ratios(self, b, T_r, step):
        """``||grad (w L_term)|| / ||grad L_TD||`` on the plan-head parameters for L_div, L_cap and L_ent.

        ``w`` as for the value ratios (:func:`ratio_weights`). Measured on the update's batch ``b`` with ONE
        separate forward pass per term, each backpropagated once (no ``retain_graph``): re-running a
        ``torch.compile``d backward (fast math) on a retained graph gave NaN gradients in the update that
        followed (B+ego calibration runs, 2026-11-21). Run in a forked RNG, so the training stream (the
        Gumbel draw of L_MI) is the same with or without measurements. No gradient is accumulated.
        """
        params = self.plan_params()
        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] \
            if self.device.type == 'cuda' else []

        def norm(key, w=1.0):
            _, _, extra = self.loss_terms(b, T_r, step)
            t = w * extra[key]
            if not t.requires_grad:
                return 0.0
            grads = torch.autograd.grad(t, params, allow_unused=True)
            return float(torch.sqrt(sum((g ** 2).sum() for g in grads if g is not None) + 0.0))

        with torch.random.fork_rng(devices=devices):
            td = max(norm('td'), 1e-12)
            out = {}
            for key, w in zip(PLAN_TERMS, ratio_weights(self.cfg, warmup_factor(self.cfg, step))):
                out[key + '_grad_frac_td'] = (norm(key, w) if w > 0 else 0.0) / td
        return out

    def update(self, T_r, logger=None, step=0):
        """One gradient step on a sampled batch of windows.

        Args:
            T_r: Current role temperature (annealed by the caller).
            logger: Object with ``add_scalar(tag, value, step)`` or None.
            step: Environment step (x axis of the logs).

        Returns:
            Dict of the scalar losses, or None while the buffer is too small.
        """
        cfg = self.cfg
        if len(self.buffer) < cfg.training.batch_size:
            return None
        self.t += 1
        b = self._batch_to_torch(self.buffer.sample(cfg.training.batch_size))
        every = 0 if cfg.training.get('legacy') else int(cfg.assumptions.get('grad_frac_every', 100))
        if every > 0 and (self.t - 1) % every == 0:
            self.last_grad_ratios = self.grad_ratios(b, T_r, step)   # reused until the next measurement
        loss, named, extra = self.loss_terms(b, T_r, step)
        self.optimizer.zero_grad()
        # The head's term is backpropagated together but clipped separately, so the
        # gradient-norm clipping of the policy parameters is exactly what it was without it.
        (loss + cfg.loss.lambda_t * extra['l_tg'] if extra['use_target'] else loss).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.policy_params, cfg.training.grad_clip)
        torch.nn.utils.clip_grad_norm_(self.head_params, cfg.training.grad_clip)
        self.optimizer.step()
        if self.t % cfg.training.target_update == 0:
            self.update_targets()
        named['grad_norm'] = grad_norm
        # All logged scalars in ONE device -> host copy (each float(tensor) is a synchronisation).
        vals = torch.stack([torch.as_tensor(v, device=self.device).detach().float().reshape(()) for v in named.values()])
        stats = dict(zip(named, vals.cpu().tolist()))
        stats['T_r'] = float(T_r)
        stats.update(getattr(self, 'last_grad_ratios', {}))
        if any(extra['base']):                         # effective weights (warm-up included) whenever a plan loss is on
            stats.update(zip(('lambda_div', 'lambda_cap', 'lambda_ent'), extra['lam']))
        if logger is not None:
            for k, v in stats.items():
                logger.add_scalar(k, v, step)
        return stats

    def update_targets(self):
        """Copy the online agent and mixer into the target networks."""
        self.target_agent.load_state_dict(self.agent.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def save(self, path):
        """Save agent / mixer / posterior / optimiser weights into directory ``path``."""
        torch.save(self.agent.state_dict(), f'{path}/agent.th')
        torch.save(self.mixer.state_dict(), f'{path}/mixer.th')
        torch.save(self.posterior.state_dict(), f'{path}/posterior.th')
        torch.save(self.optimizer.state_dict(), f'{path}/opt.th')

    def load(self, path):
        """Load weights saved by :meth:`save` and refresh the targets."""
        kw = dict(map_location=self.device)
        self.agent.load_state_dict(torch.load(f'{path}/agent.th', **kw))
        self.mixer.load_state_dict(torch.load(f'{path}/mixer.th', **kw))
        self.posterior.load_state_dict(torch.load(f'{path}/posterior.th', **kw))
        self.optimizer.load_state_dict(torch.load(f'{path}/opt.th', **kw))
        self.update_targets()
