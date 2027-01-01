"""Rollout helpers shared by training and evaluation.

* :func:`to_torch` / :func:`local_view` convert the env's numpy observation
  dict into tensors and strip it down to the *local* keys an agent may use.
* :class:`DyConPolicy` runs :class:`~dycon.modules.agent.DyConAgent` step by
  step, keeping the carried consensus state and the message history, and
  produces everything needed for replay windows and metrics.
* :class:`CopaPolicy` runs the unmodified COPA ``Agent`` (+ ``Coach``) for the
  baselines on the same environment.
* :class:`WindowRecorder` turns the per-step records of each environment into
  replay windows of ``T + 1`` steps (COPA's window length with T = 4).
"""
import collections

import numpy as np
import torch

from dycon.modules.agent import LOCAL_KEYS, STATE_KEYS

# Observation keys stored in replay windows, per observation mode.
STEP_KEYS_COMMON = ('o', 'e', 'c', 'm', 'ms', 'alive', 'links', 'G', 'since_event',
                    'rc',      # reconnect obs option (only stored when present)
                    'pos')     # reconnect shaping option (learner only, like the mixer's global state)
STEP_KEYS_B = ('ob_self', 'ob_tok', 'ob_mask')
MSG_KEYS = ('L', 'known', 'age', 'c', 'psi', 'alive')
LONG_KEYS = {'delay', 'since_event', 't', 'a', 'target_label'}
# Readout-only keys kept per step to build the target-head label (dycon/readout.py).
# They never enter the agent: they are reduced to one label per window start.
READOUT_KEYS = ('pos', 'vel', 'alive', 'hold', 'e', 'at', 'lm_alive')


def to_torch(obs, device):
    """Numpy observation dict -> tensors (integer keys as long, the rest float32)."""
    out = {}
    for k, v in obs.items():
        t = torch.as_tensor(np.asarray(v))
        out[k] = (t.long() if k in LONG_KEYS else t.float()).to(device)
    return out


def local_view(obs, mode):
    """Keep only the keys the agent is allowed to see (:data:`LOCAL_KEYS`).

    ``rc`` (reconnect ``obs`` option) is optional: present only when that option is on.
    """
    return {k: obs[k] for k in LOCAL_KEYS[mode] if k in obs}


def tree_numpy(d):
    """Detach a dict of tensors to numpy (float32 / int64)."""
    return {k: v.detach().cpu().numpy() for k, v in d.items()}


def trees_numpy(dicts):
    """:func:`tree_numpy` of several dicts with ONE device -> host copy per dtype.

    Each separate ``.cpu()`` is a synchronisation point; an acting step used to make
    ~40 of them. The tensors of each dtype are flattened into one buffer, copied once
    and split again: the values are exactly those of :func:`tree_numpy`.
    """
    groups = {}
    for n, d in enumerate(dicts):
        for k, v in d.items():
            groups.setdefault(v.dtype, []).append((n, k, v.detach()))
    out = [dict() for _ in dicts]
    for items in groups.values():
        flat = torch.cat([v.reshape(-1) for _, _, v in items]).cpu().numpy()
        at = 0
        for n, k, v in items:
            size = v.numel()
            out[n][k] = flat[at:at + size].reshape(tuple(v.shape))
            at += size
    # Keep the original key order of every dict.
    return [{k: o[k] for k in d} for o, d in zip(out, dicts)]


class DyConPolicy:
    """Stateful wrapper running a DyCon agent over a batch of environments.

    Args:
        agent: :class:`~dycon.modules.agent.DyConAgent`.
        mode: Observation mode ('A' or 'B').
        device: Torch device.
        cfg: Configuration (for the reconnection rule; None = no rule).

    Reconnection ``rule`` (:mod:`dycon.reconnect`, default ON): after the agent
    has received no message for more than ``tau_iso`` steps, its Q-values are
    blended towards the move to the home before epsilon-greedy. The same
    method is used by training and by every evaluation, so the rule is applied
    identically in both. ``record['rally']`` [B, N] marks the steered agents.
    """
    def __init__(self, agent, mode, device, cfg=None):
        """Store the agent; call :meth:`reset` at the start of each episode."""
        from dycon.reconnect import IsolationCounter
        self.agent, self.mode, self.device = agent, mode, device
        self.rule = bool(cfg is not None and cfg.reconnect.mode == 'rule' and mode == 'A' and cfg.consensus.K > 0)
        if self.rule:
            self.tau_iso = int(cfg.assumptions.tau_iso)
            self.blend = float(cfg.assumptions.reconnect_blend)
        self.counter = IsolationCounter()

    def reset(self, obs):
        """New episode: fresh carried state, empty message history, isolation counters at 0."""
        t = to_torch(obs, self.device)
        self.state = self.agent.init_state(t['alive'])
        self.hist = []
        self.counter.reset(obs['alive'])

    @torch.no_grad()
    def act(self, obs, epsilon, T_r):
        """Choose actions for every agent of every environment.

        Returns:
            ``(actions [B, N] numpy, record)`` where ``record`` holds the state
            *before* this step (``state``), this step's messages (``msgs``,
            list of K dicts) and ``aux`` (plan copies, roles) - all numpy.
        """
        t = to_torch(obs, self.device)
        before_t = self.state
        q, state, msgs, aux = self.agent.forward_step(local_view(t, self.mode), self.state, self.hist, T_r)
        silent = self.counter.update(obs['links'], obs['alive'])
        rally = np.zeros(silent.shape, dtype=bool)
        if self.rule:
            from dycon.reconnect import rule_bonus
            rally = (silent > self.tau_iso) & (np.asarray(obs['alive']) > 0)
            q = q + rule_bonus(q, t['o'][..., 2:4], torch.as_tensor(rally, device=q.device), self.blend)
        a = self.agent.epsilon_greedy(q, t['alive'], epsilon)
        state['a'] = a
        self.state = state
        self.hist = (self.hist + [msgs])[-2:]
        aux = {k: v for k, v in aux.items() if k not in ('L', 'psi_heard', 'inv_report')}   # learner-only extras (loss.div_temp; --q-read-psi count; --invader-psi)
        host = trees_numpy([before_t, *msgs, aux, {'a': a}])
        record = dict(state=host[0], msgs=host[1:1 + len(msgs)], aux=host[1 + len(msgs)], rally=rally)
        return host[-1]['a'], record


class CopaPolicy:
    """Unmodified COPA agent (+ coach) acting on the dynamic environment.

    Mirrors the rollout of ``copa/main.py run()`` and the toolkit evaluator:
    the coach (if any) recomputes the team strategy every ``centralized_every``
    steps from the full state; sampled during training, mean at evaluation.

    Args:
        mac: COPA ``Agent``.
        coach: COPA ``Coach`` or None.
        copa_cfg: COPA-style config namespace.
        device: Torch device.
    """
    def __init__(self, mac, coach, copa_cfg, device, pack=None):
        """Store the networks; ``pack`` (mode B): what replaces the mask ``m`` (:func:`dycon.baselines.pack_b`)."""
        self.pack = pack
        self.mac, self.coach, self.cfg, self.device = mac, coach, copa_cfg, device

    def reset(self, obs):
        """New episode: zero GRU input state and previous actions."""
        B, N = obs['alive'].shape
        self.hidden = self.mac.init_hidden(B, N)
        self.prev_a = torch.zeros(B, N, dtype=torch.long, device=self.device)
        self.t = 0
        self.broadcasts = 0

    @torch.no_grad()
    def act(self, obs, epsilon, T_r=None, evaluate=False):
        """COPA step: coach every ``centralized_every`` steps, then ``Agent.step``."""
        m = self.pack(obs) if self.pack else obs['ms'] if 'full' in self.cfg.method else obs['m']
        o_, e_, c_, m_, ms_ = self.mac.tensorize(obs['o'], obs['e'], obs['c'], m, obs['ms'])
        self.broadcasts = 0
        if self.coach is not None and self.t % self.cfg.centralized_every == 0:
            z, mu, _ = self.coach(o_, e_, c_, ms_)
            active = ms_.sum(-1).gt(0).float().unsqueeze(-1)
            self.mac.set_team_strategy((mu if evaluate else z) * (active if evaluate else 1.0))
            self.broadcasts = 1
        a, self.hidden = self.mac.step(o_, e_, c_, m_, ms_, self.hidden, self.prev_a, epsilon)
        a = a * np.asarray(obs['alive']).astype(np.int64)
        self.prev_a = torch.as_tensor(a, dtype=torch.long, device=self.device)
        self.t += 1
        return a, dict(m_used=m)


class WindowRecorder:
    """Assemble replay windows of ``window`` consecutive steps per environment.

    Following COPA, a window is pushed every ``window - 1`` steps (t % T == 0,
    t > 0), so consecutive windows share one step. DyCon windows additionally
    carry the state at the window start and the messages of the two steps
    before it (needed when the channel delays messages).

    Args:
        n_envs: Number of environments B.
        window: Window length T + 1.
        dycon: Whether to record the DyCon-specific fields.
        mode: Observation mode.
        label_fn: Optional ``f(steps) -> [N] labels`` (:func:`dycon.readout.target_label`
            with the radius bound). If given, every window gets ``target_label``,
            the colour label of its first step computed from the window's own
            future steps (training-time information, like the reward).
    """
    def __init__(self, n_envs, window, dycon, mode, label_fn=None, hold_events=False):
        """Create one deque per environment.

        ``hold_events`` (``loss.coh_reset_on_events``): also store ``hold_change [N]`` per step, 1 where
        the agent's held resource differs from the previous step (pick-up or delivery). Learner only.
        """
        self.B, self.W, self.dycon, self.mode = n_envs, window, dycon, mode
        self.label_fn = label_fn
        self.hold_events = bool(hold_events)
        self.keys = STEP_KEYS_COMMON + (STEP_KEYS_B if mode == 'B' else ()) + (('hold_change',) if hold_events else ())

    def reset(self):
        """Start of an episode: clear the per-env histories."""
        self.steps = [collections.deque(maxlen=self.W + 2) for _ in range(self.B)]
        self.prev_hold = None

    def add(self, obs, actions, rewards, record=None, m_used=None):
        """Record step t of every environment (observation *before* acting)."""
        if self.hold_events:
            hold = np.asarray(obs['hold'])
            change = np.zeros(hold.shape, np.float32) if self.prev_hold is None else \
                (hold != self.prev_hold).astype(np.float32)
            self.prev_hold = hold.copy()
        for b in range(self.B):
            item = {k: obs[k][b] for k in self.keys if k in obs}
            if self.hold_events:
                item['hold_change'] = change[b]
            if m_used is not None:
                item['m'] = m_used[b]
            item['a'] = actions[b].astype(np.int64)
            item['r'] = np.float32(rewards[b])
            item['delay'] = np.int64(obs['delay'][b])
            if self.label_fn is not None:
                item['readout'] = {k: obs[k][b] for k in READOUT_KEYS}
            if self.dycon:
                item['state'] = {k: record['state'][k][b] for k in STATE_KEYS}
                item['msgs'] = [{k: msg[k][b] for k in MSG_KEYS} for msg in record['msgs']]
            self.steps[b].append(item)

    def windows(self, t):
        """Windows completed at step ``t`` (empty list unless t % (W-1) == 0 and t > 0)."""
        if t == 0 or t % (self.W - 1) != 0:
            return []
        out = []
        for b in range(self.B):
            seq = list(self.steps[b])
            win, pre = seq[-self.W:], seq[:-self.W][-2:]
            w = {k: np.stack([s[k] for s in win]) for k in self.keys + ('a', 'r') if k in win[0]}
            w['delay'] = win[0]['delay']
            if self.label_fn is not None:
                w['target_label'] = self.label_fn([s['readout'] for s in win])
            if self.dycon:
                w.update({'s0_' + k: v for k, v in win[0]['state'].items()})
                w.update(self._history(pre, win[0]))
            out.append(w)
        return out

    @staticmethod
    def _history(pre, first):
        """Messages of steps start-1 (index 0) and start-2 (index 1) as [2, K, ...] arrays.

        Missing steps (episode start) become all-zero messages, whose ``alive``
        field is 0, i.e. "no message".
        """
        out = {}
        K = len(first['msgs'])
        for key in MSG_KEYS:
            ref = first['msgs'][0][key] if K else None
            rows = []
            for d in (1, 2):
                if len(pre) >= d and K:
                    rows.append(np.stack([m[key] for m in pre[-d]['msgs']]))
                elif K:
                    rows.append(np.zeros((K,) + ref.shape, dtype=ref.dtype))
                else:
                    rows.append(np.zeros((0,), dtype=np.float32))
            out['hist_' + key] = np.stack(rows)
        return out
