"""Reconnection of isolated agents: ``--reconnect {off, obs, shaping, rule}`` (default ``rule``).

User choice (2026-11-17): this is a feature, ON by default with the ``rule``
option, switchable off. ``off`` gives the nominal DyCon of the brief. The
isolation diagnosis (``docs/diagnosis_isolation.md``) did NOT confirm that
isolated agents perform worse: this behaviour is a design choice, not a fix
supported by the data. Baselines B2/B3 have no reconnection; any comparison
must say so.

"Isolated" is defined from information the agent itself has: agent i is
isolated when it has received **no message for more than** ``tau_iso`` steps
(``links``: the radio's output, already part of the agent's local input).
Nothing here reads the global state at execution time.

rule (default)
    Execution-time fallback, the same code in training and evaluation
    (:meth:`dycon.rollout.DyConPolicy.act` calls :func:`rule_bonus`). While
    isolated, the Q-values are blended towards the move that heads to a
    **static rally point**, the home at the centre (user choice: a fixed
    spot, so isolated agents converge on one place and meet again there):

        q'_a = q_a + blend * (max_b q_b - min_b q_b) * cos(move_a, home - p_i)

    (``noop`` gets 0). With ``blend >= 1`` the best-aligned move always wins;
    the default 0.5 only tilts the choice. Epsilon-greedy exploration is
    applied after the blend. Mode A only: the agent knows its own absolute
    position (``o[:, 2:4]``); in mode B it has no absolute position or world
    heading, so the rule is inactive there (printed at start). It is also
    inactive with K = 0 (no messages can ever arrive).

obs
    New local input (:func:`ghost_features`, computed by the environment from
    agent i's OWN mask, observation and received links only): an extra
    "ghost teammate" token with ``[relative position of the last teammate i
    saw (2), age / 145, decay ** age, distinct senders heard this step / (N-1),
    steps since the last message / 145]``. Changes the network input.

shaping
    Training-only potential-based shaping of the replayed reward,
    ``r + w (gamma Phi(s_{t+1}) - Phi(s_t))`` with ``Phi = - mean over active
    agents of the distance to the nearest active teammate`` (centralised
    information, used in the learner only, like the mixer). Logged rewards,
    Val, M1 and every reported number use the environment reward.
"""
import numpy as np
import torch

RC_DIM = 6
# Discrete MPE actions (copa/multiagent-particle-envs/multiagent/environment.py, _set_action):
# 0 noop, 1 -x, 2 +x, 3 -y, 4 +y.
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.float32)
AT_HOME = 0.08     # home landmark size: inside it the rule does nothing


class IsolationCounter:
    """Steps since each agent last received a message (from the ``links`` it gets).

    Joiners and agents active at the start begin at 0 (they cannot know yet).
    """
    def reset(self, alive):
        """New episode for a batch: ``alive [B, N]``."""
        self.silent = np.zeros(np.asarray(alive).shape, dtype=np.int64)
        self.prev_alive = np.asarray(alive) > 0

    def update(self, links, alive):
        """Advance one step. ``links [B, K, N, N]`` (receiver i, sender l); returns ``silent [B, N]``."""
        alive = np.asarray(alive) > 0
        links = np.asarray(links)
        heard = links.max(axis=(1, 3)) > 0 if links.shape[1] else np.zeros(alive.shape, bool)
        self.silent = np.where(heard, 0, self.silent + 1)
        self.silent[alive & ~self.prev_alive] = 0            # joiner: fresh counter
        self.silent[~alive] = 0
        self.prev_alive = alive
        return self.silent


def rule_bonus(q, own_pos, isolated, blend):
    """Additive Q bonus of the ``rule`` option.

    Args:
        q: [B, N, 5] Q-values.
        own_pos: [B, N, 2] own absolute position (mode A ``o[..., 2:4]``).
        isolated: [B, N] bool, agents to steer.
        blend: ``assumptions.reconnect_blend``.

    Returns:
        [B, N, 5] tensor to add to ``q`` (zero for non-isolated agents and at home).
    """
    to_home = -own_pos                                                    # home is the origin
    dist = to_home.norm(dim=-1, keepdim=True)
    unit = to_home / dist.clamp_min(1e-6)
    moves = torch.as_tensor(MOVES, device=q.device, dtype=q.dtype)
    cos = unit @ moves.T                                                  # [B, N, 5]; noop 0
    span = (q.max(-1, keepdim=True)[0] - q.min(-1, keepdim=True)[0]).detach()
    on = (isolated & (dist.squeeze(-1) > AT_HOME)).unsqueeze(-1).to(q.dtype)
    return blend * span * cos * on


class GhostTracker:
    """Per-environment state of the ``obs`` option (one env, N slots).

    Every quantity comes from agent i's own local information: its visibility
    row ``m[i]`` and observation ``o`` (mode A) or its own tracks (mode B), and
    the links it received.
    """
    def __init__(self, n_slots, decay, horizon=145.0):
        """``decay``: ghost weight per step of age; ``horizon``: normaliser of ages / counters."""
        self.n, self.decay, self.horizon = int(n_slots), float(decay), float(horizon)

    def reset(self):
        """New episode: no teammate seen yet."""
        self.last = np.zeros((self.n, 2), dtype=np.float32)    # mode A: absolute pos; mode B: ego vector
        self.age = np.full(self.n, np.inf)
        self.silent = np.zeros(self.n, dtype=np.int64)
        self.prev_alive = np.zeros(self.n, dtype=bool)

    def step(self, mode, alive, links, m=None, o=None, ob_tok=None, ob_mask=None):
        """Update with this step's local information and return ``rc [N, RC_DIM]``."""
        alive = np.asarray(alive) > 0
        N = self.n
        self.age = self.age + 1
        joined = alive & ~self.prev_alive
        self.age[joined] = np.inf
        heard_from = np.asarray(links).max(0) if np.asarray(links).shape[0] else np.zeros((N, N))
        heard = heard_from.sum(-1) > 0
        self.silent = np.where(heard | joined, 0, self.silent + 1)
        for i in np.where(alive)[0]:
            if mode == 'A':
                own = o[i, 2:4]
                seen = [j for j in range(N) if j != i and m[i, j] > 0]
                if seen:
                    j = min(seen, key=lambda j: np.hypot(*(o[j, 2:4] - own)))
                    self.last[i], self.age[i] = o[j, 2:4], 0
            else:
                tracks = [j for j in range(N) if j != i and ob_mask[i, j] > 0]
                if tracks:
                    j = min(tracks, key=lambda j: ob_tok[i, j, -1])
                    self.last[i], self.age[i] = ob_tok[i, j, :2], ob_tok[i, j, -1]
        rc = np.zeros((N, RC_DIM), dtype=np.float32)
        for i in np.where(alive)[0]:
            if np.isfinite(self.age[i]):
                rel = self.last[i] - o[i, 2:4] if mode == 'A' else self.last[i]
                rc[i, :2] = rel
                rc[i, 2] = min(self.age[i], self.horizon) / self.horizon
                rc[i, 3] = self.decay ** self.age[i]
            rc[i, 4] = heard_from[i].sum() / max(N - 1, 1)
            rc[i, 5] = min(self.silent[i], self.horizon) / self.horizon
        self.prev_alive = alive
        return rc


def potential(pos, alive):
    """``Phi(s) = - mean_i min_{j != i} |p_i - p_j|`` over active agents (0 with fewer than 2).

    Args:
        pos: [..., N, 2] tensor; alive: [..., N] tensor.
    """
    d = (pos.unsqueeze(-2) - pos.unsqueeze(-3)).norm(dim=-1)              # [..., N, N]
    both = alive.unsqueeze(-1) * alive.unsqueeze(-2)
    eye = torch.eye(pos.shape[-2], device=pos.device, dtype=pos.dtype)
    d = torch.where((both * (1 - eye)) > 0, d, torch.full_like(d, float('inf')))
    near = d.min(-1)[0]
    ok = (alive > 0) & torch.isfinite(near)
    n = ok.sum(-1).clamp_min(1)
    return -(torch.where(ok, near, torch.zeros_like(near)).sum(-1) / n)


def shaped_rewards(r, pos, alive, gamma, weight):
    """Replay rewards with potential-based shaping: ``r_t + w (gamma Phi_{t+1} - Phi_t)``.

    Args:
        r: [B, T] rewards of steps 0..T-1 of the window.
        pos: [B, T+1, N, 2]; alive: [B, T+1, N].
    """
    phi = potential(pos, alive)                                           # [B, T+1]
    return r + weight * (gamma * phi[:, 1:] - phi[:, :-1])
