"""Metrics M1-M7 and the per-episode event log (brief, "Metrics to log").

M1  mean episodic reward (undiscounted team return over 145 steps).
M2  task counts: resources collected, delivered, invaders caught (+ breaches).
M3  role conflicts (flagged definition ``role_conflict = copy_argmax``): among
    connected pairs (i, l) and rows j held by both, the share whose argmax role
    differs (``argmax P_i[j] != argmax P_l[j]``); count and rate.
M4  role-switch rate: share of agent-steps (agent active at t-1 and t) where
    ``argmax z_i`` changes.
M5  disagreement: mean JS divergence between connected copies on shared rows;
    agreement time: steps after a composition event until disagreement < 0.05
    (brief), searched until the next event / episode end (else "unresolved").
M6  recovery time (flagged ``recovery_rule = rolling_reward``): steps after an
    event until the rolling team-reward rate over ``recovery_window`` steps is
    back to its value just before the event.
M7  messages and bytes per step: user formula
    ``bytes = 4 * K * sum_i (1 + d_c + d_psi + m * |S_i|)`` (age bytes separate).

Diagnostics of the colour / role readouts (user request; :mod:`dycon.readout`;
logged for every test run, never part of the reward):

D_target_acc          head colour == behavioural committed colour, over active
                      agent-steps whose behavioural colour is not "none"
                      (``D_target_acc_all``: over all active agent-steps);
D_colour_conflicts    (step, colour) pairs where >= 2 collecting agents chase a
                      colour with fewer free resources than chasers (+ per-step rate);
D_colour_switch_rate  share of agent-steps (active at t-1 and t, head colour not
                      "none" at both) where the head colour changes (analogue of M4).
D_isolated_frac       share of active agent-steps with zero neighbours in G_t (radio
                      range r_c; isolation diagnosis, docs/diagnosis_isolation.md).
D_rally_frac          share of active agent-steps steered home by the reconnection
                      rule (dycon/reconnect.py; 0 when the rule is off).
D_role_spread         entropy (nats; max log m) of the team's histogram of latent roles
                      (argmax z_i over active agents), averaged over steps. 0 = every
                      agent holds the same role (collapse); log 3 = 1.10 = even spread.
Head-based values are NaN for the baselines (no head) and for old checkpoints.

The event log of every episode (task + composition events) is stored so that
the reward can be recomputed offline with other weights
(:func:`recompute_reward`).
"""
import json
import math

import numpy as np

from dycon.readout import COLLECT, DELIVER, NONE

# Weights of the brief's reward, used to verify the log reproduces the env return.
DEFAULT_WEIGHTS = {'collect': 10.0, 'deliver': 1.0, 'catch': 4.0, 'breach': -4.0}
TINY = 1e-8


def recompute_reward(events, weights=None):
    """Team return of one episode recomputed from its event log.

    ``collect`` contributes ``weights['collect'] * c`` (c = efficiency of the
    collecting agent for that colour); the other events contribute their weight.
    """
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    total = 0.0
    for ev in events:
        if ev['event'] == 'collect':
            total += w['collect'] * ev['c']
        elif ev['event'] in w:
            total += w[ev['event']]
    return total


def js_numpy(p, q):
    """Jensen-Shannon divergence along the last axis (numpy)."""
    mid = 0.5 * (p + q)
    kl = lambda a, b: (a * (np.log(a + TINY) - np.log(b + TINY))).sum(-1)   # noqa: E731
    return 0.5 * kl(p, mid) + 0.5 * kl(q, mid)


def plan_step_stats(P, known, G):
    """Disagreement (M5) and conflicts (M3) of one step of one environment.

    Args:
        P: [N, N, m] plan copies; known: [N, N]; G: [N, N] graph.

    Returns:
        ``(mean_js or nan, n_conflicts, n_pairs)`` over (i, l, j) with
        ``G[i,l] * known[i,j] * known[l,j]``.
    """
    valid = G[:, :, None] * known[:, None, :] * known[None, :, :]          # [i,l,j]
    n = valid.sum()
    if n == 0:
        return math.nan, 0, 0
    js = js_numpy(P[:, None], P[None, :])                                    # [i,l,j]
    arg = P.argmax(-1)                                                       # [i,j]
    conflict = (arg[:, None, :] != arg[None, :, :]) * valid
    return float((js * valid).sum() / n), int(conflict.sum()), int(n)


class EpisodeTrace:
    """Accumulates per-step quantities of ONE environment during an episode."""
    def __init__(self):
        """Empty trace."""
        self.reward, self.alive, self.js, self.conflicts, self.pairs = [], [], [], [], []
        self.role, self.msgs, self.bytes, self.age_bytes, self.event_steps = [], [], [], [], []
        self.colour_b, self.colour_h, self.colour_conf = [], [], []
        self.neighbours = []      # [N] neighbour count in G_t per step (-1 = inactive)
        self.rally = []           # [N] reconnection rule active (bool) per step
        self.confusion = None     # [m, 3] latent role x behavioural role (collect, defend, deliver)

    def add(self, t, reward, alive, since_event, plan=None, comm=(0, 0, 0), read=None):
        """Record step ``t``.

        Args:
            reward: Team reward of the step.
            alive: [N] activity (observation of step t).
            since_event: Steps since the last composition event (0 = event now).
            plan: Optional ``(P, known, G, z)`` for DyCon (M3-M5).
            comm: ``(messages, payload_bytes, age_bytes)`` of the step (M7).
            read: Optional readouts of the step: ``colour`` / ``role`` [N]
                (behavioural, :func:`dycon.readout.readout`), ``conflicts`` (int),
                ``head`` ([N] head colours, or None without a head) and
                ``neighbours`` ([N] neighbour count in G_t).
        """
        self.reward.append(float(reward))
        self.alive.append(np.asarray(alive, dtype=bool))
        if since_event == 0 and t > 0:
            self.event_steps.append(t)
        if plan is not None:
            P, known, G, z = plan
            js, nc, npair = plan_step_stats(P, known, G)
            self.js.append(js)
            self.conflicts.append(nc)
            self.pairs.append(npair)
            self.role.append(np.where(self.alive[-1], z.argmax(-1), -1))
        if read is not None:
            act = self.alive[-1]
            if read.get('neighbours') is not None:
                self.neighbours.append(np.where(act, read['neighbours'], -1))
            if read.get('rally') is not None:
                self.rally.append(np.asarray(read['rally'], bool) & act)
            self.colour_b.append(np.where(act, read['colour'], -1))
            self.colour_h.append(None if read.get('head') is None else np.where(act, read['head'], -1))
            self.colour_conf.append(int(read['conflicts']))
            if plan is not None:
                m = plan[3].shape[-1]
                if self.confusion is None:
                    self.confusion = np.zeros((m, 3))
                beh = np.asarray(read['role'])
                for i in np.where(act & (beh >= COLLECT) & (beh <= DELIVER))[0]:
                    self.confusion[self.role[-1][i], beh[i]] += 1
        self.msgs.append(comm[0])
        self.bytes.append(comm[1])
        self.age_bytes.append(comm[2])

    def _agreement_times(self, threshold):
        """Steps from each event until disagreement < threshold (None if never before next event)."""
        out = []
        js = np.array(self.js, dtype=float)
        for n, s in enumerate(self.event_steps):
            end = self.event_steps[n + 1] if n + 1 < len(self.event_steps) else len(js)
            found = None
            for t in range(s, end):
                if not math.isnan(js[t]) and js[t] < threshold:
                    found = t - s
                    break
            out.append(found)
        return out

    def _recovery_times(self, window):
        """Steps from each event until the rolling reward rate is back to its pre-event value."""
        r = np.array(self.reward)
        out = []
        for n, s in enumerate(self.event_steps):
            if s < window:
                continue            # no full pre-event window: not measurable
            pre = r[s - window:s].mean()
            end = self.event_steps[n + 1] if n + 1 < len(self.event_steps) else len(r)
            found = None
            for t in range(s, end):
                lo = max(s, t - window + 1)          # post-event steps only
                if r[lo:t + 1].mean() >= pre:
                    found = t - s
                    break
            out.append(found)
        return out

    def summary(self, events, agreement_js, recovery_window):
        """Episode-level M1-M7 (NaN where a metric does not apply)."""
        ev = [e['event'] for e in events]
        out = dict(M1_reward=float(np.sum(self.reward)),
                   M2_collected=ev.count('collect'), M2_delivered=ev.count('deliver'),
                   M2_caught=ev.count('catch'), M2_breaches=ev.count('breach'),
                   n_composition_events=len(self.event_steps))
        if self.js:
            pairs = int(np.sum(self.pairs))
            out['M3_conflicts'] = int(np.sum(self.conflicts))
            out['M3_conflict_rate'] = out['M3_conflicts'] / pairs if pairs else math.nan
            roles = np.stack(self.role)
            both = (roles[1:] >= 0) & (roles[:-1] >= 0)
            out['M4_switch_rate'] = float(((roles[1:] != roles[:-1]) & both).sum() / max(both.sum(), 1))
            js = np.array(self.js, dtype=float)
            out['M5_disagreement'] = float(np.nanmean(js)) if np.isfinite(js).any() else math.nan
            at = self._agreement_times(agreement_js)
            ok = [a for a in at if a is not None]
            out['M5_agreement_time'] = float(np.mean(ok)) if ok else math.nan
            out['M5_unresolved'] = len(at) - len(ok)
        else:
            for k in ('M3_conflicts', 'M3_conflict_rate', 'M4_switch_rate', 'M5_disagreement',
                      'M5_agreement_time', 'M5_unresolved'):
                out[k] = math.nan
        rec = self._recovery_times(recovery_window)
        ok = [a for a in rec if a is not None]
        out['M6_recovery_time'] = float(np.mean(ok)) if ok else math.nan
        out['M6_unresolved'] = len(rec) - len(ok)
        out['M7_messages_per_step'] = float(np.mean(self.msgs))
        out['M7_bytes_per_step'] = float(np.mean(self.bytes))
        out['M7_age_bytes_per_step'] = float(np.mean(self.age_bytes))
        out.update(self._readout_summary())
        return out

    def _readout_summary(self):
        """D_* diagnostics (NaN where they do not apply)."""
        out = dict(D_target_acc=math.nan, D_target_acc_all=math.nan, D_colour_switch_rate=math.nan,
                   D_colour_conflicts=math.nan, D_colour_conflict_rate=math.nan, D_isolated_frac=math.nan,
                   D_rally_frac=math.nan, D_role_spread=math.nan)
        if self.role:
            out['D_role_spread'] = role_spread(np.stack(self.role))
        if self.rally:
            act = np.stack(self.alive[:len(self.rally)])
            out['D_rally_frac'] = float(np.stack(self.rally)[act].mean()) if act.any() else math.nan
        if self.neighbours:
            nb = np.stack(self.neighbours)
            act = nb >= 0
            out['D_isolated_frac'] = float((nb[act] == 0).mean()) if act.any() else math.nan
        if not self.colour_b:
            return out
        out['D_colour_conflicts'] = int(np.sum(self.colour_conf))
        out['D_colour_conflict_rate'] = float(np.mean(self.colour_conf))
        if any(h is None for h in self.colour_h):
            return out
        cb, ch = np.stack(self.colour_b), np.stack(self.colour_h)
        act = cb >= 0
        sel = act & (cb != NONE)
        out['D_target_acc'] = float((ch == cb)[sel].mean()) if sel.any() else math.nan
        out['D_target_acc_all'] = float((ch == cb)[act].mean()) if act.any() else math.nan
        both = (ch[1:] >= 0) & (ch[:-1] >= 0) & (ch[1:] != NONE) & (ch[:-1] != NONE)
        out['D_colour_switch_rate'] = float(((ch[1:] != ch[:-1]) & both).sum() / both.sum()) if both.any() \
            else math.nan
        return out


def role_spread(roles):
    """Mean over steps of the entropy of the team's latent-role histogram.

    Args:
        roles: [T, N] argmax role per agent and step, -1 for inactive agents.

    Returns:
        Entropy in nats averaged over steps with at least one active agent (NaN if none).
    """
    roles = np.asarray(roles)
    m = int(roles.max()) + 1 if (roles >= 0).any() else 0
    vals = []
    for row in roles:
        r = row[row >= 0]
        if len(r):
            p = np.bincount(r, minlength=m) / len(r)
            p = p[p > 0]
            vals.append(float(-(p * np.log(p)).sum()))
    return float(np.mean(vals)) if vals else math.nan


def dycon_comm(msgs, cfg, d_c):
    """M7 numbers of one DyCon step of one environment.

    Every active agent broadcasts one message per round; ``|S_i|`` is the
    number of rows of its copy at sending time.

    Args:
        msgs: List of K round messages (numpy dicts, already indexed by env).
        cfg: Configuration.
        d_c: Characteristic size.

    Returns:
        ``(messages, payload_bytes, age_bytes)`` summed over the K rounds.
    """
    n_msgs, payload, ages = 0, 0, 0
    for msg in msgs:
        senders = msg['alive'] > 0
        rows = msg['known'][senders].sum(-1)
        n_msgs += int(senders.sum())
        p, a = _bytes_one_round(rows, cfg, d_c)
        payload += p
        ages += a
    return n_msgs, payload, ages


def _bytes_one_round(rows, cfg, d_c):
    """Bytes of one round: user formula with K = 1."""
    from dycon.comm import message_bytes
    from dycon.config import psi_size
    row = (cfg.get('v45') or {}).get('row_floats') or cfg.model.n_roles    # v4.5: a row = position, load, skills, gains
    return message_bytes(rows, 1, d_c, psi_size(cfg), row,   # + 4 under --invader-psi
                         cfg.channel.bytes_per_float, cfg.assumptions.age_bytes_per_row)


def copa_comm(broadcast, alive_row, cfg):
    """M7 for COPA (flagged ``copa_m7 = coach_downlink``): n_t * (1 + dz) floats on coach steps."""
    if not broadcast:
        return 0, 0, 0
    n = int(np.sum(alive_row))
    return n, n * (1 + cfg.inherited_from_copa.coach_hidden_dim) * cfg.channel.bytes_per_float, 0


def write_jsonl(path, rows):
    """Append dict rows to a JSON-lines file."""
    with open(path, 'a') as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + '\n')
