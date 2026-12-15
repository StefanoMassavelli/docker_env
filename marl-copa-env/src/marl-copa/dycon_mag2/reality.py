"""Reality field (Mag2 stage 1). Every number comes from the environment's rules, nothing is learned.

Environment facts (copa/environment/mpe84_5.py, multiagent/core.py, dycon/env/*):
* step dt = 0.1, velocity damping 0.25, force = accel * direction (4 axis directions), accel = 5 * speed attribute,
  |velocity| clipped to the speed attribute; so an agent moves at most 0.1 * speed per step.
* sizes: agent 0.04, home 0.08 at (0, 0), resource 0.05, invader 0.03; contact when distance <= sum + 0.01.
* pick-up (only when carrying nothing): +10 * skill[colour], the resource respawns at once elsewhere
  (ring 0.4-0.95); delivery at home while carrying: +1; catching the invader: +4 (carrying or not);
  the invader walks 0.05 per step straight to home; reaching home (contact 0.12) is a breach: -4 for the team.

Option values (discounted reward, gamma per step), for agent i at position x:
* resource e of colour k, agent free:  V = g^T(x,e) * (10 c_ik + g^T(e,home) * (1 + W_i))
* home, agent carrying:                 V = g^T(x,home) * (1 + W_i)
* home, agent free / resource, carrying: 0 (nothing happens there)
* invader:                              V = 4 g^t_c + 4 g^t_b if i can catch it at step t_c <= t_b (breach time), else 0
W_i = value of standing free at home = fixed point of  W = max_e g^T(home,e) (10 c_ik + g^T(e,home) (1 + W)).
Depletion: a resource or the invader is worth 0 to i when a teammate committed to it arrives first.
Field: V_i(x) = max over options (soft version: tau * logsumexp(V / tau)).
"""
import numpy as np

DT, DAMP = 0.1, 0.25
R_AGENT, R_HOME, R_RES, R_INV, EXTRA = 0.04, 0.08, 0.05, 0.03, 0.01
REACH = dict(home=R_AGENT + R_HOME + EXTRA, res=R_AGENT + R_RES + EXTRA, inv=R_AGENT + R_INV + EXTRA)
INV_STEP, BREACH = 0.05, R_HOME + R_INV + EXTRA
DIRS = np.array([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
HOME, INV = 0, 7


class TravelModel:
    """Steps to touch a point: T = a * max(0, d - reach) / (DT * speed) + b (a, b fitted on the simulator)."""

    def __init__(self, a=1.0, b=1.0):
        self.a, self.b = a, b

    def __call__(self, d, reach, speed):
        free = np.maximum(0.0, np.asarray(d, float) - reach)
        t = self.a * free / (DT * max(speed, 1e-3)) + self.b * (free > 0)
        return np.ceil(t)


def next_velocity(v, a, speed):
    """Exact one-step velocity under force direction ``a`` (MPE integrate_state)."""
    v2 = v * (1 - DAMP) + DIRS[a] * 5 * speed * DT
    n = np.linalg.norm(v2)
    return v2 / n * speed if n > speed else v2


def track(p, v, goal, speed):
    """Action whose next velocity is closest to full speed towards ``goal`` (the executor of the field)."""
    d = goal - p
    n = np.linalg.norm(d)
    want = d / n * speed if n > 1e-9 else np.zeros(2)
    errs = [np.linalg.norm(next_velocity(v, a, speed) - want) for a in range(5)]
    return int(np.argmin(errs))


def invader_path(q0, t_max):
    """Invader positions at steps 0..t_max (straight to home, 0.05 per step) and the breach step."""
    d0 = np.linalg.norm(q0)
    t_b = int(np.ceil(max(0.0, d0 - BREACH) / INV_STEP))
    ts = np.arange(min(t_b, t_max) + 1)
    u = q0 / max(d0, 1e-9)
    return q0[None] - u[None] * (ts * INV_STEP)[:, None], t_b


class RealityField:
    """Options and values for every agent from the true state (oracle) or from an agent's own map."""

    def __init__(self, gamma=0.99, travel=None, tau=0.5):
        self.g, self.T, self.tau = gamma, travel or TravelModel(), tau

    def home_value(self, skills, speed, res):
        """W: value of being free at home, fixed point over the known resources ``res`` [(pos, colour)]."""
        if not res:
            return 0.0
        legs = [(self.T(np.linalg.norm(p), REACH['res'], speed), self.T(np.linalg.norm(p), REACH['home'], speed),
                 10 * skills[k]) for p, k in res]
        W = 0.0
        for _ in range(60):
            W_new = max(self.g ** t1 * (r + self.g ** t2 * (1 + W)) for t1, t2, r in legs)
            if abs(W_new - W) < 1e-6:
                break
            W = W_new
        return W

    def options(self, x, hold, skills, speed, res, inv, W=None):
        """Per option (kind, index, goal point, arrival step, value) for an agent at ``x``.

        ``res``: list of (index, pos, colour 0..2); ``inv``: invader position or None.
        """
        if W is None:
            W = self.home_value(skills, speed, [(p, k) for _, p, k in res])
        out = []
        d_home = np.linalg.norm(x)
        t_home = self.T(d_home, REACH['home'], speed)
        out.append(('home', HOME, np.zeros(2), t_home, self.g ** t_home * (1 + W) if hold else 0.0))
        for idx, p, k in res:
            t1 = self.T(np.linalg.norm(p - x), REACH['res'], speed)
            t2 = self.T(np.linalg.norm(p), REACH['home'], speed)
            v = self.g ** t1 * (10 * skills[k] + self.g ** t2 * (1 + W)) if not hold else 0.0
            out.append(('res', idx, p, t1, v))
        if inv is not None:
            path, t_b = invader_path(inv, 200)
            tt = self.T(np.linalg.norm(path - x[None], axis=1), REACH['inv'], speed)
            ok = np.nonzero(tt <= np.arange(len(path)))[0]
            if len(ok):
                tc = int(ok[0])
                out.append(('inv', INV, path[tc], tc, 4 * self.g ** tc + 4 * self.g ** t_b))
            else:
                out.append(('inv', INV, path[-1], np.inf, 0.0))
        return out

    def field_at(self, pts, hold, skills, speed, res, inv, soft=True):
        """V_i at each point of ``pts [P, 2]`` (no depletion), for plots and the gradient."""
        vals = []
        W = self.home_value(skills, speed, [(p, k) for _, p, k in res])
        for x in pts:
            v = np.array([o[4] for o in self.options(x, hold, skills, speed, res, inv, W)])
            vals.append(self.tau * np.log(np.exp((v - v.max()) / self.tau).sum()) + v.max() if soft else v.max())
        return np.array(vals)


def assign(opts_by_agent):
    """Depletion by arrival: repeatedly give the best remaining (value) option; a resource / the invader taken by an
    agent that arrives first is worth 0 to the others. Returns {agent: option}."""
    taken, out, left = {}, {}, set(opts_by_agent)
    while left:
        best = None
        for i in left:
            for o in opts_by_agent[i]:
                key = (o[0], o[1])
                if o[0] != 'home' and key in taken and taken[key] <= o[3]:
                    continue
                if best is None or o[4] > best[2][4]:
                    best = (i, key, o)
        i, key, o = best
        out[i] = o
        if o[0] != 'home' and o[4] > 0:
            taken[key] = min(taken.get(key, np.inf), o[3])
        left.discard(i)
    return out
