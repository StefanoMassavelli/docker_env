"""DyCon_Umbra1 hindsight dual oracle (docs/UMBRA_IMPLEMENTATION.md section 6; scipy, training side only).

At every replay-window push, for the window's first step and from the GLOBAL state (a loss may use it, like the
reward): items = resources present at t (seen or not) + the invader if alive; agents = active agents carrying
nothing. Utilities in reward units:

* resource j: ``10 skill_i[colour_j] + 1 - beta_t (T_ij + T_j,home)`` (T in steps at terminal speed), dropped if the
  pick-up and delivery cannot finish before the episode end;
* invader: ``r_def`` if i reaches a point of its path before the breach (:func:`dycon_umbra1.candidates.intercept`),
  else dropped.

LP: ``max sum u_ij x_ij`` s.t. ``sum_i x_ij <= 1`` per item, ``sum_j x_ij <= 1`` per agent, ``x >= 0`` (totally
unimodular: the optimum is an assignment). Item prices ``p*_j = -marginal`` of the item rows (HiGHS duals).
``linear_sum_assignment`` is not used: it returns no duals.
"""
import numpy as np

COLOUR = (-1, 0, 1, 2, 0, 1, 2, -1)


def lp_duals(u):
    """``(value, prices [J], x [I, J])`` of the assignment LP for utilities ``u [I, J]`` (NaN = pair dropped)."""
    from scipy.optimize import linprog
    I, J = u.shape
    pairs = [(i, j) for i in range(I) for j in range(J) if np.isfinite(u[i, j])]
    if not pairs:
        return 0.0, np.zeros(J), np.zeros((I, J))
    c = np.array([-u[i, j] for i, j in pairs])
    A = np.zeros((J + I, len(pairs)))
    for n, (i, j) in enumerate(pairs):
        A[j, n] = 1.0
        A[J + i, n] = 1.0
    res = linprog(c, A_ub=A, b_ub=np.ones(J + I), bounds=(0, None), method='highs')
    if res.status != 0:
        return 0.0, np.zeros(J), np.zeros((I, J))
    x = np.zeros((I, J))
    for n, (i, j) in enumerate(pairs):
        x[i, j] = res.x[n]
    prices = np.clip(-np.asarray(res.ineqlin.marginals[:J]), 0.0, None)
    return float(-res.fun), prices, x


def reachable(own, vstep, inv, home, inv_speed, breach, catch, horizon):
    """numpy twin of :func:`dycon_umbra1.candidates.intercept` (ok only): a point of the invader's path to home is
    reached first, before the breach, within ``horizon`` steps."""
    t = np.arange(horizon + 1, dtype=np.float64)
    to_home = home - inv
    dist = max(float(np.linalg.norm(to_home)), 1e-6)
    run = max(dist - breach, 0.0)
    s = np.minimum(inv_speed * t, run)
    path = inv[None, :] + (to_home / dist)[None, :] * s[:, None]
    reach = np.linalg.norm(path - own[None, :], axis=-1) <= vstep * t + catch
    return bool((reach & (inv_speed * t < run)).any())


def window_duals(item, t_step, beta_t, cfg_u, inv_speed, breach):
    """``(dual [8], mask [8])`` per map slot (1..6 resources, 7 invader) for one stored step ``item``.

    ``item``: the recorder's per-step dict (``o [N, obs]``, ``e [L, 7]``, ``c [N, 4]``, ``ms [N, N + L]``,
    ``alive [N]``); ``t_step`` = the step index in the episode.
    """
    o, e, c = np.asarray(item['o']), np.asarray(item['e']), np.asarray(item['c'])
    alive, ms = np.asarray(item['alive']), np.asarray(item['ms'])
    N = o.shape[0]
    lm_alive = ms[:, N:N + 8].max(0) if ms.shape[-1] >= N + 8 else np.ones(8)
    pos, hold = o[:, 2:4], o[:, 4:8]
    agents = [i for i in range(N) if alive[i] > 0 and hold[i, 0] > 0.5]
    items = [k for k in range(1, 7) if lm_alive[k] > 0] + ([7] if lm_alive[7] > 0 else [])
    dual, mask = np.zeros(8, np.float32), np.zeros(8, np.float32)
    for k in items:
        mask[k] = 1.0
    if not agents or not items:
        return dual, mask
    home = e[0, :2]
    u = np.full((len(agents), len(items)), np.nan)
    for a, i in enumerate(agents):
        vstep = max(0.1 * float(c[i, 3]), 1e-3)
        for b, k in enumerate(items):
            p = e[k, :2]
            if k == 7:
                if reachable(pos[i], vstep, p, home, inv_speed, breach, float(cfg_u.catch_radius),
                             int(cfg_u.intercept_horizon)):
                    u[a, b] = float(cfg_u.r_def)
                continue
            T_go = np.linalg.norm(p - pos[i]) / vstep
            T_back = np.linalg.norm(home - p) / vstep
            if t_step + T_go + T_back > float(cfg_u.horizon_steps):
                continue
            u[a, b] = 10 * float(c[i, COLOUR[k]]) + 1 - beta_t * (T_go + T_back)
    _, prices, _ = lp_duals(u)
    for b, k in enumerate(items):
        dual[k] = prices[b]
    return dual, mask
