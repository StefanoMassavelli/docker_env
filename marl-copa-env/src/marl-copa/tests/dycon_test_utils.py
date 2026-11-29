"""Shared helpers for the DyCon unit tests (not a test module itself).

All tests run on the CPU with small sizes. They require PyTorch and the
container's Python environment; they are skipped elsewhere.
"""
try:
    import torch
    HAS_TORCH = True
except ImportError:      # pragma: no cover - host without torch
    HAS_TORCH = False


def cpu_config(**overrides):
    """Default DyCon config on the CPU with optional nested overrides."""
    from dycon.config import load
    base = {'device': 'cpu'}
    for key, value in overrides.items():
        base[key] = value
    return load(overrides=base)


def make_consensus(K=3, eps=0.5, alpha=1.0, eps_loc=0.0, hidden=16, d_psi=4, m=3, n_head=2, tau_exp=3):
    """A small PlanConsensus with explicit constants (alpha = 1 disables g_theta)."""
    from dycon.modules.consensus import PlanConsensus
    torch.manual_seed(0)
    return PlanConsensus(hidden, 4, d_psi, m, n_head, K, alpha, eps, tau_exp, eps_loc, 1.0)


def blank_state(B, N, m=3, d_c=4, d_psi=4, hidden=16, alive=None):
    """Consensus/agent state with nothing known yet."""
    z = torch.zeros
    alive = torch.ones(B, N) if alive is None else alive
    return dict(L=z(B, N, N, m), known=z(B, N, N), age=z(B, N, N), cc=z(B, N, N, d_c),
                cpsi=z(B, N, N, d_psi), hc=z(B, N, N), h=z(B, N, hidden), z=z(B, N, m),
                a=torch.zeros(B, N, dtype=torch.long), alive=alive.clone())


def consensus_step(cons, state, e, c, alive, links, T_r=1.0):
    """One decision step of the consensus only (prepare, init, K rounds, expire), no delay.

    Mirrors ``DyConAgent.forward_step`` without encoder / GRU / Q-head.

    Args:
        links: [B, K, N, N] receive masks.

    Returns:
        ``(state, msgs)``.
    """
    st, psi, _ = cons.prepare(state, e, c, alive)
    st['L'] = cons.initial_plan(st, e)
    loc = cons.f_loc(e)
    delay = torch.zeros(alive.shape[0], dtype=torch.long)
    msgs = []
    for k in range(cons.K):
        msg = cons.message(st, c, psi, alive)
        inbox = cons.select_inbox(msg, [None, None], delay)
        st = cons.round(st, e, alive, inbox, links[:, k], loc)
        msgs.append(msg)
    st = cons.expire(st)
    st['alive'] = alive
    return st, msgs


def line_graph(N):
    """Adjacency of the path 0 - 1 - ... - N-1 (no self loops), shape [N, N]."""
    g = torch.zeros(N, N)
    for i in range(N - 1):
        g[i, i + 1] = g[i + 1, i] = 1
    return g
