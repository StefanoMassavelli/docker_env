"""Test-time plan knockouts on DyCon v4 / v5 checkpoints (user, 2026-12-10). Analysis script, not part of a package.

Usage (inside the container, from /root/marl-copa):
    python3 -B r_evals/plan_knockout_20261210/knockout_eval.py --knock tau|z|both -- <dycon.evaluate args>

Knockouts (forward pre-hooks: the weights and the state dict are untouched):
    tau   the target features tau (last 5 inputs of the Q-head) are set to 0;
    z     the plan vector z is set to uniform 1/m where it is read: the Q-head input [h; z; tau] and the GRU input
          [e; a_prev; z_prev];
    both  tau and z together.
Everything else (encoder, map, consensus, messages, decoding) runs as trained. The checkpoint's own configuration is
used; v4 runs build dycon4.agent.V4Agent and v5 runs dycon5.agent.V5Agent (dycon5.install covers both).
"""
import sys

from dycon5.install import install

install()

from dycon import evaluate as _base   # noqa: E402
from dycon4.agent import V4Agent       # noqa: E402
from dycon5.agent import V5Agent       # noqa: E402
from dycon4 import tasks               # noqa: E402


def add_hooks(agent, knock):
    """Register the knockout pre-hooks on agent.q_head and agent.rnn."""
    h, m, na = int(agent.hidden), int(agent.m), int(agent.na)
    use_z = knock in ('z', 'both')
    use_tau = knock in ('tau', 'both')

    def q_pre(module, args):
        x = args[0].clone()
        if use_z:
            x[..., h:h + m] = 1.0 / m
        if use_tau:
            x[..., h + m:h + m + tasks.TAU_DIM] = 0.0
        return (x,) + tuple(args[1:])

    def rnn_pre(module, args):
        if not use_z:
            return None
        x = args[0].clone()
        x[..., h + na:h + na + m] = 1.0 / m
        return (x,) + tuple(args[1:])

    agent.q_head.register_forward_pre_hook(q_pre)
    agent.rnn.register_forward_pre_hook(rnn_pre)


def patch(knock):
    """Every V4Agent / V5Agent built from now on gets the hooks."""
    for cls in (V4Agent, V5Agent):
        orig = cls.__init__

        def init(self, cfg, dims, _orig=orig, _cls=cls):
            _orig(self, cfg, dims)
            if type(self) is _cls:                 # V5Agent does not call V4Agent.__init__: hook exactly once
                add_hooks(self, knock)
        cls.__init__ = init


def main():
    argv = sys.argv[1:]
    if '--knock' not in argv or '--' not in argv:
        raise SystemExit(__doc__)
    knock = argv[argv.index('--knock') + 1]
    if knock not in ('tau', 'z', 'both'):
        raise SystemExit('--knock must be tau, z or both')
    patch(knock)
    return _base.main(argv[argv.index('--') + 1:])


if __name__ == '__main__':
    raise SystemExit(main())
