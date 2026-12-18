#!/usr/bin/env python3
"""Parameter counts of the v4.2 and v4.3 agents (technical report Part 4.5 and Part 4.9), written to a file.

The counts in the report were first computed by hand in the container; this script repeats the computation so that
the numbers have a source file. It builds the agents on CPU and sums ``p.numel()`` over each child module.

Usage (from src/marl-copa/, in the container, CPU only):
    CUDA_VISIBLE_DEVICES= python3 -B scripts/oneoff/count_params_20261218.py [--out docs/data/param_counts_v42_v43.txt]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dycon43.install import install   # noqa: E402
install()
from dycon.config import load   # noqa: E402
from dycon42.explicit import V42Agent   # noqa: E402
from dycon42.tests.common import DIMS   # noqa: E402
from dycon43.agent import V43Agent   # noqa: E402


def counts(agent):
    rows = [(name, sum(p.numel() for p in mod.parameters())) for name, mod in agent.named_children()]
    return rows, sum(p.numel() for p in agent.parameters())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'data' / 'param_counts_v42_v43.txt'))
    a = ap.parse_args()
    lines = ['Parameter counts (sum of p.numel()), CPU build, DIMS = %s' % DIMS]
    for label, cls, cfg in (('v4.2', V42Agent, 'dycon42/config/v42.yaml'), ('v4.3', V43Agent, 'dycon43/config/v43.yaml')):
        rows, total = counts(cls(load(ROOT / cfg, dict(device='cpu')), DIMS))
        lines.append('')
        lines.append('## %s (%s, %s)' % (label, cls.__name__, cfg))
        lines += ['%-24s %10d' % r for r in rows]
        lines.append('%-24s %10d' % ('TOTAL agent module', total))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('written to', out)


if __name__ == '__main__':
    main()
