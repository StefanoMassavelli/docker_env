"""Per-seed (paired) comparison of a v42 launch with v4 on the same seeds (user 2026-12-14: "if the performance is
similar to v4 (per-seed comparison) change v42's name to v4.2"; decision rule chosen by the user: NOT significantly
worse, two-sided paired t-test p >= 0.05 or a positive difference).

    python3 -B -m dycon42.paired --tag tr_A_v42 [--ref +v4A_std] [--seeds 1001 ... 1011] [--out FILE]

All seeds are kept (no outlier removal). Prints a table and the line ``DECISION NOT_WORSE|WORSE``.
"""
import argparse
import math
import sys

from dycon42.install import install

install()

from dycon4.compare import seed_means   # noqa: E402

SEEDS = (1001, 1003, 1005, 1007, 1009, 1011)


def rewards(tag, seeds):
    data = seed_means(tag, include_excluded=True).get('dycon', {})
    return {s: data[s]['reward'] for s in seeds if s in data and data[s].get('reward') is not None}


def paired(a, b):
    """``(mean difference, sd of the differences, t, two-sided p)`` of a - b (scipy's ttest_rel)."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else float('nan')
    from scipy import stats
    res = stats.ttest_rel(a, b)
    return m, sd, float(res.statistic), float(res.pvalue)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--ref', default='+v4A_std')
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    x, y = rewards(a.tag, a.seeds), rewards(a.ref, a.seeds)
    common = [s for s in a.seeds if s in x and s in y]
    lines = ['Paired comparison on S5, all seeds kept: %s vs %s' % (a.tag, a.ref), '',
             '%-6s %10s %10s %10s' % ('seed', a.tag[:10], a.ref[:10], 'diff')]
    for s in common:
        lines.append('%-6d %10.1f %10.1f %+10.1f' % (s, x[s], y[s], x[s] - y[s]))
    if len(common) < 3:
        lines.append('too few common seeds (%d): no decision' % len(common))
        decision = 'NONE'
    else:
        A, B = [x[s] for s in common], [y[s] for s in common]
        m, sd, t, p = paired(A, B)
        lines += ['', 'mean %s %.1f, %s %.1f; paired difference %+.1f (sd %.1f, t = %.2f, p = %.3f, n = %d)'
                  % (a.tag, sum(A) / len(A), a.ref, sum(B) / len(B), m, sd, t, p, len(common))]
        decision = 'WORSE' if (m < 0 and p < a.alpha) else 'NOT_WORSE'
        lines.append('rule: WORSE only if the difference is negative and p < %.2f' % a.alpha)
    lines.append('DECISION %s' % decision)
    text = '\n'.join(lines)
    print(text)
    if a.out:
        with open(a.out, 'w') as f:
            f.write(text + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
