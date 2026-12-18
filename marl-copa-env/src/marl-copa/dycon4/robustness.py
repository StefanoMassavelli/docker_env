"""Robustness / knockout table: reward change of the same trained policy under test-time stresses (S5, best_val).

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon4.robustness                                       # default tags (below)
    python3 -B -m dycon4.robustness --tags tr_A_v4 tr_A_abl_noplan --per_seed

For every seed of a tag (:func:`dycon.paths.find_run`: ``results/*/data``, ``ablations/*/*/data``, ``archive/*/data``) the change is
``reward(test) - reward(S5 best_val final evaluation)``. Tests are read from
``<tag>/robust/seed<S>_<test>/summary.json`` and, for ``K0``, also ``<tag>/knockout/seed<S>_K0/`` (v2 runs).

Tests (written by ``dycon4/scripts/chain_v4.sh`` (historical; script removed 2026-12-17) and ``scripts/chain_v2.sh``
(historical; script removed 2026-12-17)):

==============  =====================================================================
``p0.3/0.6/0.9``  fixed packet-loss probability
``eps0``          messages kept, no averaging of the plan copies (consensus off)
``nomap``         v4 only: messages and averaging kept, received maps not merged
``eps0_nomap``    v4 only: both off (only positions / carrying / c still shared)
``K0``            no messages at all
==============  =====================================================================
"""
import argparse
import json
import statistics

from dycon4.compare import find_run, seed_means

TESTS = ('p0.3', 'p0.6', 'p0.9', 'eps0', 'nomap', 'eps0_nomap', 'K0')
DEFAULT_TAGS = ('tr_A_v4', 'tr_Bego_v4', 'tr_A_abl_noplan', 'tr_Bego3', 'tr_A2', 'tr_AQMIX1')


def test_reward(d, seed, test):
    """``(method, reward)`` of one test summary of the tag folder ``d`` (None if missing)."""
    for sub in ('robust', 'knockout'):
        f = d / sub / ('seed%d_%s' % (seed, test)) / 'summary.json'
        if f.exists():
            try:
                s = json.loads(f.read_text())
                return s['method'], s['sets']['S5']['M1_reward']['mean']
            except (OSError, ValueError, KeyError):
                return None
    return None


def drops(tag, tests=TESTS):
    """``{method: {seed: {test: reward change}}}`` for every seed with a final evaluation (empty dict if none)."""
    d = find_run(tag)
    out = {}
    if d is None:
        return out
    for method, seeds in seed_means(tag).items():
        for seed, m in seeds.items():
            row = {}
            for t in tests:
                r = test_reward(d, seed, t)
                if r is not None and r[0] == method and m.get('reward') is not None:
                    row[t] = r[1] - m['reward']
            out.setdefault(method, {})[seed] = row
    return out


def mean_drop(per_seed, test):
    """``(mean change, n seeds)`` of one test (``(None, 0)`` if no seed has it)."""
    v = [row[test] for row in per_seed.values() if test in row]
    return (statistics.mean(v), len(v)) if v else (None, 0)


def table(tags, tests=TESTS, per_seed=False):
    """Lines of the table: one row per tag / method with the mean change per test (``n`` seeds in brackets)."""
    head = '%-24s' % 'run' + ''.join('%13s' % t for t in tests)
    lines = [head, '-' * len(head)]
    for tag in tags:
        by_method = drops(tag, tests)
        if not by_method:
            lines.append('%-24s  (no S5 best_val evaluation found)' % tag)
            continue
        for method, seeds in sorted(by_method.items()):
            name = tag if len(by_method) == 1 else '%s/%s' % (tag, method)
            cells = []
            for t in tests:
                m, n = mean_drop(seeds, t)
                cells.append('%13s' % ('-' if m is None else '%+.1f (%d)' % (m, n)))
            lines.append('%-24s' % name + ''.join(cells))
            if per_seed:
                for s, row in sorted(seeds.items()):
                    lines.append('%-24s' % ('  seed %d' % s) + ''.join(
                        '%13s' % ('%+.1f' % row[t] if t in row else '-') for t in tests))
    lines.append('Change of the S5 reward vs the same seed\'s final evaluation; (n) = seeds with that test.')
    return lines


def main(argv=None):
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tags', nargs='+', default=list(DEFAULT_TAGS))
    parser.add_argument('--per_seed', action='store_true', help='also one line per seed')
    args = parser.parse_args(argv)
    print('\n'.join(table(args.tags, per_seed=args.per_seed)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
