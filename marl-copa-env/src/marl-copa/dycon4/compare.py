"""Compare final evaluations of v4 and older runs (S5, best_val): mean +/- std over seeds and Welch tests.

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon4.compare                                   # default tags (below)
    python3 -B -m dycon4.compare --tags tr_A_v4 tr_A_abl_noplan tr_AQMIX1 --ref tr_AQMIX1 --set S5

A tag is looked up in ``results_v4/`` first, then in ``results/``. For every seed the newest per-seed
``<root>/<tag>/<method>/seed<S>/evals/<set>_best_*/eval.json`` (written by ``final_eval``) is used, so seeds
merged in from another launch count too. A tag holding several methods gives one row per method. Welch's
t-test (unequal variances) compares every row with ``--ref`` (p from scipy when available, else not printed).
"""
import argparse
import json
import math
from pathlib import Path

from dycon import paths

DEFAULT_TAGS = ('tr_A_v4', 'tr_Bego_v4', 'tr_A_abl_noplan', 'tr_Bego3', 'tr_AQMIX1', 'tr_COPA1')
COLUMNS = (('reward', 'reward'), ('defenses_succeeded', 'caught'), ('defenses_failed', 'breaches'),
           ('resources_collected', 'collected'), ('deliveries', 'delivered'))


def tag_dir(tag):
    """``results_v4/<tag>`` if it exists, else ``results/<tag>`` (None if neither)."""
    for root in ('results_v4', 'results'):
        p = paths.ROOT / root / tag
        if p.is_dir():
            return p
    return None


def seed_means(tag, set_='S5'):
    """``{method: {seed: {metric: mean}}}`` from the newest per-seed evaluation of every seed of ``tag``."""
    d = tag_dir(tag)
    out = {}
    if d is None:
        return out
    files = sorted(d.glob('*/seed*/evals/%s_best_*/eval.json' % set_), key=lambda p: p.parent.name)  # oldest first
    for f in files:
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out.setdefault(r['method'], {})[int(r['seed'])] = {k: v.get('mean') for k, v in r['metrics'].items()}
    return out


def welch(a, b):
    """``(difference of means, p)`` of Welch's t-test; p is None without scipy or with < 2 values per side."""
    if len(a) < 2 or len(b) < 2:
        return (sum(a) / len(a) - sum(b) / len(b)) if a and b else None, None
    diff = sum(a) / len(a) - sum(b) / len(b)
    try:
        from scipy import stats
    except ImportError:
        return diff, None
    return diff, float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def mean_std(v):
    """``'m +/- s'`` over seeds."""
    if not v:
        return '-'
    m = sum(v) / len(v)
    s = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return '%.1f +/- %.1f' % (m, s)


def table(tags, ref, set_='S5'):
    """Lines of the comparison table (one row per tag and method)."""
    rows = []
    for t in tags:
        by_method = seed_means(t, set_)
        if not by_method:
            rows.append((t, {}))
        for method, seeds in sorted(by_method.items()):
            rows.append((t if len(by_method) == 1 else '%s/%s' % (t, method), seeds))
    ref_seeds = next((s for name, s in rows if name == ref or name.startswith(ref + '/')), {})
    ref_r = [m['reward'] for m in ref_seeds.values() if m.get('reward') is not None]
    head = '%-22s %5s' % ('run', 'seeds') + ''.join(' %18s' % name for _, name in COLUMNS) + '   vs %s' % ref
    lines = [head, '-' * len(head)]
    for name, seeds in rows:
        if not seeds:
            lines.append('%-22s %5s  (no %s best_val evaluation found)' % (name, 0, set_))
            continue
        cells = ''.join(' %18s' % mean_std([m[key] for m in seeds.values() if m.get(key) is not None])
                        for key, _ in COLUMNS)
        rew = [m['reward'] for m in seeds.values() if m.get('reward') is not None]
        vs = ''
        if seeds is not ref_seeds and ref_r:
            diff, p = welch(rew, ref_r)
            vs = '   %+.1f%s' % (diff, '' if p is None else ' (p = %.3f)' % p)
        lines.append('%-22s %5d' % (name, len(seeds)) + cells + vs)
        lines.append('%-22s %5s  per seed: %s' % ('', '', '  '.join('%d: %.1f' % (s, m['reward'])
                                                                    for s, m in sorted(seeds.items()))))
    return lines


def main(argv=None):
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tags', nargs='+', default=list(DEFAULT_TAGS))
    parser.add_argument('--ref', default='tr_AQMIX1', help='reference tag of the Welch tests (default A-QMIX)')
    parser.add_argument('--set', dest='set_', default='S5')
    args = parser.parse_args(argv)
    print('\n'.join(table(args.tags, args.ref, args.set_)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
