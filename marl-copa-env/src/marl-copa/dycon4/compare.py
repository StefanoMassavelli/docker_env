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

EXCLUDE_FILE = Path(__file__).resolve().parent / 'config' / 'excluded_seeds.yaml'
DEFAULT_TAGS = ('tr_A_v4', 'tr_Bego_v4', 'tr_A_abl_noplan', 'tr_Bego3', 'tr_AQMIX1', 'tr_COPA1')
COLUMNS = (('reward', 'reward'), ('defenses_succeeded', 'caught'), ('defenses_failed', 'breaches'),
           ('resources_collected', 'collected'), ('deliveries', 'delivered'))


def tag_dir(tag):
    """``results_v4/<tag>``, else ``results_v5/<tag>`` (DyCon v5, 2026-12-09), ``results_mag1/<tag>``,
    ``results_umbra1/<tag>`` (2026-12-11), ``results_v42/<tag>`` (2026-12-12), ``results_mag2/<tag>`` (2026-12-14),
    ``results_mag3/<tag>`` (2026-12-16), else ``results/<tag>`` (None if none)."""
    for root in ('results_v4', 'results_v5', 'results_mag1', 'results_umbra1', 'results_v42', 'results_mag2', 'results_mag3', 'results'):
        p = paths.ROOT / root / tag
        if p.is_dir():
            return p
    return None


def excluded(tag):
    """``{seed: reason}`` of the seeds of ``tag`` left out of the statistics (``dycon4/config/excluded_seeds.yaml``)."""
    try:
        import yaml
        data = yaml.safe_load(EXCLUDE_FILE.read_text()) or {}
    except (OSError, ImportError, ValueError):
        return {}
    return {int(s): str(r) for s, r in (data.get(tag) or {}).items()}


def seed_means(tag, set_='S5', include_excluded=False):
    """``{method: {seed: {metric: mean}}}`` from the newest per-seed evaluation of every seed of ``tag``.

    Seeds listed in ``dycon4/config/excluded_seeds.yaml`` are left out unless ``include_excluded``.
    """
    skip = set() if include_excluded else set(excluded(tag))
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
        if int(r['seed']) in skip:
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


def mean_reward(seeds):
    """Mean S5 reward over the seeds of one row (None without values)."""
    r = [m['reward'] for m in seeds.values() if m.get('reward') is not None]
    return sum(r) / len(r) if r else None


def table(tags, ref, set_='S5', order='reward', seeds=None, all_seeds=False):
    only = set(seeds) if seeds else None          # (not 'seeds' below: the loops reuse that name for per-tag rows)
    """Lines of the comparison table (one row per tag and method).

    ``order='reward'`` (default, user 2026-11-30): a tier list, rows sorted by mean reward (best first) with their
    rank; rows without an evaluation at the end. ``order='input'``: the order of ``tags``. ``seeds``: only these seeds.
    ``all_seeds`` (2026-12-07): also the seeds listed in ``excluded_seeds.yaml`` (the untrimmed result).
    """
    rows = []
    for t in tags:
        by_method = seed_means(t, set_, include_excluded=all_seeds)
        if only:
            by_method = {m: {s: v for s, v in r.items() if s in only} for m, r in by_method.items()}
            by_method = {m: r for m, r in by_method.items() if r}
        if not by_method:
            rows.append((t, {}))
        for method, seeds in sorted(by_method.items()):
            rows.append((t if len(by_method) == 1 else '%s/%s' % (t, method), seeds))
    if order == 'reward':
        rows.sort(key=lambda r: (mean_reward(r[1]) is None, -(mean_reward(r[1]) or 0.0)))
    ref_seeds = next((s for name, s in rows if name == ref or name.startswith(ref + '/')), {})
    ref_r = [m['reward'] for m in ref_seeds.values() if m.get('reward') is not None]
    head = '%4s %-22s %5s' % ('rank', 'run', 'seeds') + ''.join(' %18s' % name for _, name in COLUMNS) + '   vs %s' % ref
    lines = [head, '-' * len(head)]
    rank = 0
    for name, seeds in rows:
        if not seeds:
            lines.append('%4s %-22s %5s  (no %s best_val evaluation found)' % ('-', name, 0, set_))
            continue
        rank += 1
        cells = ''.join(' %18s' % mean_std([m[key] for m in seeds.values() if m.get(key) is not None])
                        for key, _ in COLUMNS)
        rew = [m['reward'] for m in seeds.values() if m.get('reward') is not None]
        vs = ''
        if seeds is not ref_seeds and ref_r:
            diff, p = welch(rew, ref_r)
            vs = '   %+.1f%s' % (diff, '' if p is None else ' (p = %.3f)' % p)
        lines.append('%4s %-22s %5d' % (rank if order == 'reward' else '', name, len(seeds)) + cells + vs)
        lines.append('%4s %-22s %5s  per seed: %s' % ('', '', '', '  '.join('%d: %.1f' % (s, m['reward'])
                                                                           for s, m in sorted(seeds.items()))))
        tag = name.split('/')[0]
        for s, why in ([] if all_seeds else sorted(excluded(tag).items())):
            raw = seed_means(tag, set_, include_excluded=True)
            val = next((m[s]['reward'] for m in raw.values() if s in m and m[s].get('reward') is not None), None)
            lines.append('%4s %-22s %5s  EXCLUDED seed %d%s: %s' % ('', '', '', s, '' if val is None else ' (%.1f)' % val, why))
    return lines


def main(argv=None):
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tags', nargs='+', default=list(DEFAULT_TAGS))
    parser.add_argument('--ref', default='tr_AQMIX1', help='reference tag of the Welch tests (default A-QMIX)')
    parser.add_argument('--set', dest='set_', default='S5')
    parser.add_argument('--order', choices=('reward', 'input'), default='reward',
                        help='reward (default): tier list, best mean reward first; input: the order of --tags')
    parser.add_argument('--seeds', nargs='+', type=int, help='only these seeds (e.g. 1001 1005 1007)')
    parser.add_argument('--all-seeds', dest='all_seeds', action='store_true',
                        help='include the seeds of excluded_seeds.yaml (untrimmed result)')
    args = parser.parse_args(argv)
    print('\n'.join(table(args.tags, args.ref, args.set_, args.order, set(args.seeds) if args.seeds else None,
                           args.all_seeds)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
