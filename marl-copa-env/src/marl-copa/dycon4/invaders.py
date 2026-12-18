"""Several invaders at once: tier lists of trained policies on S5 (1 invader), S5_inv2 and S5_inv3 (user, 2026-11-30).

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon4.invaders                                   # default tags (below)
    python3 -B -m dycon4.invaders --tags tr_A_v4 tr_COPA2 --seeds 1001 1005 1007

Per tag (:func:`dycon.paths.find_run`: ``results/*/data``, ``ablations/*/*/data``, ``archive/*/data``) and invader count, mean +/- std over seeds of the reward, invaders
caught, breaches and the defence success rate caught / (caught + breaches). One invader = the S5 best_val final
evaluation (``evals/S5_best_*/eval.json``); 2 and 3 invaders = ``<tag>/robust/seed<S>_inv2|inv3/summary.json``
(written by ``dycon4/scripts/chain_mem.sh`` (historical; script removed 2026-12-17)). Rows of each block are a tier list
(best reward first); the last
column is the change of the reward vs the same tag with one invader. Seeds in ``dycon4/config/excluded_seeds.yaml``
are left out.
"""
import argparse
import json
import math

from dycon4.compare import excluded, find_run, seed_means

DEFAULT_TAGS = ('tr_A_v4', 'tr_COPA2', 'tr_AQMIX2', 'tr_AQF2', 'tr_A_v4_gru5', 'tr_A_v4_mapS', 'tr_A_v4_gru5_mapS',
                'tr_A_v4_frz5')
COUNTS = (1, 2, 3)


def per_seed(tag, n_inv, seeds=None):
    """``{seed: {reward, caught, breaches}}`` of one tag with ``n_inv`` invaders (empty if not evaluated)."""
    out = {}
    if n_inv == 1:
        for method, rows in seed_means(tag).items():
            for s, m in rows.items():
                out[s] = dict(reward=m.get('reward'), caught=m.get('defenses_succeeded'), breaches=m.get('defenses_failed'))
    else:
        d = find_run(tag)
        skip = set(excluded(tag))
        for f in sorted(d.glob('robust/seed*_inv%d/summary.json' % n_inv)) if d else []:
            try:
                s = json.loads(f.read_text())
                v = s['sets']['S5_inv%d' % n_inv]
                seed = int(s['seed'])
            except (OSError, ValueError, KeyError):
                continue
            if seed not in skip:
                out[seed] = dict(reward=v['M1_reward']['mean'], caught=v['M2_caught']['mean'],
                                 breaches=v['M2_breaches']['mean'])
    if seeds:
        out = {s: v for s, v in out.items() if s in seeds}
    return out


def stats(values):
    """``(mean, std)`` over seeds (std 0 for one value; None for none)."""
    v = [x for x in values if x is not None]
    if not v:
        return None, None
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0)


def report(tags, seeds=None):
    """Lines of the three tier lists."""
    lines = ['=== Trained policies vs the number of simultaneous invaders (S5 teams; best_val)'
             + ('' if not seeds else '  [seeds %s]' % ' '.join(map(str, seeds)))]
    base = {t: stats([v['reward'] for v in per_seed(t, 1, seeds).values()])[0] for t in tags}
    for n in COUNTS:
        rows = []
        for t in tags:
            ps = per_seed(t, n, seeds)
            if not ps:
                continue
            r, rs = stats([v['reward'] for v in ps.values()])
            c, cs = stats([v['caught'] for v in ps.values()])
            b, bs = stats([v['breaches'] for v in ps.values()])
            rate = c / (c + b) if c is not None and b is not None and (c + b) > 0 else None
            rows.append((r, t, len(ps), rs, c, cs, b, bs, rate))
        lines += ['', '--- %d invader%s%s' % (n, '' if n == 1 else 's', ' (S5)' if n == 1 else ' (S5_inv%d)' % n),
                  '%4s %-20s %5s %16s %14s %14s %8s %12s' % ('rank', 'run', 'seeds', 'reward', 'caught', 'breaches',
                                                             'success', 'vs 1 inv.')]
        for k, (r, t, ns, rs, c, cs, b, bs, rate) in enumerate(sorted(rows, key=lambda x: -x[0])):
            d = '' if n == 1 or base.get(t) is None else '%+.1f' % (r - base[t])
            lines.append('%4d %-20s %5d %16s %14s %14s %8s %12s' % (
                k + 1, t, ns, '%.1f +/- %.1f' % (r, rs), '%.2f +/- %.2f' % (c, cs), '%.2f +/- %.2f' % (b, bs),
                '-' if rate is None else '%.0f %%' % (100 * rate), d))
        if not rows:
            lines.append('     (nothing evaluated yet)')
    return lines


def main(argv=None):
    """Print the report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tags', nargs='+', default=list(DEFAULT_TAGS))
    parser.add_argument('--seeds', nargs='+', type=int, help='only these seeds (e.g. 1001 1005 1007)')
    args = parser.parse_args(argv)
    print('\n'.join(report(args.tags, set(args.seeds) if args.seeds else None)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
