"""Outlier seeds of a run: the ``k`` seeds farthest from the median S5 reward (user rule, 2026-12-02).

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon4.outliers --tags +v4A_std +COPA_std [--k 2] [--set S5]          # print only
    python3 -B -m dycon4.outliers --tags +v4A_std +COPA_std --write                      # + excluded_seeds.yaml

Rule (fixed before the 12-seed campaign): per run, the reward of every seed (all seeds, including already excluded
ones), the median, and the ``k`` seeds with the largest |reward - median| - two high, two low or one of each; ties:
the lower seed number. ``--write`` appends them to ``dycon4/config/excluded_seeds.yaml`` (never removes or rewrites an
entry; a seed already listed keeps its reason). The data stay on disk; every tier list, comparison and saved
comparison (``dycon4.compare``, ``dycon4.eval_groups``) leaves excluded seeds out.
"""
import argparse
import statistics

from dycon4.compare import EXCLUDE_FILE, seed_means

RULE = 'auto rule (user 2026-12-02): %d farthest from the median of %d seeds (median %.1f, reward %.1f)'


def rewards(tag, set_='S5'):
    """``{seed: reward}`` of every seed of ``tag`` (excluded seeds included)."""
    return {s: v['reward'] for seeds in seed_means(tag, set_, include_excluded=True).values()
            for s, v in seeds.items() if v.get('reward') is not None}


def farthest(values, k=2):
    """``(median, [seed, ...])``: the ``k`` seeds of ``{seed: reward}`` farthest from the median (ties: lower seed)."""
    if len(values) <= k:
        return None, []
    med = statistics.median(values.values())
    order = sorted(values, key=lambda s: (-abs(values[s] - med), s))
    return med, sorted(order[:k])


def append_excluded(entries, path=EXCLUDE_FILE):
    """Append ``{tag: {seed: reason}}`` to the YAML file as text (comments kept); seeds already listed are skipped.

    Returns:
        ``{tag: [seed, ...]}`` actually added.
    """
    import yaml
    text = path.read_text() if path.exists() else ''
    data = yaml.safe_load(text) or {}
    added = {}
    lines = []
    for tag, seeds in entries.items():
        have = {int(s) for s in (data.get(tag) or {})}
        new = {s: r for s, r in seeds.items() if s not in have}
        if not new:
            continue
        added[tag] = sorted(new)
        if tag in data:
            raise SystemExit('%s already has a section for %s; add %s by hand' % (path, tag, sorted(new)))
        lines.append("'%s':" % tag)
        lines += ['  %d: "%s"' % (s, r.replace('"', "'")) for s, r in sorted(new.items())]
    if lines:
        path.write_text(text.rstrip('\n') + '\n' + '\n'.join(lines) + '\n')
        yaml.safe_load(path.read_text())                     # still valid YAML
    return added


def main(argv=None):
    """Print (and with --write record) the outlier seeds of every run."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tags', nargs='+', required=True)
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--set', dest='set_', default='S5')
    parser.add_argument('--write', action='store_true', help='append the outliers to dycon4/config/excluded_seeds.yaml')
    args = parser.parse_args(argv)
    entries = {}
    for tag in args.tags:
        values = rewards(tag, args.set_)
        med, out = farthest(values, args.k)
        print('=== %s: %d seeds, median %s, removed %s' % (tag, len(values), '-' if med is None else '%.2f' % med,
                                                          ', '.join(map(str, out)) or 'none (too few seeds)'))
        for s in sorted(values):
            print('  seed %d  reward %7.2f  |r - median| %6.2f  %s' % (s, values[s], abs(values[s] - (med or 0)),
                                                                       'REMOVED' if s in out else 'kept'))
        if out:
            entries[tag] = {s: RULE % (args.k, len(values), med, values[s]) for s in out}
    if args.write:
        added = append_excluded(entries)
        print('written to %s: %s' % (EXCLUDE_FILE, added or 'nothing new'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
