"""Aggregate final evaluations over seeds, for every method that has finished, evaluated runs.

Usage (inside the container, from the project root)::

    python3 -B -m dycon.aggregate_final_eval [--set S5] [--ckpt best] [--mode A] [--tags T_run1 T_run3]

For every launch and method (one row per ``<results root>/<TAG>`` and method; the observation mode is
shown) it takes, per seed run, the newest
``evals/<set>_<ckpt>_*/eval.json`` (only runs with ``completed.json``, i.e. finished
training), and reports for each metric of :mod:`dycon.eval_metrics` the mean +/- std
(ddof 1) over seeds of the per-seed means. Writes
``<results root>/aggregate_final_eval_<set>_<ckpt>.json`` and ``.csv`` and prints a table.
"""
import argparse
import csv
import json
from pathlib import Path

from dycon.eval_metrics import LABELS, METRICS, over_seeds
from dycon.final_eval import RESULTS, set_name


def collect(results=RESULTS, set_='S5', ckpt='best', tags=None, mode=None):
    """Newest matching ``eval.json`` per finished seed run.

    Returns:
        ``{(tag, method, obs_mode): [eval dict, ...]}``.
    """
    groups = {}
    for ev in sorted(Path(results).glob('*/*/seed*/evals/%s_%s_*/eval.json' % (set_, ckpt))):
        run = ev.parents[2]
        if tags and run.parents[1].name not in tags:
            continue
        if not (run / 'completed.json').exists():
            continue
        try:
            data = json.loads(ev.read_text())
        except (OSError, ValueError):
            continue
        if mode and data.get('obs_mode') != mode:
            continue
        key = (run.parents[1].name, data['method'], data.get('obs_mode', 'A'))
        newest = groups.setdefault(key, {})
        prev = newest.get(str(run))
        if prev is None or data['evaluated_utc'] > prev['evaluated_utc']:
            newest[str(run)] = data
    return {k: sorted(v.values(), key=lambda d: d['run']) for k, v in groups.items()}


def aggregate(groups):
    """Rows ``tag, method, obs_mode, n_seeds, runs, <metric>_mean, <metric>_std``."""
    rows = []
    for (tag, method, mode), evals in sorted(groups.items()):
        row = dict(tag=tag, method=method, obs_mode=mode, n_seeds=len(evals), runs=' '.join(e['run'] for e in evals))
        for m in METRICS:
            o = over_seeds([e['metrics'][m]['mean'] for e in evals
                            if e['metrics'].get(m, {}).get('mean') is not None])
            row[m + '_mean'], row[m + '_std'] = o['mean'], o['std']
        rows.append(row)
    return rows


def main(argv=None):
    """CLI entry point."""
    from dycon.commands import epilog
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=epilog())
    parser.add_argument('--set', '--final-eval-set', dest='eval_set', default='S5')
    parser.add_argument('--ckpt', default='best', help='best | last | stepN (as in the eval folder names)')
    parser.add_argument('--mode', choices=['A', 'B'], help='only evaluations in this observation mode')
    parser.add_argument('--tags', nargs='+', help='only these launches')
    parser.add_argument('--results', type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    set_ = set_name(args.eval_set)
    rows = aggregate(collect(args.results, set_, args.ckpt, args.tags, args.mode))
    if not rows:
        print('No finished, evaluated runs for set %s / ckpt %s. Evaluate a launch first:\n'
              '  python3 -B -m dycon.evaluate --run TAG --set %s' % (set_, args.ckpt, args.eval_set))
        return 1
    print('Final evaluation, set %s, checkpoint %s: mean +/- std over seeds of the per-seed means' % (set_, args.ckpt))
    for row in rows:
        print('\n%s / %s (mode %s), %d seed(s): %s' % (row['tag'], row['method'], row['obs_mode'], row['n_seeds'],
                                                      row['runs']))
        for m in METRICS:
            mean, std = row[m + '_mean'], row[m + '_std']
            print('  %-40s %s' % (LABELS[m], '-' if mean is None else '%10.3f +/- %.3f' % (mean, std)))
    stem = args.results / ('aggregate_final_eval_%s_%s' % (set_, args.ckpt))
    stem.with_suffix('.json').write_text(json.dumps(dict(set=set_, checkpoint=args.ckpt, rows=rows), indent=2) + '\n')
    with stem.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('\nSaved: %s.json / .csv' % stem)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
