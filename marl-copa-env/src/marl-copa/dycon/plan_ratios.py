"""Calibration drift of the plan losses from a run's ``metrics.csv`` (user, 2026-11-21); also mid-training.

Usage (inside the container, from the project root; or ``bash scripts/plan_ratios.sh``)::

    python3 -B -m dycon.plan_ratios --run TAG[/method/seedN] [--at 1000000 last] [--window 100000]

For every seed run of ``TAG`` (DyCon only) and every point (``last`` = the latest logged step), the means
over the ``window`` steps before the point of:

* ``<term>_frac_td``       = lambda_eff * L_term / |L_TD|        (value ratio),
* ``<term>_grad_frac_td``  = ||grad lambda_eff L_term|| / ||grad L_TD|| on the plan head (gradient ratio),

for L_div, L_cap and L_ent, plus ``q_loss``, the raw terms and ``plan_entropy_frac``. An ACTIVE term (weight
> 0 in the run's ``effective_config.yaml``) outside [``drift_min_frac``, ``drift_max_frac``] of |L_TD|
(``assumptions``, default 1-30 %) is flagged ``DRIFT``. A term that is off shows its would-be ratio at the
calibrated weight (:func:`dycon.learner.ratio_weights`). Read-only.
"""
import argparse
import csv
import math
from pathlib import Path

TERMS = ('div', 'cap', 'ent')
RAW = ('q_loss', 'div_loss', 'cap_loss', 'ent_loss', 'plan_entropy_frac')


def read_metrics(path, tags):
    """``{tag: [(step, value), ...]}`` of the wanted tags of a long-format ``metrics.csv`` (step, tag, value)."""
    out = {t: [] for t in tags}
    with open(path, newline='') as f:
        rows = csv.reader(f)
        next(rows, None)
        for row in rows:
            if len(row) == 3 and row[1] in out:
                try:
                    out[row[1]].append((int(float(row[0])), float(row[2])))
                except ValueError:
                    continue
    return out


def window_means(series, end, window):
    """Mean of every series over ``(end - window, end]`` (NaN if no point)."""
    out = {}
    for tag, pts in series.items():
        vals = [v for s, v in pts if end - window < s <= end and math.isfinite(v)]
        out[tag] = sum(vals) / len(vals) if vals else float('nan')
    return out


def active_terms(run_dir):
    """Which plan terms are on in a run (from its saved config) and its drift band."""
    from dycon.config import load_run_config, loss_weights
    cfg = load_run_config(Path(run_dir) / 'effective_config.yaml')
    a = cfg.assumptions
    return (dict(zip(TERMS, (w > 0 for w in loss_weights(cfg)))),
            float(a.get('drift_min_frac', 0.01)), float(a.get('drift_max_frac', 0.30)))


def drift_flags(means, active, lo, hi):
    """``{term: [names outside the band]}`` for the active terms ('value' / 'grad')."""
    out = {}
    for t in TERMS:
        if not active.get(t):
            continue
        bad = []
        for name, key in (('value', t + '_frac_td'), ('grad', t + '_grad_frac_td')):
            x = means.get(key, float('nan'))
            if math.isfinite(x) and not lo <= x <= hi:
                bad.append(name)
        out[t] = bad
    return out


def report(run_id, run_dir, points, window):
    """Text table of one seed run."""
    tags = RAW + tuple('%s_%s' % (t, k) for t in TERMS for k in ('frac_td', 'grad_frac_td'))
    series = read_metrics(Path(run_dir) / 'metrics.csv', tags)
    last = max((s for pts in series.values() for s, _ in pts), default=0)
    active, lo, hi = active_terms(run_dir)
    lines = ['== %s (last logged step %s; band %g-%g %% of |L_TD|)' % (run_id, '{:,}'.format(last), 100 * lo, 100 * hi)]
    for p in points:
        end = last if p == 'last' else int(p)
        if end > last:
            lines.append('  step %s: not reached yet' % '{:,}'.format(end))
            continue
        m = window_means(series, end, window)
        flags = drift_flags(m, active, lo, hi)
        lines.append('  step %s (mean over the previous %s steps): L_TD %.4f  L_div %.4g  L_cap %.4g  L_ent %.4g  H/ln m %.3f'
                     % ('{:,}'.format(end), '{:,}'.format(window), m['q_loss'], m['div_loss'], m['cap_loss'],
                        m['ent_loss'], m['plan_entropy_frac']))
        for t in TERMS:
            v, g = m[t + '_frac_td'], m[t + '_grad_frac_td']
            if t in flags:
                note = '  DRIFT (%s)' % ', '.join(flags[t]) if flags[t] else '  ok'
            else:
                note = '  (off: would-be ratio)'
            lines.append('    L_%-3s value %8.3f %%   grad %8.3f %%%s' % (t, 100 * v, 100 * g, note))
    return '\n'.join(lines)


def main(argv=None):
    """CLI entry point (see module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, help='TAG (every seed) or TAG/method/seedN')
    parser.add_argument('--at', nargs='+', default=['1000000', 'last'], help='steps (or "last"); default 1000000 last')
    parser.add_argument('--window', type=int, default=100000, help='mean over this many steps before each point')
    args = parser.parse_args(argv)
    from dycon.final_eval import RESULTS, seed_runs
    found = False
    for run_id, path in seed_runs(args.run, RESULTS):
        if not (Path(path) / 'metrics.csv').exists() or '/dycon/' not in '/%s/' % run_id:
            continue
        found = True
        print(report(run_id, path, args.at, args.window), flush=True)
    if not found:
        raise SystemExit('no DyCon run with a metrics.csv under %s' % args.run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
