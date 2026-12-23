"""Coefficient grid search for DyCon (brief, "Loss").

12 combinations ``lambda_a in {0.001, 0.01, 0.1} x lambda_m in {1e-4, 1e-3} x
lambda_c in {0.001, 0.01}``, 1 seed, 1M steps each, selected on Val (best Val
M1 of each run). The grid and the run length come from ``loss.grid`` in the config.

Usage::

    python3 -B -m dycon.grid_search --tag TAG [--seed 1001] [--parallel 4] [--gpus 0]
        [--dry_run] [any extra dycon.train flags, e.g. --obs_mode B]

``--tag`` is required: runs go to ``results/<TAG>/grid/<combo>/``, logs to
``results/<TAG>/logs/``; an existing ``results/<TAG>`` is refused.

Each combination is one ``python -m dycon.train`` process; up to ``--parallel``
of them share the GPU(s) at the same time (:mod:`dycon.jobs`). The ranking is
written to ``results/<TAG>/grid/ranking.csv`` (best first).
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

from dycon import paths
from dycon.config import check_tag, load, results_dir
from dycon.jobs import Job, run_jobs


def main(argv=None):
    """Run (or list) the grid and write the ranking; returns 0 if every run completed."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tag', required=True, help='results folder name: <results root>/<TAG>/ (must not exist yet)')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--parallel', type=int, default=1)
    parser.add_argument('--gpus', nargs='+', default=['0'])
    parser.add_argument('--refresh', type=float, default=2.0, help='seconds between redraws of the progress bars')
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--no_mps', action='store_true', help='do not use NVIDIA MPS for the concurrent runs')
    args, extra = parser.parse_known_args(argv)
    cfg = load()
    tag = check_tag(args.tag)
    root = results_dir(tag)
    grid_dir = root / 'grid'
    seed = args.seed if args.seed is not None else cfg.seeds[0]
    grid = cfg.loss.grid
    jobs, meta = [], {}
    for la, lm, lc in itertools.product(grid.lambda_a, grid.lambda_m, grid.lambda_c):
        name = 'la%g_lm%g_lc%g' % (la, lm, lc)
        out = grid_dir / name
        cmd = [sys.executable, '-B', '-u', '-m', 'dycon.train', '--method', 'dycon', '--seed', str(seed),
               '--lambda_a', str(la), '--lambda_m', str(lm), '--lambda_c', str(lc),
               '--total_steps', str(grid.total_steps), '--tag', tag, '--output', str(out)] + extra
        jobs.append(Job(name=name, cmd=cmd, out=out, log=root / 'logs' / (name + '.log'), total_steps=grid.total_steps))
        meta[name] = dict(lambda_a=la, lambda_m=lm, lambda_c=lc)
    print('%d combinations, %d steps each, seed %d, parallel %d' % (len(jobs), grid.total_steps, seed, args.parallel))
    if args.dry_run:
        for j in jobs:
            print(' '.join(j.cmd))
        return 0
    if root.exists():
        print('ERROR: %s already exists. Every launch needs a NEW --tag.' % root, file=sys.stderr)
        return 2
    grid_dir.mkdir(parents=True)
    code = run_jobs(jobs, args.parallel, args.gpus, args.refresh, root / 'launch.json', cwd=str(paths.ROOT),
                    mps=not args.no_mps and args.parallel > 1, tag=tag)
    rows = []
    for j in jobs:
        best = Path(j.out) / 'best_val.json'
        score = json.loads(best.read_text())['score'] if best.exists() else float('nan')
        rows.append(dict(name=j.name, **meta[j.name], val_M1=score))
    rows.sort(key=lambda r: -r['val_M1'] if r['val_M1'] == r['val_M1'] else float('inf'))
    with (grid_dir / 'ranking.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('best:', rows[0])
    return code


if __name__ == '__main__':
    raise SystemExit(main())
