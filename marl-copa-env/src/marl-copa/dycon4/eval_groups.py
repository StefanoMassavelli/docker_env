"""One saved comparison = the eval dashboard's Save output + the tier list, in ``<root>/<YYYY-MM-DD>_<name>/media/``
(``--root`` default ``results/``; user, 2026-12-02; layout of 2026-12-17).

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon4.eval_groups --name 3_obs_ablation_S5 --set S5 --order input \\
        --tags tr_A_v4 tr_A_v4_obs02 tr_A_v4_obs05 tr_A_v4_obsinf [--ref tr_A_v4] [--logdir DATA_DIR]
    python3 -B -m dycon4.eval_groups --most-similar tr_AQMIX1 [--k 5]      # prints TAG/method/seedN, one per line

Runs are read from ``--logdir`` (default: the ``data/`` folder holding the first tag, :func:`dycon.paths.find_run`).
Selection: for every tag, the newest final evaluation (``evals/<set>_best_*/eval.json``) of every seed folder - the
dashboard's rule - without the seeds of ``dycon4/config/excluded_seeds.yaml`` (as the tier lists).

Writes (an existing folder is refused, nothing is overwritten):

* :func:`dycon.export.export_evals`: ``boxplot_<metric>.png``, ``table.png`` / ``.csv``, ``training_curves.png`` /
  ``.csv`` (``--order input``: boxes, rows and legend in the ``--tags`` order, e.g. growing observation radius);
* ``tier_list.txt``: :func:`dycon4.compare.table` on the same set (ranked by reward, Welch vs ``--ref``);
* ``README.txt``: runs, seeds, set, date.

``--most-similar TAG``: the ``--k`` seeds whose S5 reward is closest to the mean over all the run's seeds (keeps the
mean of the subset representative); used by ``dycon4/scripts/chain_evals.sh`` (historical; script removed 2026-12-17)
when 10 seeds at once do not fit.
"""
import argparse
import os
from datetime import datetime
from pathlib import Path

from dycon import paths


def select(logdir, tags, set_, seeds=None):
    """Eval ids (newest per seed folder, best checkpoint, excluded seeds left out) of ``tags`` on ``set_``."""
    from dycon.eval_dashboard import find_evals
    from dycon4.compare import excluded
    skip = {t: set(excluded(t)) for t in tags}
    seen, ids = set(), []
    for e in find_evals(logdir):                        # newest first
        if e['tag'] not in skip or e['set'] != set_ or e['checkpoint'] != 'best':
            continue
        if e['seed'] is not None and (int(e['seed']) in skip[e['tag']] or (seeds and int(e['seed']) not in seeds)):
            continue
        key = e['id'].split('/evals/')[0]               # the seed folder
        if key in seen:
            continue
        seen.add(key)
        ids.append(e['id'])
    return ids


def most_similar(tag, k=5, set_='S5'):
    """``[(method, seed), ...]``: the ``k`` seeds whose ``set_`` reward is closest to the mean over all seeds."""
    from dycon4.compare import seed_means
    rows = [(m, s, v['reward']) for m, seeds in seed_means(tag, set_).items() for s, v in seeds.items()
            if v.get('reward') is not None]
    if not rows:
        return []
    mean = sum(r for _, _, r in rows) / len(rows)
    rows.sort(key=lambda x: (abs(x[2] - mean), x[1]))
    return sorted((m, s) for m, s, _ in rows[:k])


def owned_root(root):
    """Create ``root`` if needed, owned like the project root (the chain runs as root)."""
    root = Path(root)
    if not root.exists():
        root.mkdir(parents=True)
        try:
            st = paths.ROOT.stat()
            os.chown(root, st.st_uid, st.st_gid)
        except OSError:
            pass
    return root


def save(name, set_, tags, ref, logdir, root, order='alpha', seeds=None):
    """Write one comparison folder; returns its path (SystemExit on a refused name or no evaluation)."""
    from dycon.eval_dashboard import give_to_owner, save_folder
    from dycon.export import export_evals
    from dycon4.compare import table
    out, error = save_folder(name, owned_root(root))
    if error:
        raise SystemExit('%s: %s' % (Path(root) / name, error))
    ids = select(logdir, tags, set_, seeds)
    if not ids:
        raise SystemExit('no %s evaluation of %s under %s' % (set_, ', '.join(tags), logdir))
    found = sorted({i.split('/')[0] for i in ids})
    export_evals(logdir, ids, 'boxrun', out, order=list(tags) if order == 'input' else None)
    (out / 'tier_list.txt').write_text('### %s, set %s (tier list: best mean reward first; Welch vs %s)\n%s\n'
                                       % (name, set_, ref, '\n'.join(table(tags, ref, set_, 'reward', seeds))))
    (out / 'README.txt').write_text('\n'.join([
        'Comparison %s, set %s, written %s by dycon4.eval_groups' % (name, set_, datetime.now().isoformat(timespec='seconds')),
        'runs (box / legend order: %s): %s' % ('as listed' if order == 'input' else 'alphabetical', ', '.join(tags)),
        'runs without an evaluation on this set: %s' % (', '.join(t for t in tags if t not in found) or 'none'),
        'evaluations used (newest per seed folder, best checkpoint, excluded seeds left out):'] +
        ['  ' + i for i in ids]) + '\n')
    give_to_owner(out.parent)
    return out


def main(argv=None):
    """Save one comparison, or print the most similar seeds of a run."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', help='folder name (letters, digits, . _ -), created under --root')
    parser.add_argument('--set', dest='set_', default='S5', help='evaluation set (S5, S4, S3, S5_inv3, ...)')
    parser.add_argument('--tags', nargs='+')
    parser.add_argument('--ref', default='tr_A_v4', help='reference of the Welch tests in tier_list.txt')
    parser.add_argument('--order', choices=('alpha', 'input'), default='alpha',
                        help='box / row / legend order: alpha (as the dashboard Save) or input (the --tags order)')
    parser.add_argument('--seeds', nargs='+', type=int, help='only these seeds')
    parser.add_argument('--logdir', help='folder holding the run folders (default: the one holding the first tag)')
    parser.add_argument('--root', default='results', help='parent folder (default results/)')
    parser.add_argument('--most-similar', dest='most_similar', metavar='TAG',
                        help='print the --k seeds of TAG whose S5 reward is closest to its mean, as TAG/method/seedN')
    parser.add_argument('--k', type=int, default=5)
    args = parser.parse_args(argv)
    if args.most_similar:
        for m, s in most_similar(args.most_similar, args.k):
            print('%s/%s/seed%d' % (args.most_similar, m, s))
        return 0
    if not args.name or not args.tags:
        parser.error('--name and --tags are required')
    run = paths.find_run(args.tags[0])
    if not args.logdir and run is None:
        parser.error('%s not found under results/, ablations/, archive/: give --logdir' % args.tags[0])
    logdir = paths.ROOT / args.logdir if args.logdir else run.parent
    root = Path(args.root) if Path(args.root).is_absolute() else paths.ROOT / args.root
    out = save(args.name, args.set_, args.tags, args.ref, logdir, root, args.order,
               set(args.seeds) if args.seeds else None)
    print('saved %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
