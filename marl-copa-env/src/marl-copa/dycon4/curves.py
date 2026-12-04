"""Training curves (Val reward vs environment steps) of several runs across results_v4/ and results/ (user, 2026-12-01).

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon4.curves                                   # the user's important runs (below)
    python3 -B -m dycon4.curves --tags tr_A_v4 tr_COPA2 --out results_v4/exports/my_curves

Per run (``results_v4/<tag>`` first, then ``results/<tag>``): every seed's ``val_history.csv`` (greedy reward on the
Val scenarios at every checkpoint, the curve best_val is chosen on) and ``best_val.json`` (the best policy). Seeds in
``dycon4/config/excluded_seeds.yaml`` are left out. Writes:

* ``curves_mean.png``  - mean +/- std over seeds per run (legend: final S5 reward when evaluated), one colour per run;
* ``curves_seeds.png`` - one panel per run, one line per seed, a circle at each seed's best policy;
* ``curves.csv``       - run, seed, env_steps, val_reward, is_best.
"""
import argparse
import csv
import json
from datetime import datetime

import numpy as np

from dycon4.compare import excluded, seed_means, tag_dir

IMPORTANT = ('tr_A_v4', 'tr_A_v4_eps0', 'tr_A_v4_gru5_mapS', 'tr_A_v4_frz5', 'tr_AQMIX1', 'tr_AQF2', 'tr_AQ_comm',
             'tr_AQF_comm', 'tr_COPA2')
COLOURS = ('#0098FF', '#f97316', '#a78bfa', '#4ade80', '#f43f5e', '#facc15', '#2dd4bf', '#e879f9', '#94a3b8', '#fb923c')


def seed_curves(tag):
    """``{seed: (steps, val, best_step, best_score)}`` of one run (excluded seeds left out)."""
    d = tag_dir(tag)
    out = {}
    if d is None:
        return out
    skip = set(excluded(tag))
    for hist in sorted(d.glob('*/seed*/val_history.csv')):
        seed = int(hist.parent.name.replace('seed', ''))
        if seed in skip:
            continue
        steps, val = [], []
        with hist.open() as f:
            for row in csv.DictReader(f):
                try:
                    steps.append(int(float(row['env_steps'])))
                    val.append(float(row['val_M1_mean']))
                except (KeyError, TypeError, ValueError):
                    continue
        if not steps:
            continue
        try:
            best = json.loads((hist.parent / 'best_val.json').read_text())
            b = (int(best['step']), float(best['score']))
        except (OSError, ValueError, KeyError, TypeError):
            k = int(np.argmax(val))
            b = (steps[k], val[k])
        out[seed] = (steps, val) + b
    return out


def final_reward(tag):
    """Mean S5 best_val reward over seeds, or None if not evaluated."""
    r = [m['reward'] for rows in seed_means(tag).values() for m in rows.values() if m.get('reward') is not None]
    return sum(r) / len(r) if r else None


def plot(tags, out_dir):
    """Write the two figures and the CSV; returns the file names."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = {t: seed_curves(t) for t in tags}
    tags = [t for t in tags if data[t]]
    if not tags:
        raise SystemExit('no training history found for: ' + ', '.join(data))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'curves.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'seed', 'env_steps', 'val_reward', 'is_best'])
        for t in tags:
            for s, (steps, val, bs, _) in sorted(data[t].items()):
                for x, v in zip(steps, val):
                    w.writerow([t, s, x, '%.6g' % v, int(x == bs)])
    col = {t: COLOURS[k % len(COLOURS)] for k, t in enumerate(tags)}
    # 1. mean +/- std per run (seeds aligned on the common checkpoint steps)
    fig, ax = plt.subplots(figsize=(12, 6), dpi=120)
    for t in tags:
        curves = list(data[t].values())
        n = min(len(c[0]) for c in curves)
        x = np.array(curves[0][0][:n]) / 1e6
        v = np.array([c[1][:n] for c in curves])
        m, s = v.mean(0), v.std(0)
        fr = final_reward(t)
        label = '%s (%d seed%s%s)' % (t, len(curves), '' if len(curves) == 1 else 's',
                                     '' if fr is None else ', S5 %.1f' % fr)
        ax.plot(x, m, color=col[t], lw=1.8, label=label)
        ax.fill_between(x, m - s, m + s, color=col[t], alpha=0.15, lw=0)
    ax.set_xlabel('environment steps (millions)')
    ax.set_ylabel('Val reward (greedy, Val scenarios)')
    ax.set_title('Val reward during training: mean ± std over seeds', fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out_dir / 'curves_mean.png')
    plt.close(fig)
    # 2. one panel per run, one line per seed, circle = best policy
    cols = 3
    rows = int(np.ceil(len(tags) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows), dpi=110, sharex=True, sharey=True,
                             squeeze=False)
    for k, t in enumerate(tags):
        ax = axes[k // cols][k % cols]
        for s, (steps, val, bs, bv) in sorted(data[t].items()):
            ax.plot(np.array(steps) / 1e6, val, lw=1.1, alpha=0.85, label='seed %d' % s)
            ax.plot([bs / 1e6], [bv], 'o', ms=5, color=ax.lines[-1].get_color(), mec='black', mew=0.6, zorder=5)
        fr = final_reward(t)
        ax.set_title('%s%s' % (t, '' if fr is None else '  (S5 %.1f)' % fr), fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, loc='lower right')
    for k in range(len(tags), rows * cols):
        axes[k // cols][k % cols].axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('steps (M)')
    for r in axes:
        r[0].set_ylabel('Val reward')
    fig.suptitle('Val reward during training per seed (○ best policy)', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / 'curves_seeds.png')
    plt.close(fig)
    return ['curves_mean.png', 'curves_seeds.png', 'curves.csv']


def main(argv=None):
    """Write the figures."""
    from dycon import paths
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tags', nargs='+', default=list(IMPORTANT))
    parser.add_argument('--out', help='output folder (default results_v4/exports/curves_<date_time>)')
    args = parser.parse_args(argv)
    from pathlib import Path
    out = Path(args.out) if args.out else paths.ROOT / 'results_v4' / 'exports' / ('curves_' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    files = plot(args.tags, out)
    print('written to %s: %s' % (out, ', '.join(files)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
