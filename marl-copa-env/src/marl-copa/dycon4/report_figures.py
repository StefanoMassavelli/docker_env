"""Report figures: standard methods, several invaders, observation ablations, mode A vs B (user, 2026-12-04).

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon4.report_figures                       # -> results/<YYYY-MM-DD>_figures/media/
    python3 -B -m dycon4.report_figures --out /tmp/figs_test --only 1 5

Every file is named ``<YYYYMMDD>_<name>.png`` (+ ``.pdf``), the date the figure is made. An existing output folder is
refused (nothing is overwritten); the files are owned by the owner of the parent folder. Runs are read from
``--logdir`` (default: the ``data/`` folder holding ``tr_A_v4``, :func:`dycon.paths.find_run`).

Data: the newest best_val final evaluation of every seed folder (``evals/<set>_best_*/eval.json``, the dashboard rule;
seeds in ``dycon4/config/excluded_seeds.yaml`` left out), all available seeds (user). A box = the episode rewards of
every seed pooled (1000 scenarios per seed); diamond = mean; x label: number of seeds and mean +- std over the
seed means (in the x label). Training curves: ``val_history.csv`` / ``best_val.json`` of each seed (:func:`dycon4.curves.seed_curves`).

Figures (``--only`` numbers):

1. ``methods_box_S5 / _S4 / _S3`` (+ ``methods_box_S5_S4_S3``): A-QMIX, A-QMIX-full, COPA, DyCon v4 mode A;
2. ``methods_training_curves``: Val reward vs environment steps of the 4 methods (mean +- std, circle = mean best);
3. ``methods_tasks_S5`` (+ ``.csv``): task table on S5 (tier list by reward), mean +- std over seeds;
4. ``methods_box_S5_inv2 / _inv3``: the 4 methods with 2 and 3 simultaneous invaders;
5. ``obsA_box_S5``: mode-A observation radius with the trend curve (mean +- std over seed means per radius);
6. ``obsB_angle_box_S5``: mode-B cone aperture at equal area (1.327 m^2);
7. ``obsB_range_box_S5``: mode-B cone length at 120 deg;
8. ``modes_box_S5``: mode A / mode B, standard and best;
9. ``modes_box_S5_inv3``: mode A standard and best with 3 invaders (mode B: not supported yet).

Colours: the dataviz skill's reference categorical palette in its fixed order, one hue per entity in every figure
(DyCon v4 mode A blue, COPA orange, A-QMIX aqua, A-QMIX-full yellow, DyCon v4 mode B violet).
"""
import argparse
import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from dycon import paths

TEXT, TEXT2, GRID = '#191919', '#666666', '#e5e5e5'
COLOUR = dict(v4='#257de0', copa='#f47230', aqmix='#00b894', aqf='#f2a600', modeB='#6a4ce2')
METHODS = (('tr_AQMIX1', 'A-QMIX', 'aqmix'), ('tr_AQF2', 'A-QMIX-full', 'aqf'), ('tr_COPA2', 'COPA', 'copa'),
           ('tr_A_v4', 'DyCon v4 (mode A)', 'v4'))
TABLE = (('reward', 'Reward\n(M1)', 1), ('defenses_succeeded', 'Invaders\ncaught', 2), ('defenses_failed', 'Breaches', 2),
         ('defense_success_rate', 'Defence\nsuccess', 2), ('resources_collected', 'Resources\ncollected', 1),
         ('deliveries', 'Deliveries', 1))
SET_TITLE = dict(S5='S5 (5 agents, 1 invader)', S4='S4 (4 agents)', S3='S3 (3 agents)',
                 S5_inv2='S5 with 2 simultaneous invaders', S5_inv3='S5 with 3 simultaneous invaders')


# ----------------------------------------------------------------------------------------------------------- data
def load(logdir, tag, set_):
    """``dict(seeds, rewards, means)`` of one run on one set: pooled episode rewards and per-seed metric means."""
    from dycon.eval_dashboard import episode_values, find_evals
    from dycon4.eval_groups import select
    ids = set(select(logdir, [tag], set_))
    seeds, rewards, means = [], [], {m: [] for m, _, _ in TABLE}
    for e in sorted((e for e in find_evals(logdir) if e['id'] in ids), key=lambda e: e['seed'] or 0):
        vals = (episode_values(logdir, e['id']) or {}).get('reward') or []
        seeds.append(e['seed'])
        rewards += [v for v in vals if v is not None and math.isfinite(v)]
        for m in means:
            means[m].append(e['metrics'][m]['mean'])
    return dict(seeds=seeds, rewards=rewards, means=means)


def mean_std(v):
    """Mean and sample std (0 for one value) of the non-None values, or (None, None)."""
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


# ----------------------------------------------------------------------------------------------------- plotting
def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT,
                         'ytick.color': TEXT2, 'axes.titlecolor': TEXT, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})
    return plt


def boxes(ax, groups, positions=None, show_stats=True, sep=' · '):
    """Draw one box per group ``dict(label, colour, data, alpha?)``; returns the positions."""
    pos = list(positions or range(1, len(groups) + 1))
    data = [g['data']['rewards'] or [float('nan')] for g in groups]
    bp = ax.boxplot(data, positions=pos, widths=0.55, whis=1.5, showmeans=True, patch_artist=True,
                    medianprops=dict(color=TEXT, lw=1.6),
                    meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor=TEXT, markersize=6),
                    flierprops=dict(marker='o', markersize=2.5, alpha=0.35, markeredgecolor=TEXT2),
                    whiskerprops=dict(color=TEXT2, lw=1), capprops=dict(color=TEXT2, lw=1))
    for patch, g in zip(bp['boxes'], groups):
        patch.set_facecolor(g['colour'])
        patch.set_alpha(g.get('alpha', 0.45))
        patch.set_edgecolor(g['colour'])
        patch.set_linewidth(1.5)
    labels = []
    for g in groups:
        m, s = mean_std(g['data']['means']['reward'])
        n = len(g['data']['seeds'])
        stats = 'no data' if m is None else 'n = %d%s%.1f ± %.1f' % (n, sep, m, s)
        labels.append('%s\n%s' % (g['label'], stats) if show_stats else g['label'])
    ax.set_xticks(pos, labels)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    return pos


def save(fig, out, name, files):
    """``<out>/<date>_<name>.png`` (200 dpi) + ``.pdf``."""
    stem = '%s_%s' % (out.date, name)
    fig.savefig(out / (stem + '.png'), dpi=200, bbox_inches='tight')
    fig.savefig(out / (stem + '.pdf'), bbox_inches='tight')
    files.append(stem + '.png')
    return stem


class Out(type(Path())):  # PosixPath subclass
    """The output folder, carrying the date prefix of the file names."""
    date = datetime.now().strftime('%Y%m%d')


def method_groups(logdir, set_):
    return [dict(label=lbl, colour=COLOUR[c], data=load(logdir, tag, set_)) for tag, lbl, c in METHODS]


def fig_methods_box(logdir, out, files, plt, readme):
    """1. The 4 methods on S5, S4, S3 (one file each + a 3-panel overview)."""
    sets = ('S5', 'S4', 'S3')
    data = {s: method_groups(logdir, s) for s in sets}
    for s in sets:
        fig, ax = plt.subplots(figsize=(8.4, 4.8))
        boxes(ax, data[s])
        ax.set_ylabel('episode reward (M1)')
        ax.set_title('Final evaluation on %s: episode rewards, all seeds pooled' % SET_TITLE[s], loc='left', fontsize=10)
        save(fig, out, 'methods_box_%s' % s, files)
        plt.close(fig)
        readme.append((files[-1], '4 methods on %s; seeds %s' % (s, seeds_text(data[s]))))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, s in zip(axes, sets):
        boxes(ax, data[s], sep='\n')                     # narrow panels: n and mean on separate lines
        ax.set_title(SET_TITLE[s], loc='left', fontsize=10)
        ax.tick_params(axis='x', labelsize=7.5)
    axes[0].set_ylabel('episode reward (M1)')
    fig.suptitle('Final evaluation by team size (episode rewards, all seeds pooled)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, out, 'methods_box_S5_S4_S3', files)
    plt.close(fig)
    readme.append((files[-1], 'the three team sizes side by side (same y axis)'))


def seeds_text(groups):
    return '; '.join('%s %d' % (g['label'], len(g['data']['seeds'])) for g in groups)


def fig_training(logdir, out, files, plt, readme):
    """2. Val reward during training of the 4 methods (mean +- std over seeds, circle = mean best policy)."""
    from dycon4.curves import seed_curves
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    rows = []
    for tag, lbl, c in METHODS:
        curves = list(seed_curves(tag).values())
        if not curves:
            continue
        n = min(len(cv[0]) for cv in curves)
        x = np.array(curves[0][0][:n]) / 1e6
        v = np.array([cv[1][:n] for cv in curves])
        m = v.mean(0)
        s = v.std(0, ddof=1) if len(curves) > 1 else np.zeros_like(m)
        ax.fill_between(x, m - s, m + s, color=COLOUR[c], alpha=0.15, lw=0)
        ax.plot(x, m, color=COLOUR[c], lw=2, label='%s (%d seeds)' % (lbl, len(curves)))
        bx, by = np.mean([cv[2] for cv in curves]) / 1e6, np.mean([cv[3] for cv in curves])
        ax.plot([bx], [by], 'o', ms=9, color=COLOUR[c], mec='white', mew=2, zorder=5)
        rows.append('%s %d seeds, mean best %.1f at %.2fM' % (lbl, len(curves), by, bx))
    ax.plot([], [], 'o', ms=8, color=TEXT2, mec='white', mew=2, label='mean best policy (best_val)')
    ax.set_xlabel('environment steps (millions)')
    ax.set_ylabel('Val reward (greedy, Val scenarios)')
    ax.set_title('Training: Val reward, mean ± std over seeds', loc='left', fontsize=10)
    ax.grid(color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    save(fig, out, 'methods_training_curves', files)
    plt.close(fig)
    readme.append((files[-1], '; '.join(rows)))


def fig_table(logdir, out, files, plt, readme):
    """3. Task comparison table on S5 (tier list by mean reward; mean +- std over seed means) + CSV."""
    data = [(lbl, load(logdir, tag, 'S5')) for tag, lbl, _ in METHODS]
    data.sort(key=lambda d: -(mean_std(d[1]['means']['reward'])[0] or -1e9))
    header = ['Rank', 'Method', 'Seeds'] + [h for _, h, _ in TABLE]
    cells, raw = [], []
    for k, (lbl, d) in enumerate(data, 1):
        row, rrow = [str(k), lbl, str(len(d['seeds']))], [k, lbl, len(d['seeds'])]
        for m, _, dec in TABLE:
            mu, sd = mean_std(d['means'][m])
            if m == 'defense_success_rate' and mu is not None:
                row.append('%.0f ± %.0f %%' % (100 * mu, 100 * sd))
            else:
                row.append('-' if mu is None else '%.*f ± %.*f' % (dec, mu, dec, sd))
            rrow += [mu, sd]
        cells.append(row)
        raw.append(rrow)
    stem = '%s_methods_tasks_S5' % out.date
    with (out / (stem + '.csv')).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'method', 'seeds'] + ['%s_%s' % (m, k) for m, _, _ in TABLE for k in ('mean', 'std')])  # noqa
        w.writerows(raw)
    fig, ax = plt.subplots(figsize=(11.5, 0.45 * len(cells) + 0.9))
    ax.axis('off')
    tab = ax.table(cellText=cells, colLabels=header, loc='center', cellLoc='center',
                   colWidths=[0.05, 0.19, 0.06] + [0.7 / len(TABLE)] * len(TABLE))
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 2.0)
    for (r, cidx), cell in tab.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.get_text().set_color(TEXT)                 # text wears the text ink, never the series colour
        if r == 0:
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#f5f5f5')
            cell.set_height(cell.get_height() * 1.6)          # two-line headers
        elif cidx == 1:
            cell.set_text_props(weight='bold')
    ax.set_title('Task comparison on S5 (5 agents, 1 invader): mean ± std over seeds; ranked by reward',
                 loc='left', fontsize=10)
    fig.savefig(out / (stem + '.png'), dpi=200, bbox_inches='tight')
    fig.savefig(out / (stem + '.pdf'), bbox_inches='tight')
    plt.close(fig)
    files += [stem + '.png', stem + '.csv']
    readme.append((stem + '.png', 'tier list: ' + ' > '.join(c[1] for c in cells) + ' (values also in the .csv)'))


def fig_invaders(logdir, out, files, plt, readme):
    """4. The 4 methods with 2 and 3 simultaneous invaders."""
    for s in ('S5_inv2', 'S5_inv3'):
        groups = method_groups(logdir, s)
        fig, ax = plt.subplots(figsize=(8.4, 4.8))
        boxes(ax, groups)
        ax.set_ylabel('episode reward (M1)')
        ax.set_title('Final evaluation on %s: episode rewards, all seeds pooled' % SET_TITLE[s], loc='left', fontsize=10)
        save(fig, out, 'methods_box_%s' % s, files)
        plt.close(fig)
        readme.append((files[-1], '4 methods on %s; seeds %s' % (s, seeds_text(groups))))


OBS_A = (('tr_A_v4', '0.1 L\n0.65 m\n(standard)'), ('tr_A_v4_obs02', '0.2 L\n1.30 m'), ('tr_A_v4_obs05', '0.5 L\n3.25 m'),
         ('tr_A_v4_obsinf', 'full view\n(no mask)'))
OBS_B_ANGLE = (('tr_Bego_v4_c30', '30°\n2.25 m'), ('tr_Bego_v4_c60', '60°\n1.59 m'), ('tr_Bego_v4_c90', '90°\n1.30 m'),
               ('tr_Bego_v4', '120°\n1.13 m\n(standard)'))
OBS_B_RANGE = (('tr_Bego_v4', '1.13 m\n(standard)'), ('tr_Bego_v4_c120r2', '2.0 m'), ('tr_Bego_v4_c120r325', '3.25 m'))


def fig_obs_a(logdir, out, files, plt, readme):
    """5. Mode-A radius: boxes + the trend curve (mean +- std over seed means), peak marked."""
    groups = [dict(label=lbl, colour=COLOUR['v4'], data=load(logdir, tag, 'S5')) for tag, lbl in OBS_A]
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    pos = boxes(ax, groups)
    ms = [mean_std(g['data']['means']['reward']) for g in groups]
    ok = [(p, m, s) for p, (m, s) in zip(pos, ms) if m is not None]
    if ok:
        x, m, s = (np.array(v) for v in zip(*ok))
        ax.fill_between(x, m - s, m + s, color=TEXT2, alpha=0.12, lw=0, zorder=1)
        ax.plot(x, m, '-o', color=TEXT, lw=2, ms=8, mec='white', mew=2, zorder=6, label='trend: mean over seeds ± std')
        k = int(np.argmax(m))
        ax.annotate('best: %s (%.1f)' % (groups[k]['label'].split('\n')[0], m[k]), (x[k], m[k]),
                    xytext=(0, 26), textcoords='offset points', ha='center', fontsize=8.5, color=TEXT,
                    arrowprops=dict(arrowstyle='-', color=TEXT2, lw=0.8))
        ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.set_xlabel('observation radius (growing →)')
    ax.set_ylabel('episode reward (M1)')
    ax.set_title('DyCon v4 mode A: observation radius on S5 (all seeds pooled)', loc='left', fontsize=10)
    save(fig, out, 'obsA_box_S5', files)
    plt.close(fig)
    readme.append((files[-1], 'mode-A radius; trend = mean of seed means: ' +
                   ', '.join('%s %.1f' % (g['label'].split('\n')[0], m) for g, (m, _) in zip(groups, ms) if m is not None)))


def fig_obs_b(logdir, out, files, plt, readme):
    """6-7. Mode-B cone: aperture at equal area, and length at 120 deg."""
    for name, spec, title, xlab in (
            ('obsB_angle_box_S5', OBS_B_ANGLE, 'DyCon v4 mode B: cone aperture at equal area (1.327 m²), S5',
             'cone aperture / length (same area)'),
            ('obsB_range_box_S5', OBS_B_RANGE, 'DyCon v4 mode B: cone length at 120°, S5', 'cone length (120°)')):
        groups = [dict(label=lbl, colour=COLOUR['modeB'], data=load(logdir, tag, 'S5')) for tag, lbl in spec]
        fig, ax = plt.subplots(figsize=(2.0 * len(groups) + 2.4, 4.8))
        boxes(ax, groups)
        ax.set_xlabel(xlab)
        ax.set_ylabel('episode reward (M1)')
        ax.set_title(title, loc='left', fontsize=10)
        save(fig, out, name, files)
        plt.close(fig)
        readme.append((files[-1], '; '.join('%s: %d seeds, %.1f' % (g['label'].split('\n')[0], len(g['data']['seeds']),
                                                                      mean_std(g['data']['means']['reward'])[0] or 0)
                                            for g in groups)))


def fig_modes(logdir, out, files, plt, readme):
    """8-9. Mode A vs mode B, standard and best (S5); mode A standard and best with 3 invaders."""
    spec = (('tr_A_v4', 'Mode A\nstandard\n0.1 L', 'v4', 0.25), ('tr_A_v4_obs02', 'Mode A\nbest\n0.2 L', 'v4', 0.6),
            ('tr_Bego_v4', 'Mode B\nstandard\n120° / 1.13 m', 'modeB', 0.25),
            ('tr_Bego_v4_c120r325', 'Mode B\nbest\n120° / 3.25 m', 'modeB', 0.6))
    for name, set_, rows, title in (
            ('modes_box_S5', 'S5', spec, 'DyCon v4: mode A vs mode B, standard and best observation, S5'),
            ('modes_box_S5_inv3', 'S5_inv3', spec[:2],
             'DyCon v4 mode A with 3 simultaneous invaders (mode B: not supported yet)')):
        groups = [dict(label=lbl, colour=COLOUR[c], alpha=a, data=load(logdir, tag, set_)) for tag, lbl, c, a in rows]
        fig, ax = plt.subplots(figsize=(2.0 * len(groups) + 2.6, 4.8))
        boxes(ax, groups)
        ax.set_ylabel('episode reward (M1)')
        ax.set_title(title, loc='left', fontsize=10)
        save(fig, out, name, files)
        plt.close(fig)
        readme.append((files[-1], '%s; seeds %s' % (SET_TITLE[set_], seeds_text(groups))))


FIGURES = {1: fig_methods_box, 2: fig_training, 3: fig_table, 4: fig_invaders, 5: fig_obs_a, 6: fig_obs_b,
           7: fig_obs_b, 8: fig_modes, 9: fig_modes}


def make(logdir, out, only=None):
    """Write the selected figures (default all) into the new folder ``out``; returns the file names."""
    from dycon.eval_dashboard import give_to_owner
    out = Out(out)
    if out.exists():
        raise SystemExit('%s exists: choose another --out (nothing is overwritten)' % out)
    out.mkdir(parents=True)
    plt = _plt()
    files, readme, done = [], [], set()
    for k in sorted(only or FIGURES):
        fn = FIGURES[k]
        if fn in done:
            continue
        done.add(fn)
        fn(Path(logdir), out, files, plt, readme)
    (out / ('%s_README.txt' % out.date)).write_text(
        'Report figures written %s by dycon4.report_figures (logdir %s).\n'
        'Boxes: final-evaluation episode rewards, all seeds pooled (1000 scenarios per seed); diamond = mean; '
        'x label of a box = n seeds and mean +- std over the seed means. Newest best_val evaluation per seed.\n\n'
        % (datetime.now().isoformat(timespec='seconds'), logdir) +
        '\n'.join('%s\n    %s' % (f, d) for f, d in readme) + '\n')
    give_to_owner(out)
    return files


def main(argv=None):
    """Write the report figures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', help='output folder (default results/<YYYY-MM-DD>_figures/media)')
    parser.add_argument('--logdir', help='folder holding the run folders (default: the one holding tr_A_v4)')
    parser.add_argument('--only', nargs='+', type=int, choices=sorted(FIGURES), help='figure numbers (default all)')
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else paths.media_dir('figures')
    out = out if out.is_absolute() else paths.ROOT / out
    run = paths.find_run(METHODS[-1][0])
    if not args.logdir and run is None:
        parser.error('%s not found under results/, ablations/, archive/: give --logdir' % METHODS[-1][0])
    logdir = paths.ROOT / args.logdir if args.logdir else run.parent
    files = make(logdir, out, args.only)
    print('written to %s:\n  %s' % (out, '\n  '.join(files)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
