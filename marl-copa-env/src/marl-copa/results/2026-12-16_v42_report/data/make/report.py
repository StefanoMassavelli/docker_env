"""Box plots and tables of the v4.2 report (user, 2026-12-16).

Inside the container, from /root/marl-copa:

    PYTHONPATH=. python3 -B r_evals/v42_report_20261216/make/report.py [box tasks curves top10 abl obs02]

Data: the newest S5 best_val evaluation of every seed (1000 scenarios per seed), outliers removed as in every tier list
(``dycon4/config/excluded_seeds.yaml``: 2 of 12 seeds; 1 of 6). Box = episode rewards of all kept seeds pooled,
diamond = mean. Statistics on the seed means (Welch).
"""
import csv
import sys
from pathlib import Path

import numpy as np

from dycon import paths
from dycon4.compare import excluded, tag_dir
from dycon4.curves import seed_curves
from dycon4.final_report import box_figure, pooled, seed_evals, welch

OUT = paths.ROOT / 'r_evals' / 'v42_report_20261216'
V42 = '+v42A'
# Colours: one per method, kept the same in every figure of this folder.
C = {'+v42A': '#7b2cbf', '+v4A_std': '#257de0', '+COPA_std': '#f47230', '+AQMIX_std': '#00b894', 'tr_AQF2': '#8a6d1d'}
LABEL = {'+v42A': 'DyCon v4.2', '+v4A_std': 'DyCon v4', '+COPA_std': 'COPA', '+AQMIX_std': 'A-QMIX',
         'tr_AQF2': 'A-QMIX-full'}
BASELINES = ('+COPA_std', '+AQMIX_std', 'tr_AQF2')
TASKS = (('reward', 'Reward', 1, ''), ('defense_success_rate', 'Defence success', 100, ' %'),
         ('defenses_succeeded', 'Invaders caught', 1, ''), ('defenses_failed', 'Invaders reached home', 1, ''),
         ('resources_collected', 'Resources collected', 1, ''), ('deliveries', 'Deliveries', 1, ''))


def metric(tag, m):
    """{seed: mean of metric m over the 1000 S5 scenarios} (outliers removed)."""
    return {s: r['metrics'][m]['mean'] for s, r in seed_evals(tag).items() if r['metrics'].get(m, {}).get('mean') is not None}


def grp(tag, label=None, colour=None):
    r = metric(tag, 'reward')
    v = list(r.values())
    return dict(tag=tag, label=label or LABEL.get(tag, tag), colour=colour or C.get(tag, '#8a8a8a'), data=pooled(tag),
                n=len(v), mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


# ------------------------------------------------------------------------------------------------ 1. box plot
def box():
    gs = sorted([grp(t) for t in (V42,) + BASELINES], key=lambda g: -g['mean'])
    box_figure(gs, 'S5 reward: DyCon v4.2 (10 seeds) vs the baselines, outliers removed, best first. '
               'A-QMIX-full has 5 seeds (it sees every entity: an observability oracle)',
               OUT / '01_box_v42_vs_baselines_S5.png', width=9)
    print('01_box_v42_vs_baselines_S5.png')


# ------------------------------------------------------------------------------------------------ 2. task table
def tasks():
    tags = (V42, '+v4A_std') + BASELINES
    rows = []
    for t in tags:
        r = {m: metric(t, m) for m, *_ in TASKS}
        rows.append((t, r))
    rows.sort(key=lambda x: -np.mean(list(x[1]['reward'].values())))
    ref = rows[[t for t, _ in rows].index(V42)][1]['reward']
    head = ['Rank', 'Method', 'Seeds'] + [h for _, h, _, _ in TASKS] + ['Reward vs v4.2 (Welch p)']
    table, csvrows = [], []
    for k, (t, r) in enumerate(rows, 1):
        cells = [str(k), LABEL[t], str(len(r['reward']))]
        line = [k, LABEL[t], t, len(r['reward'])]
        for m, _, f, unit in TASKS:
            v = np.array(list(r[m].values())) * f
            cells.append('%.1f ± %.1f%s' % (v.mean(), v.std(ddof=1), unit))
            line += ['%.3f' % v.mean(), '%.3f' % v.std(ddof=1)]
        if t == V42:
            cells.append('reference')
            line += ['', '']
        else:
            d, lo, hi, p = welch(list(r['reward'].values()), list(ref.values()))
            cells.append('%+.1f (p = %.3f)' % (d, p))
            line += ['%.2f' % d, '%.4f' % p]
        table.append(cells)
        csvrows.append(line)
    with (OUT / '02_tasks_table_v42_vs_baselines_v4.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'method', 'tag', 'seeds'] + ['%s_%s' % (m, s) for m, *_ in TASKS for s in ('mean', 'std')]
                   + ['reward_diff_vs_v42', 'welch_p'])
        w.writerows(csvrows)
    md = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(c) + ' |' for c in table]
    (OUT / '02_tasks_table_v42_vs_baselines_v4.md').write_text(
        '# S5 task comparison, outliers removed (mean ± std over seeds; 1000 scenarios per seed)\n\n' + '\n'.join(md) +
        '\n\nDefence success = share of invaders stopped before reaching home. A-QMIX-full: 5 seeds, sees every entity '
        '(oracle). Welch t-test on the seed means.\n')
    from dycon4.report_figures import _plt
    plt = _plt()
    fig, ax = plt.subplots(figsize=(15, 0.55 * len(table) + 1.2), dpi=140)
    ax.axis('off')
    tab = ax.table(cellText=table, colLabels=head, loc='center', cellLoc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(8.5)
    tab.scale(1, 1.7)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor('#d0d0d0')
        if r == 0:
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#eef1f5')
        elif table[r - 1][1] == 'DyCon v4.2':
            cell.set_facecolor('#f3ecfb')
    tab.auto_set_column_width(list(range(len(head))))
    ax.set_title('S5 tasks, outliers removed, best reward first (mean ± std over seeds)', fontsize=10, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / '02_tasks_table_v42_vs_baselines_v4.png', bbox_inches='tight')
    plt.close(fig)
    print('02_tasks_table_v42_vs_baselines_v4.png / .md / .csv')


# ------------------------------------------------------------------------------------------------ 3. curves
def curves():
    from dycon4.report_figures import GRID, _plt
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    rows = []
    order = (V42, '+COPA_std', '+AQMIX_std', 'tr_AQF2', '+v4A_std')
    for t in order:
        sc = seed_curves(t)
        if not sc:
            continue
        grid = sorted(set.intersection(*[set(s) for s, *_ in sc.values()]))
        Y = np.array([[dict(zip(s, v))[g] for g in grid] for s, v, *_ in sc.values()])
        x = np.array(grid) / 1e6
        m, sd = Y.mean(0), Y.std(0)
        dashed = t == '+v4A_std'
        ax.plot(x, m, color=C[t], lw=1.2 if dashed else 2, ls='--' if dashed else '-',
                label='%s (%d seeds)' % (LABEL[t], len(sc)))
        if not dashed:
            ax.fill_between(x, m - sd, m + sd, color=C[t], alpha=0.15, lw=0)
        bs = np.mean([b for *_, b, _ in sc.values()]) / 1e6
        bv = np.mean([v for *_, v in sc.values()])
        ax.plot([bs], [bv], 'o', ms=8, mfc='white', mec=C[t], mew=2)
        for s, (st, v, b, bvs) in sc.items():
            rows += [[t, s, a, '%.3f' % y, int(a == b)] for a, y in zip(st, v)]
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('environment steps (millions)')
    ax.set_ylabel('Val reward (200 scenarios, greedy)')
    ax.set_title('Training: Val reward, mean ± std over seeds (outliers removed); circle = mean best policy '
                 '(step, score). DyCon v4 dashed for reference', loc='left', fontsize=9.5)
    ax.legend(loc='lower right', fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / '03_training_curves_v42_vs_baselines.png', dpi=200)
    fig.savefig(OUT / '03_training_curves_v42_vs_baselines.pdf')
    plt.close(fig)
    with (OUT / '03_training_curves_v42_vs_baselines.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'seed', 'env_steps', 'val_reward', 'is_best'])
        w.writerows(rows)
    print('03_training_curves_v42_vs_baselines.png')


# ------------------------------------------------------------------------------------------------ 4. top 10
# user 2026-12-16: no v5, no Mag (Mag1/Mag2), no Umbra, no A-QMIX ablations (memory / GRU / radio variants).
# Kept from the A-QMIX family: the stock baselines (+AQMIX_std, A-QMIX-full tr_AQF2) and the radius-0.2 L arm.
ROOTS = ('results', 'results_v4', 'results_v42')
SKIP = ('_fail', '_oom', 'unittest', 'valchk', 'smoke')
AQ_ABLATIONS = ('tr_AQF_mem', 'tr_AQF_comm', 'tr_AQF1', 'tr_AQ_mem', 'tr_AQ_gru', '+AQMIX_memComm')


def all_runs():
    """[(tag, root)] of every run with >= 2 evaluated S5 seeds; a '+' run replaces the runs it was assembled from."""
    found = []
    for root in ROOTS:
        base = paths.ROOT / root
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            t = d.name
            if not d.is_dir() or any(w in t for w in SKIP) or not (t.startswith('tr_') or t.startswith('+')):
                continue
            if t in AQ_ABLATIONS:
                continue
            if tag_dir(t) != d:
                continue
            if len(seed_evals(t)) >= 2:
                found.append((t, root))
    absorbed = set()
    for t, _ in found:
        if t.startswith('+'):
            for r in seed_evals(t, trimmed=False).values():
                parts = Path(r.get('run_dir', '')).parts
                for k, p in enumerate(parts):
                    if p.startswith('results') and k + 1 < len(parts) and parts[k + 1] != t:
                        absorbed.add(parts[k + 1])
    return [(t, r) for t, r in found if t not in absorbed]


WHAT = {
    'tr_AQF_mem': ('A-QMIX-full + memory', 'ORACLE VIEW: every agent sees every entity (no radius). Carried GRU + own '
                   'map (DyCon learner). No communication'),
    'tr_AQF_comm': ('A-QMIX-full + memory + radio', 'ORACLE VIEW as above, plus v4\'s radio: maps shared over K = 3 rounds. '
                    'No plan'),
    'tr_AQF2': ('A-QMIX-full (stock)', 'ORACLE VIEW, stock COPA learner, 1 step of memory, no communication'),
    '+COPA_std': ('COPA', 'Centralised coach sees the whole state and sends each agent a strategy vector every few '
                  'steps; agents never talk to each other; radius 0.1 L'),
    'tr_COPA_obs02': ('COPA, radius 0.2 L', 'COPA with a 2x larger own view'),
    '+mag1A': ('DyCon_Mag1', 'Built on v5 EB: per-entity importance averaged by radio + a hand-shaped attraction field '
               'that sets the own claim row; radius 0.1 L'),
    '+v4A_obs02': ('DyCon v4, radius 0.2 L', 'v4 (averaged plan copies, 5 named jobs, hand-coded target matching) with '
                   'a 2x larger own view'),
    'tr_A_v42_obs02': ('DyCon v4.2, radius 0.2 L', 'v4.2 (claims fused by max certainty, 3 rounds, teammates\' intentions '
                       'in the critic) with a 2x larger own view'),
    '+v42A': ('DyCon v4.2', 'v4\'s jobs, map and matching; plan = one claim per agent fused by max certainty over 3 '
              'rounds; critic sees the teammates\' claims; radius 0.1 L'),
    'tr_A_v42': ('DyCon v4.2 (first 6 seeds)', 'as +v42A'),
    'tr_AQMIX_obs02': ('A-QMIX, radius 0.2 L', 'Stock A-QMIX (no memory, no communication) with a 2x larger own view'),
    '+AQMIX_std': ('A-QMIX', 'Stock A-QMIX: own view only, 1 step of memory, no communication'),
    '+AQMIX_memComm': ('A-QMIX + memory + radio', 'Fair baseline: carried GRU, map, v4\'s radio; no plan'),
    'tr_A_v4_obs05': ('DyCon v4, radius 0.5 L', 'v4 with a 5x larger own view'),
    '+v4A_std': ('DyCon v4', 'Averaged N x 5 plan copies over K = 3 rounds, 5 named jobs, hand-coded target matching; '
                 'radius 0.1 L'),
    'tr_A_v4_c4': ('DyCon v4, consensus every 4 steps', 'v4, rounds only every 4th step (cached plan in between)'),
}


def duplicates(runs):
    """Runs whose every seed reward also appears, same seed and value, in a run with more seeds (copied policies)."""
    full = {t: {s: round(r['metrics']['reward']['mean'], 2) for s, r in seed_evals(t, trimmed=False).items()} for t, _ in runs}
    dup = {}
    for a, _ in runs:
        for b, _ in runs:
            if a != b and len(full[b]) > len(full[a]) and full[a] and all(full[b].get(s) == v for s, v in full[a].items()):
                dup[a] = b
    return dup


def top10():
    runs = []
    found = all_runs()
    dup = duplicates(found)
    for t, root in found:
        if t in dup:
            continue
        r = metric(t, 'reward')
        if r:
            v = np.array(list(r.values()))
            ds = np.array(list(metric(t, 'defense_success_rate').values())) * 100
            col = np.array(list(metric(t, 'resources_collected').values()))
            runs.append((float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v), t, root, len(excluded(t)),
                         float(ds.mean()), float(col.mean())))
    runs.sort(key=lambda x: -x[0])
    lines = ['%-4s %-24s %-14s %5s %16s %9s %9s' % ('rank', 'run', 'root', 'seeds', 'reward', 'defence', 'collected')]
    for k, (m, s, n, t, root, ex, ds, col) in enumerate(runs, 1):
        lines.append('%-4d %-24s %-14s %5s %9.1f ± %4.1f %8.1f%% %9.1f' % (k, t, root, '%d%s' % (n, '' if not ex else '+%dx' % ex),
                                                                       m, s, ds, col))
    (OUT / '04_all_runs_ranked_S5.txt').write_text(
        'Every run with >= 2 S5 seeds, outliers removed, best first. seeds "10+2x" = 10 kept, 2 removed.\n'
        'Left out on purpose: v5, Mag1/Mag2, Umbra1, A-QMIX ablations (%s).\n' % ', '.join(AQ_ABLATIONS) +
        'Left out as duplicates (same policies as seeds of a larger run): %s\n\n'
        % (', '.join('%s (in %s)' % kv for kv in sorted(dup.items())) or 'none') + '\n'.join(lines) + '\n')
    head = ['Rank', 'Run', 'Method', 'Seeds kept', 'S5 reward', 'Defence', 'Collected', 'What is different']
    rows = []
    for k, (m, s, n, t, root, ex, ds, col) in enumerate(runs[:10], 1):
        name, what = WHAT.get(t, (t, '?'))
        rows.append([str(k), t, name, '%d of %d' % (n, n + ex), '%.1f ± %.1f' % (m, s), '%.1f %%' % ds, '%.1f' % col, what])
    (OUT / '04_top10_runs_trimmed_S5.md').write_text(
        '# Top 10 runs on S5, outliers removed, best first (no v5, Mag, Umbra or A-QMIX ablations)\n\n' + '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head)
        + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n\nRadius = own observation radius '
        '(standard 0.1 L). "Oracle view" runs see every entity, so they are upper bounds, not fair competitors.\n')
    from dycon4.report_figures import _plt
    import textwrap
    plt = _plt()
    wrapped = [r[:-1] + [textwrap.fill(r[-1], 70)] for r in rows]
    fig, ax = plt.subplots(figsize=(17, 0.75 * len(rows) + 1.2), dpi=140)
    ax.axis('off')
    tab = ax.table(cellText=wrapped, colLabels=head, loc='center', cellLoc='left',
                   colWidths=[0.035, 0.1, 0.13, 0.06, 0.075, 0.055, 0.06, 0.42])
    tab.auto_set_font_size(False)
    tab.set_fontsize(7.8)
    tab.scale(1, 2.6)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor('#d0d0d0')
        if r == 0:
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#eef1f5')
        elif 'v4.2' in rows[r - 1][2]:
            cell.set_facecolor('#f3ecfb')
        elif 'ORACLE' in rows[r - 1][-1]:
            cell.set_facecolor('#f7f7f7')
    ax.set_title('Top 10 runs on S5, outliers removed, best first (no v5, Mag, Umbra or A-QMIX ablations). Grey rows = oracle view (sees every entity); '
                 'violet = DyCon v4.2', fontsize=10, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / '04_top10_runs_trimmed_S5.png', bbox_inches='tight')
    plt.close(fig)
    print('\n'.join(lines[:16]))
    print('duplicates left out:', dup)


# ------------------------------------------------------------------------------------------------ 13. radius 0.2 L box
OBS02 = (('tr_A_v42_obs02', 'DyCon v4.2, r 0.2', C['+v42A']), ('+v4A_obs02', 'DyCon v4, r 0.2', C['+v4A_std']),
         ('tr_COPA_obs02', 'COPA, r 0.2', C['+COPA_std']), ('tr_AQMIX_obs02', 'A-QMIX, r 0.2', C['+AQMIX_std']))


def obs02():
    gs = sorted([grp(t, l, c) for t, l, c in OBS02], key=lambda g: -g['mean'])
    box_figure(gs, 'S5 reward with a 2x larger own view (radius 0.2 L), outliers removed, best first. '
               'Seeds: v4 10 of 12, v4.2 5 of 6, COPA and A-QMIX 3 (1001/1005/1007)',
               OUT / '13_box_obs02_v42_v4_copa_aqmix_S5.png', width=9)
    rv = list(metric('tr_A_v42_obs02', 'reward').values())
    lines = ['%-4s %-18s %-16s %5s %16s %9s %10s %8s' % ('rank', 'method', 'run', 'seeds', 'reward', 'defence', 'vs v4.2', 'p')]
    for k, g in enumerate(gs, 1):
        r = list(metric(g['tag'], 'reward').values())
        ds = 100 * np.mean(list(metric(g['tag'], 'defense_success_rate').values()))
        d, lo, hi, p = welch(r, rv) if g['tag'] != 'tr_A_v42_obs02' else (0.0, 0, 0, None)
        lines.append('%-4d %-18s %-16s %5d %9.1f ± %4.1f %8.1f%% %+10.1f %8s' % (
            k, g['label'], g['tag'], g['n'], g['mean'], g['std'], ds, d, '-' if p is None else '%.3f' % p))
    (OUT / '13_obs02_S5.txt').write_text('Radius 0.2 L, S5, outliers removed, best first; Welch vs DyCon v4.2 r 0.2\n\n'
                                         + '\n'.join(lines) + '\n')
    print('\n'.join(lines))


# ------------------------------------------------------------------------------------------------ 5. v4 ablations
ABL = {'+v4A_obs02': 'radius 0.2 L', 'tr_A_v4_obs05': 'radius 0.5 L', 'tr_A_v4_obsinf': 'unlimited view',
       'tr_A_v4_c4': 'consensus every 4 steps', 'tr_A_v4_cevent': 'consensus on events',
       'tr_Bego_v4_c120r325': 'mode B: 120 deg cone, 3.25 m', 'tr_Bego_v4_c120r2': 'mode B: 120 deg cone, 2 m',
       'tr_A_v4_gru5_mapS': 'short memory: GRU reset 5 + short map', 'tr_A_v4_gru5': 'GRU reset every 5 steps',
       'tr_A_v4_mapS': 'short map lifetimes', 'tr_A_v4_K0': 'K = 0: no consensus rounds', 'tr_A_v4_frz5': 'schedules frozen at 5 M',
       'tr_A_v4_gru73': 'GRU reset every 73 steps', 'tr_A_v4_gru37': 'GRU reset every 37 steps',
       '+v4A_noCons': 'no consensus (12 seeds)', 'tr_A_v4_eps0': 'no exploration noise (eps 0)',
       'tr_A_v4_noplanQ': 'plan cut from the Q-head', 'tr_A_v4_auxQ': 'plan via auxiliary critic only'}
V4_FAMILY = lambda t: (t.startswith('tr_A_v4') or t.startswith('tr_Bego_v4') or t.startswith('+v4')) and t != '+v4A_std'


def abl():
    gs = []
    for t, root in all_runs():
        if root == 'results_v4' and V4_FAMILY(t) and metric(t, 'reward'):
            mode_b = t.startswith('tr_Bego') or t.startswith('+v4B')
            gs.append(grp(t, label='%s\n%s' % (ABL.get(t, t), t), colour='#6a4ce2' if mode_b else '#257de0'))
    gs.sort(key=lambda g: -g['mean'])
    top = gs[:7]
    ref = grp('+v4A_std', 'DyCon v4 (reference)\n+v4A_std', '#9e9e9e')
    shown = [ref] + top
    box_figure(shown, 'DyCon v4: the 7 best ablations on S5 (test runs included), outliers removed, best first; '
               'grey = v4 itself. Blue = mode A, violet = mode B (ego view)', OUT / '12_box_v4_top7_ablations_S5.png',
               width=12)
    lines = ['%-4s %-24s %5s %16s %10s %8s' % ('rank', 'run', 'seeds', 'reward', 'vs v4', 'p')]
    rv = list(metric('+v4A_std', 'reward').values())
    for k, g in enumerate(top, 1):
        d, lo, hi, p = welch(list(metric(g['tag'], 'reward').values()), rv)
        lines.append('%-4d %-24s %5d %9.1f ± %4.1f %+10.1f %8s   %s' % (k, g['tag'], g['n'], g['mean'], g['std'], d,
                                                                        '-' if p is None else '%.3f' % p, ABL.get(g['tag'], '')))
    (OUT / '12_v4_top7_ablations_S5.txt').write_text('v4 reference +v4A_std: %.1f ± %.1f (%d seeds)\n\n' % (
        ref['mean'], ref['std'], ref['n']) + '\n'.join(lines) + '\n')
    print('\n'.join(lines))

# ------------------------------------------------------------------------------------------------ 15-17. "+" runs per set
PLUS = ('+v42A', '+v4A_std', '+COPA_std', '+AQMIX_std')
SET_TITLE = {'S5': 'S5: 5 agents, 1 invader', 'S4': 'S4: 4 agents', 'S3': 'S3: 3 agents',
             'S5_inv2': 'S5_inv2: 5 agents, 2 invaders', 'S5_inv3': 'S5_inv3: 5 agents, 3 invaders'}


def set_metric(tag, set_, m):
    return {s: r['metrics'][m]['mean'] for s, r in seed_evals(tag, set_).items()
            if r['metrics'].get(m, {}).get('mean') is not None}


def panels(sets, title, name):
    """One box panel per test set; the 4 "+" runs, outliers removed, best first in each panel."""
    from dycon4.report_figures import _plt
    plt = _plt()
    fig, axs = plt.subplots(1, len(sets), figsize=(5.4 * len(sets), 5.6), sharey=True)
    for ax, set_ in zip(axs, sets):
        gs = []
        for t in PLUS:
            r = list(set_metric(t, set_, 'reward').values())
            if r:
                gs.append(dict(t=t, data=pooled(t, set_), mean=float(np.mean(r)), n=len(r)))
        gs.sort(key=lambda g: -g['mean'])
        bp = ax.boxplot([g['data'] for g in gs], widths=0.6, whis=1.5, showmeans=True, patch_artist=True,
                        medianprops=dict(color='#1f1f1f', lw=1.4),
                        meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='#1f1f1f', markersize=5),
                        flierprops=dict(marker='o', markersize=2, alpha=0.3, markeredgecolor='#777'),
                        whiskerprops=dict(color='#777'), capprops=dict(color='#777'))
        for patch, g in zip(bp['boxes'], gs):
            patch.set_facecolor(C[g['t']])
            patch.set_alpha(0.55)
            patch.set_edgecolor(C[g['t']])
        ax.set_xticks(range(1, len(gs) + 1))
        ax.set_xticklabels(['%s\nn = %d, mean %.1f' % (LABEL[g['t']], g['n'], g['mean']) for g in gs], fontsize=8)
        ax.set_title(SET_TITLE[set_], fontsize=10)
        ax.grid(axis='y', color='#e3e3e3')
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('episode reward (1000 scenarios per seed, pooled)')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / ('%s.%s' % (name, ext)), dpi=140)
    plt.close(fig)
    print(name + '.png')


def sets():
    panels(('S5', 'S4', 'S3'), 'Team size: the "+" runs (12 seeds each, 2 outliers removed) on S5, S4 and S3, best first',
           '15_box_plus_runs_S5_S4_S3')


def inv():
    panels(('S5', 'S5_inv2', 'S5_inv3'), 'Several invaders: the "+" runs (12 seeds each, 2 outliers removed) on S5, '
           'S5_inv2 and S5_inv3, best first', '16_box_plus_runs_S5_inv2_inv3')


def succ():
    """Task table of the "+" runs on every set, best reward first within each set; Welch vs v4.2 on that set."""
    head = ['Set', 'Rank', 'Method', 'Seeds'] + [h for _, h, _, _ in TASKS] + ['Reward vs v4.2 (Welch p)']
    table, csvrows, sep = [], [], []
    for set_ in ('S5', 'S4', 'S3', 'S5_inv2', 'S5_inv3'):
        rows = [(t, {m: set_metric(t, set_, m) for m, *_ in TASKS}) for t in PLUS]
        rows = [x for x in rows if x[1]['reward']]
        rows.sort(key=lambda x: -np.mean(list(x[1]['reward'].values())))
        ref = dict(rows)[V42]['reward'] if V42 in dict(rows) else None
        for k, (t, r) in enumerate(rows, 1):
            cells = [set_ if k == 1 else '', str(k), LABEL[t], str(len(r['reward']))]
            line = [set_, k, LABEL[t], t, len(r['reward'])]
            for m, _, f, unit in TASKS:
                v = np.array(list(r[m].values())) * f
                cells.append('%.1f ± %.1f%s' % (v.mean(), v.std(ddof=1), unit))
                line += ['%.3f' % v.mean(), '%.3f' % v.std(ddof=1)]
            if t == V42 or ref is None:
                cells.append('reference' if t == V42 else '-')
                line += ['', '']
            else:
                d, lo, hi, p = welch(list(r['reward'].values()), list(ref.values()))
                cells.append('%+.1f (p = %.3f)' % (d, p))
                line += ['%.2f' % d, '%.4f' % p]
            table.append(cells)
            csvrows.append(line)
        sep.append(len(table))
    name = '17_task_success_plus_runs_all_sets'
    with (OUT / (name + '.csv')).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'rank', 'method', 'tag', 'seeds'] + ['%s_%s' % (m, s) for m, *_ in TASKS for s in ('mean', 'std')]
                   + ['reward_diff_vs_v42', 'welch_p'])
        w.writerows(csvrows)
    md = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(c) + ' |' for c in table]
    (OUT / (name + '.md')).write_text(
        '# Task success of the "+" runs on every test set, outliers removed (mean ± std over seeds)\n\n' + '\n'.join(md)
        + '\n\nDefence success = share of invaders stopped before reaching home. Welch t-test on the seed means, '
          'against DyCon v4.2 on the same set.\n')
    from dycon4.report_figures import _plt
    plt = _plt()
    fig, ax = plt.subplots(figsize=(16, 0.42 * len(table) + 1.2), dpi=140)
    ax.axis('off')
    tab = ax.table(cellText=table, colLabels=head, loc='center', cellLoc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(8.3)
    tab.scale(1, 1.55)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor('#d0d0d0')
        if r == 0:
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#eef1f5')
        elif table[r - 1][2] == 'DyCon v4.2':
            cell.set_facecolor('#f3ecfb')
        if r - 1 in sep[:-1]:                       # first row of a new set: thicker top line
            cell.set_linewidth(1.4)
    tab.auto_set_column_width(list(range(len(head))))
    ax.set_title('Task success of the "+" runs on every test set, outliers removed, best reward first within each set',
                 fontsize=10, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / (name + '.png'), bbox_inches='tight')
    plt.close(fig)
    print(name + '.png / .md / .csv')
    print('\n'.join(md))


if __name__ == '__main__':
    for job in (sys.argv[1:] or ['box', 'tasks', 'curves', 'top10', 'abl', 'obs02', 'sets', 'inv', 'succ']):
        globals()[job]()
