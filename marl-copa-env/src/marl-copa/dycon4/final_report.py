"""Final comparison folder (user, 2026-12-11): ``python3 -B -m dycon4.final_report [--out DIR] [--no-new]``.

Builds ``results/<YYYY-MM-DD>_final_compare/media/`` (an existing folder is refused). Runs are found with
:func:`dycon.paths.find_run`; the older analysis folders (``r_evals/...``) through ``archive/MOVES.tsv``
(:func:`dycon.paths.moved`; layout of 2026-12-17):

1. ``all_dycon_variants_box_S5.png`` (+ ``.csv``): every DyCon variant / ablation with S5 best_val evaluations
   (v2 in ``archive/pre-v4``, v4 mode A and B, v5, noplanQ, auxQ, Mag1, Umbra1), outliers removed (``excluded_seeds.yaml``),
   ordered left to right from the lowest to the highest mean; dashed line = ``+AQMIX_std``. A ``+`` run replaces the
   run(s) it was assembled from (no seed counted twice).
2. ``v4_vs_baselines_12seeds/``: copy of ``r_evals/seeds12/12seeds_S5`` (box plots, table, tier list).
3. ``v4_v5_mag1_umbra1_box_S5.png`` + ``v4_v5_mag1_umbra1_table_S5.txt``: +v4A_std, tr_A_v5_eb, +v5A_fl, tr_A_mag1,
   tr_A_umbra1 (outliers removed; Welch vs +v4A_std).
4. ``multi_invaders/``: the existing several-invader figures (``r_evals/figures_20261204``, ``evals_20261203``).
5. ``team_size_S3_S4_S5/``: the existing S3 / S4 / S5 baselines-vs-v4 figures.
6. ``FINDINGS.txt``: one bullet per claim, sorted by p-value (most certain first), effect, 95 % CI, p, seeds.
7. ``workflow_*.png``: copies of ``docs/figures/workflow_{dycon4,dycon5,mag1,umbra1}.png``.
8. ``README.txt``.

``--no-new`` (test runs): skip the arms that may not exist yet (Mag1, Umbra1, auxQ) without failing.
"""
import argparse
import csv
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from dycon import paths
from dycon4.compare import excluded, find_run

GREY = '#9e9e9e'
COL = dict(v2=GREY, v4A='#257de0', v4B='#6a4ce2', v5='#ee7fac', mag1='#008a17', umbra1='#ec4647', aq='#00b894',
           copa='#f47230')
FAMILIES = (('archive/pre-v4/', 'v2'), ('archive/v5/', 'v5'), ('archive/mag/', 'mag1'))   # by folder, else v4A / v4B
BASELINE_WORDS = ('AQ', 'COPA')
SKIP_WORDS = ('_fail', '_oom', 'unittest', 'valchk')


# ------------------------------------------------------------------------------------------------------------ data
def seed_evals(tag, set_='S5', trimmed=True):
    """``{seed: eval.json dict}`` (newest best_val evaluation per seed) of ``tag``; excluded seeds out if trimmed."""
    d = find_run(tag)
    if d is None:
        return {}
    skip = set(excluded(tag)) if trimmed else set()
    out = {}
    for f in sorted(d.glob('*/seed*/evals/%s_best_*/eval.json' % set_), key=lambda p: p.parent.name):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if int(r['seed']) in skip:
            continue
        out[int(r['seed'])] = r
    return out


def seed_rewards(tag, set_='S5', trimmed=True):
    return {s: r['metrics']['reward']['mean'] for s, r in seed_evals(tag, set_, trimmed).items()}


def pooled(tag, set_='S5', trimmed=True):
    vals = []
    for r in seed_evals(tag, set_, trimmed).values():
        vals += [v for v in (r.get('episode_rewards') or []) if v is not None and math.isfinite(v)]
    return vals


def family(tag, run):
    rel = run.relative_to(paths.ROOT).as_posix()
    for prefix, fam in FAMILIES:
        if rel.startswith(prefix):
            return fam
    return 'v4B' if ('_B' in tag or tag.startswith('tr_B') or tag.startswith('+v4B')) else 'v4A'


def discover():
    """``[(tag, family)]`` of every DyCon (non-baseline) run with >= 2 evaluated S5 seeds; ``+`` runs replace their parts."""
    found = []
    for base in paths.run_roots():
        for d in sorted(base.iterdir()):
            tag = d.name
            if not d.is_dir() or any(w in tag for w in BASELINE_WORDS) or any(w in tag for w in SKIP_WORDS):
                continue
            if not (tag.startswith('tr_') or tag.startswith('+')):
                continue
            if find_run(tag) != d:                       # a tag found earlier in another root wins
                continue
            if len(seed_evals(tag)) >= 2:
                found.append((tag, family(tag, d)))
    absorbed = set()
    for tag, _ in found:
        if tag.startswith('+'):
            for r in seed_evals(tag, trimmed=False).values():
                parts = Path(r.get('run_dir', '')).parts
                if 'dycon' in parts:
                    absorbed.add(parts[parts.index('dycon') - 1])
    return [(t, f) for t, f in found if t not in absorbed or t.startswith('+')]


def welch(a, b):
    """``(diff, ci_lo, ci_hi, p)`` of Welch's t-test on two lists of seed means (None entries if < 2 per side)."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return (float(a.mean() - b.mean()) if len(a) and len(b) else None), None, None, None
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff = float(a.mean() - b.mean())
    se = math.sqrt(va + vb)
    dof = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)) if se > 0 else 1.0
    p = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    t = stats.t.ppf(0.975, dof)
    return diff, diff - t * se, diff + t * se, p


def paired(a, b):
    """``(diff, ci_lo, ci_hi, p)`` of the paired t-test (a - b) over common keys of two dicts."""
    from scipy import stats
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    if len(d) < 2:
        return None, None, None, None
    se = d.std(ddof=1) / math.sqrt(len(d))
    t = stats.t.ppf(0.975, len(d) - 1)
    return float(d.mean()), float(d.mean() - t * se), float(d.mean() + t * se), float(stats.ttest_rel(
        [a[k] for k in keys], [b[k] for k in keys]).pvalue)


# ------------------------------------------------------------------------------------------------------- figures
def _plt():
    from dycon4.report_figures import _plt as rf
    return rf()


def box_figure(groups, title, path, ref=None, ref_label=None, width=None):
    """Horizontal ordering = given order; ``groups`` = [dict(label, colour, data(list), n, mean, std)]."""
    plt = _plt()
    from dycon4.report_figures import GRID, TEXT, TEXT2
    w = width or max(8.0, 0.62 * len(groups) + 2)
    fig, ax = plt.subplots(figsize=(w, 5.6))
    pos = list(range(1, len(groups) + 1))
    bp = ax.boxplot([g['data'] or [float('nan')] for g in groups], positions=pos, widths=0.6, whis=1.5, showmeans=True,
                    patch_artist=True, medianprops=dict(color=TEXT, lw=1.4),
                    meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor=TEXT, markersize=5),
                    flierprops=dict(marker='o', markersize=2, alpha=0.3, markeredgecolor=TEXT2),
                    whiskerprops=dict(color=TEXT2, lw=1), capprops=dict(color=TEXT2, lw=1))
    for patch, g in zip(bp['boxes'], groups):
        patch.set_facecolor(g['colour'])
        patch.set_alpha(0.5)
        patch.set_edgecolor(g['colour'])
        patch.set_linewidth(1.4)
    if len(groups) <= 6:                                  # few boxes: horizontal two-line labels
        ax.set_xticks(pos, ['%s\nn = %d, mean %.1f' % (g['label'], g['n'], g['mean']) for g in groups], fontsize=8.5)
    else:
        ax.set_xticks(pos, ['%s  (n=%d, %.1f)' % (g['label'], g['n'], g['mean']) for g in groups], rotation=55,
                      ha='right', rotation_mode='anchor', fontsize=7.5)
    if ref is not None:
        ax.axhline(ref, color=COL['aq'], lw=1.2, ls='--')
        ax.text(pos[-1] + 0.45, ref, ref_label, color=TEXT2, fontsize=7.5, va='bottom', ha='right')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel('episode reward on S5 (1000 scenarios per seed, pooled)')
    ax.set_title(title, loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def group(tag, fam, label=None):
    r = seed_rewards(tag)
    if not r:
        return None
    v = list(r.values())
    return dict(tag=tag, label=label or tag, colour=COL[fam], data=pooled(tag), n=len(v), mean=float(np.mean(v)),
                std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def fig_all(out, readme):
    gs = [g for g in (group(t, f) for t, f in discover()) if g]
    gs.sort(key=lambda g: g['mean'])
    aq = seed_rewards('+AQMIX_std')
    ref = float(np.mean(list(aq.values()))) if aq else None
    box_figure(gs, 'Every DyCon variant and ablation on S5, outliers removed, ordered by mean reward (lowest left). '
               'Colour: v2 grey, v4 mode A blue, v4 mode B violet, v5 magenta, Mag1 green, Umbra1 red',
               out / 'all_dycon_variants_box_S5.png', ref, 'A-QMIX (+AQMIX_std) %.1f' % ref if ref else None)
    with (out / 'all_dycon_variants_box_S5.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank_low_to_high', 'tag', 'family', 'seeds', 'mean_of_seed_means', 'std'])
        for k, g in enumerate(gs, 1):
            fam = [fa for fa, c in COL.items() if c == g['colour']][0]
            w.writerow([k, g['tag'], fam, g['n'], '%.2f' % g['mean'], '%.2f' % g['std']])
    readme.append(('all_dycon_variants_box_S5.png / .csv', '%d DyCon runs (outliers removed), lowest mean left' % len(gs)))


def fig_versions(out, readme, allow_missing):
    arms = (('+v4A_std', 'v4A', 'DyCon v4 (+v4A_std)'), ('tr_A_v5_eb', 'v5', 'DyCon v5 EB'), ('+v5A_fl', 'v5', 'DyCon v5 FL'),
            ('tr_A_mag1', 'mag1', 'DyCon_Mag1'), ('tr_A_umbra1', 'umbra1', 'DyCon_Umbra1'))
    gs = []
    for tag, fam, lbl in arms:
        g = group(tag, fam, lbl)
        if g is None and not allow_missing and tag in ('tr_A_mag1', 'tr_A_umbra1'):
            raise SystemExit('missing evaluations of %s' % tag)
        if g:
            gs.append(g)
    box_figure(gs, 'DyCon v4 vs v5 vs Mag1 vs Umbra1 on S5 (outliers removed)', out / 'v4_v5_mag1_umbra1_box_S5.png',
               width=9)
    ref = seed_rewards('+v4A_std')
    lines = ['DyCon v4 vs v5 vs Mag1 vs Umbra1 - S5, best_val, outliers removed; Welch vs +v4A_std (seed means)', '',
             '%-4s %-22s %5s %16s %10s %22s %8s' % ('rank', 'run', 'seeds', 'reward', 'vs v4', '95 % CI', 'p')]
    for k, g in enumerate(sorted(gs, key=lambda g: -g['mean']), 1):
        d, lo, hi, p = welch(list(seed_rewards(g['tag']).values()), list(ref.values()))
        lines.append('%-4d %-22s %5d %9.1f +/- %4.1f %+10.1f %22s %8s' % (
            k, g['label'], g['n'], g['mean'], g['std'], d or 0.0,
            '-' if lo is None else '[%+.1f, %+.1f]' % (lo, hi), '-' if p is None else '%.3f' % p))
    (out / 'v4_v5_mag1_umbra1_table_S5.txt').write_text('\n'.join(lines) + '\n')
    readme.append(('v4_v5_mag1_umbra1_box_S5.png / _table_S5.txt', ', '.join('%s n=%d' % (g['label'], g['n']) for g in gs)))


def fig_sets(out, arms, sets, name, title):
    """One box figure per evaluation set (all seeds, no trimming) + a table; ``arms`` = [(tag, family, label)]."""
    lines = []
    for set_ in sets:
        gs = []
        for tag, fam, lbl in arms:
            r = seed_rewards(tag, set_, trimmed=False)
            if not r:
                continue
            v = list(r.values())
            gs.append(dict(tag=tag, label=lbl, colour=COL[fam], data=pooled(tag, set_, trimmed=False), n=len(v),
                           mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, seeds=r))
        if not gs:
            continue
        box_figure(gs, '%s - %s (all seeds)' % (title, set_), out / ('%s_box_%s.png' % (name, set_)), width=9)
        ref = next((g for g in gs if g['tag'] == '+v4A_std'), None)
        lines += ['', '=== %s (all seeds; Welch vs +v4A_std; "same seeds" = paired over the seeds both have)' % set_,
                  '%-4s %-24s %5s %16s %10s %20s %8s %14s' % ('rank', 'run', 'seeds', 'reward', 'vs v4', '95 % CI', 'p',
                                                              'same seeds p')]
        for k, g in enumerate(sorted(gs, key=lambda g: -g['mean']), 1):
            d = lo = hi = p = pp = None
            if ref is not None and g is not ref:
                d, lo, hi, p = welch(list(g['seeds'].values()), list(ref['seeds'].values()))
                pp = paired(g['seeds'], ref['seeds'])[3]
            lines.append('%-4d %-24s %5d %9.1f +/- %4.1f %10s %20s %8s %14s' % (
                k, g['label'], g['n'], g['mean'], g['std'], '-' if d is None else '%+.1f' % d,
                '-' if lo is None else '[%+.1f, %+.1f]' % (lo, hi), '-' if p is None else '%.3f' % p,
                '-' if pp is None else '%.3f' % pp))
    (out / ('%s_table.txt' % name)).write_text('%s\n' % title + '\n'.join(lines) + '\n')
    return lines


def generalisation(argv=None):
    """``python3 -B -c 'from dycon4.final_report import generalisation; generalisation()' OUT``: v5 FL vs v4 (and
    the 2026-12-04 baselines) on S3, S4, S5_inv2, S5_inv3 (+ S5 for reference)."""
    import sys
    out = Path((argv or sys.argv[1:])[0])
    out.mkdir(parents=True, exist_ok=True)
    arms = [('+v4A_std', 'v4A', 'DyCon v4 (+v4A_std)'), ('+v5A_fl', 'v5', 'DyCon v5 FL (+v5A_fl)'),
            ('tr_AQMIX1', 'aq', 'A-QMIX (tr_AQMIX1)'), ('tr_COPA2', 'copa', 'COPA (tr_COPA2)')]
    lines = fig_sets(out, arms, ('S3', 'S4', 'S5', 'S5_inv2', 'S5_inv3'), 'v5fl_vs_v4',
                     'Generalisation: DyCon v5 fully latent vs DyCon v4 (team size, several invaders)')
    print('\n'.join(lines))


def copy_existing(out, readme):
    srcs = [s for s in paths.moved('r_evals/seeds12/12seeds_S5') if s.is_dir()]
    for src in srcs:                                     # media/ and data/ halves back into one folder
        shutil.copytree(src, out / 'v4_vs_baselines_12seeds', dirs_exist_ok=True)
    if srcs:
        readme.append(('v4_vs_baselines_12seeds/', 'copy of r_evals/seeds12/12seeds_S5 (12 seeds, outliers removed)'))
    inv = out / 'multi_invaders'
    inv.mkdir()
    figs = paths.moved('r_evals/figures_20261204')
    for f in sorted(f for d in figs for f in d.glob('*inv*')):
        shutil.copy2(f, inv / f.name)
    for s in paths.moved('r_evals/evals_20261203/4_obs02_vs_baselines_S5_inv3'):
        if s.is_dir():
            shutil.copytree(s, inv / s.name, dirs_exist_ok=True)
    readme.append(('multi_invaders/', 'existing figures (r_evals/figures_20261204 *inv*, evals_20261203/4_*): 5 seeds'))
    ts = out / 'team_size_S3_S4_S5'
    ts.mkdir()
    for f in sorted(f for d in figs for f in d.glob('*methods_box_S[345]*')):
        if 'inv' not in f.name:
            shutil.copy2(f, ts / f.name)
    for n in ('1_standard_S3', '1_standard_S4', '1_standard_S5'):
        for s in paths.moved('r_evals/evals_20261203/' + n):
            if s.is_dir():
                shutil.copytree(s, ts / n, dirs_exist_ok=True)
    readme.append(('team_size_S3_S4_S5/', 'existing S3 / S4 / S5 baselines vs DyCon v4 figures (5 seeds; 2026-12-03/04)'))
    for name in ('dycon4', 'dycon5', 'mag1', 'umbra1'):
        f = paths.ROOT / 'docs' / 'figures' / ('workflow_%s.png' % name)
        if f.exists():
            shutil.copy2(f, out / f.name)
    readme.append(('workflow_*.png', 'one-step workflow of DyCon v4, v5, Mag1, Umbra1 (docs/figures/make_workflows.py)'))


# ------------------------------------------------------------------------------------------------------ findings
def knock_rewards(tag, test):
    """``{seed: S5 reward}`` of the robustness test ``test`` of ``tag`` (``<tag>/robust/seed<S>_<test>``)."""
    d = find_run(tag)
    out = {}
    if d is None:
        return out
    for f in d.glob('robust/seed*_%s/summary.json' % test):
        s = int(f.parent.name.split('_')[0][4:])
        try:
            out[s] = json.loads(f.read_text())['sets']['S5']['M1_reward']['mean']
        except (OSError, ValueError, KeyError):
            pass
    return out


def plan_knock(label, k):
    out = {}
    for f in (f for D in paths.moved('r_evals/plan_knockout_20261210/%s/%s' % (label, k)) for f in D.glob('seed*/summary.json')):
        out[int(f.parent.name[4:])] = json.loads(f.read_text())['sets']['S5']['M1_reward']['mean']
    return out


def claims():
    """``[dict(text, test, diff, lo, hi, p, n)]`` - every comparison of the findings file."""
    C = []

    def tr(a, b, text, set_='S5', trimmed=False):
        ra, rb = seed_rewards(a, set_, trimmed), seed_rewards(b, set_, trimmed)
        if len(ra) < 2 or len(rb) < 2:
            return
        d, lo, hi, p = welch(list(ra.values()), list(rb.values()))
        C.append(dict(text=text, test='Welch, %s, seeds %d vs %d%s' % (set_, len(ra), len(rb), '' if not trimmed else ', trimmed'),
                      diff=d, lo=lo, hi=hi, p=p, a=float(np.mean(list(ra.values()))), b=float(np.mean(list(rb.values())))))

    def kn(tag, base_tag, test, text):
        a, b = knock_rewards(tag, test), seed_rewards(base_tag, trimmed=False)
        if len(set(a) & set(b)) < 2:
            return
        d, lo, hi, p = paired(a, b)
        C.append(dict(text=text, test='paired t-test over %d seeds (same checkpoints), S5' % len(set(a) & set(b)),
                      diff=d, lo=lo, hi=hi, p=p, a=None, b=None))

    tr('+v4A_std', '+AQMIX_std', 'DyCon v4 beats A-QMIX (the method as a whole: map + radio + consensus + plan)')
    tr('+v4A_std', '+COPA_std', 'DyCon v4 vs COPA (centralised coach, perfect broadcast)')
    tr('+v4A_std', '+AQMIX_memComm', 'DyCon v4 vs A-QMIX + memory + map + radio (same information, no plan / consensus)')
    tr('+v4A_std', '+v4B_std', 'Mode A (omni view) beats mode B (forward cone) for DyCon v4')
    tr('+v4A_obs02', '+v4A_std', 'Observation radius 0.2 L beats 0.1 L (v4 mode A)')
    tr('+v4A_noCons', '+v4A_std', 'CONSENSUS: v4 trained without consensus averaging (eps 0, no L_acc) vs v4')
    tr('tr_A_v4_eps0', 'tr_A_v4', 'CONSENSUS (first campaign): no consensus in training vs v4 (5 seeds)')
    tr('tr_A_v4_K0', 'tr_A_v4', 'COMMUNICATION: v4 trained without any message (K = 0) vs v4 (5 seeds)')
    kn('tr_A_v4', 'tr_A_v4', 'eps0', 'CONSENSUS at test time: averaging switched off on trained v4 (messages kept)')
    kn('tr_A_v4', 'tr_A_v4', 'nomap', 'MAP SHARING at test time: received maps not merged on trained v4')
    kn('tr_A_v4', 'tr_A_v4', 'K0', 'COMMUNICATION at test time: no messages at all on trained v4')
    tr('tr_A_v5_eb', '+v4A_std', 'v5 entity-based jobs (no task-specific job layer) vs v4')
    tr('+v5A_fl', '+v4A_std', 'v5 fully latent jobs vs v4')
    tr('tr_A_v4_noplanQ', '+v4A_std', 'PLAN in training: v4 with the plan cut from the action (plan collapsed) vs v4')
    tr('tr_A_v4_noplanQ', '+AQMIX_memComm', 'noplanQ vs A-QMIX + memory + map + radio')
    tr('tr_A_v4_auxQ', '+v4A_std', 'PLAN as a training signal only (aux plan-aware critic + L_job, never acting) vs v4')
    tr('tr_A_v4_auxQ', 'tr_A_v4_noplanQ', 'aux critic vs noplanQ (does the training signal alone restore the plan\'s gain?)')
    tr('tr_A_mag1', '+v4A_std', 'DyCon_Mag1 (MAGNET potential field) vs v4')
    tr('tr_A_mag1', 'tr_A_v5_eb', 'DyCon_Mag1 vs v5 EB (same claim matrix, field instead of Q-head)')
    tr('tr_A_umbra1', '+v4A_std', 'DyCon_Umbra1 (UMBRA-lite prices) vs v4')
    tr('tr_A_umbra1', 'tr_A_v5_eb', 'DyCon_Umbra1 (agree on prices) vs v5 EB (agree on an assignment)')
    tr('tr_A_v4_c4', '+v4A_std', 'Consensus every 4 steps instead of every step')
    tr('tr_A_v4_cevent', '+v4A_std', 'Consensus only on new observations')
    tr('tr_A_v4_gru73', '+v4A_std', 'GRU memory reset every 73 steps')
    tr('tr_A_v4_gru37', '+v4A_std', 'GRU memory reset every 37 steps')
    for set_, what in (('S5_inv2', '2 simultaneous invaders'), ('S5_inv3', '3 simultaneous invaders'),
                       ('S4', 'team size 4 (S4)'), ('S3', 'team size 3 (S3)')):
        tr('+v4A_std', 'tr_AQMIX1', 'Generalisation, %s: v4 vs A-QMIX (the 2026-12-04 figure runs)' % what, set_)
        tr('+v4A_std', 'tr_COPA2', 'Generalisation, %s: v4 vs COPA (the 2026-12-04 figure runs)' % what, set_)
    for label, name in (('v4_std', 'v4'), ('v5_FL', 'v5 FL')):
        base = seed_rewards('+v4A_std' if label == 'v4_std' else 'tr_A_v5_fl', trimmed=False)
        for k, what in (('tau', 'target features tau = 0'), ('z', 'job vector z uniform'), ('both', 'tau = 0 and z uniform')):
            a = plan_knock(label, k)
            if len(set(a) & set(base)) >= 2:
                d, lo, hi, p = paired(a, base)
                C.append(dict(text='PLAN at test time (%s): %s on the trained policy' % (name, what),
                              test='paired t-test over %d seeds, S5' % len(set(a) & set(base)), diff=d, lo=lo, hi=hi,
                              p=p, a=None, b=None))
    hom = paths.moved('r_evals/plan_homogeneity_20261210/homogeneity.json')[0]
    if hom.exists():
        H = json.loads(hom.read_text())
        v4 = [s['target_pair_same'] for s in H.get('v4_std', {}).values()]
        for lbl, name in (('v5_FL', 'v5 FL'), ('v5_EB', 'v5 EB')):
            x = [s['target_pair_same'] for s in H.get(lbl, {}).values()]
            if len(x) >= 2 and len(v4) >= 2:
                d, lo, hi, p = welch(x, v4)
                C.append(dict(text='HOMOGENEITY (open problem 3): %s agents head to the same target more often than v4 '
                                   '(fraction of non-carrying pairs; units: fraction, not reward)' % name,
                              test='Welch, per-seed fractions, seeds %d vs %d' % (len(x), len(v4)), diff=d, lo=lo, hi=hi,
                              p=p, a=float(np.mean(x)), b=float(np.mean(v4))))
    return [c for c in C if c['p'] is not None]


def findings(out, readme):
    C = sorted(claims(), key=lambda c: c['p'])
    lines = ['FINDINGS - every comparison, sorted by p-value (most certain first). Generated %s by dycon4.final_report.'
             % datetime.now().strftime('%Y-%m-%d %H:%M'), '',
             'How to read: the effect is (first - second) in S5 episode reward unless stated; 95 %% CI = confidence interval of '
             'that difference. The p-value is the probability of seeing a difference at least this large if the two arms '
             'were truly equal: small p = a certain claim. p < 0.05 is marked SIGNIFICANT; p >= 0.05 means the data cannot '
             'separate the arms with these seeds (not that they are equal). Trained arms: Welch\'s t-test on seed means, all '
             'seeds (no outlier removal). Test-time knock-outs: paired t-test on the same checkpoints. No correction for the '
             'number of comparisons (about %d here): treat 0.01 < p < 0.05 as suggestive.' % len(C), '']
    for k, c in enumerate(C, 1):
        sig = 'SIGNIFICANT' if c['p'] < 0.05 else 'not significant'
        means = '' if c['a'] is None else ' (%.2f vs %.2f)' % (c['a'], c['b'])
        lines.append('%2d. %s' % (k, c['text']))
        lines.append('    effect %+.2f%s, 95 %% CI [%+.2f, %+.2f], p = %.4f -> %s; %s'
                     % (c['diff'], means, c['lo'], c['hi'], c['p'], sig, c['test']))
    cons = [c for c in C if c['text'].startswith('CONSENSUS')]
    if cons:
        best = min(c['p'] for c in cons)
        rank = min(k for k, c in enumerate(C, 1) if c['text'].startswith('CONSENSUS'))
        lines += ['', 'NOTE on consensus: the consensus claims rank from #%d down (best p = %.3f). With these seeds the data '
                      'do NOT show consensus averaging as the most important ingredient; the largest, most certain effects '
                      'are the method as a whole vs A-QMIX, the observation mode and the plan as a training signal.'
                  % (rank, best)]
    (out / 'FINDINGS.txt').write_text('\n'.join(lines) + '\n')
    readme.append(('FINDINGS.txt', '%d claims sorted by p-value' % len(C)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, help='default results/<YYYY-MM-DD>_final_compare/media')
    ap.add_argument('--no-new', dest='no_new', action='store_true', help='tolerate missing Mag1 / Umbra1 / auxQ runs')
    a = ap.parse_args(argv)
    out = a.out or paths.media_dir('final_compare')
    out = out if out.is_absolute() else paths.ROOT / out
    if out.exists():
        raise SystemExit('%s exists: refused (nothing is overwritten)' % out)
    out.mkdir(parents=True)
    readme = []
    fig_all(out, readme)
    fig_versions(out, readme, a.no_new)
    copy_existing(out, readme)
    findings(out, readme)
    text = ['Final comparison folder written %s by dycon4.final_report.' % datetime.now().strftime('%Y-%m-%dT%H:%M'),
            'Data: newest best_val final evaluation of every seed (1000 S5 scenarios per seed); box = episode rewards of all '
            'seeds pooled; diamond = mean; x label = n seeds and the mean of the seed means.', '']
    for name, what in readme:
        text += [name, '    ' + what]
    (out / 'README.txt').write_text('\n'.join(text) + '\n')
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
