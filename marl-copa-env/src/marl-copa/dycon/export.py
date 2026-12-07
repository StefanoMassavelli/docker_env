"""Save buttons of the training dashboard and of the eval board (user, 2026-11-22): files under ``results/`` only.

Training dashboard (:func:`start_training_export`, run in a separate low-priority process; ``/api/export``)
writes ``results/<TAG>/exports/<YYYYmmdd_HHMMSS>/``:

* ``reward_mean_std.csv`` / ``.png``: the training reward against steps, mean +- std over ALL seeds of the launch,
  one curve per method (the same curves as the dashboard's "mean +- std" view, :func:`dycon.dashboard.api_metrics`);
* per selected (seed, step) with a strategy recording (``--strategy_matrix``): ``strategy_<method>_seed<N>_step<S>.png``
  (role over time per agent, consensus disagreement D_t, and the "who does what according to whom" letter matrix at
  six evenly spaced steps) and ``.csv`` (every held plan entry: t, owner i, row j, letter, role probabilities);
* per selected seed: ``policy_first_step<S>.gif`` (earliest checkpoint) and ``policy_best_step<S>.gif``
  (``best_val``; a train-only run has none: ``policy_last_step<S>.gif``). Both are the dashboard's renderer
  (:func:`dycon.dashboard.rollout_frames`) on the fixed test scene of the strategy matrix
  (``evaluation.val_set`` #``assumptions.strategy_scenario``), greedy, on the CPU;
* ``manifest.json`` (selection, files, skipped items) and ``status.json`` (progress, read by the page).

Eval board (:func:`export_evals`, synchronous; ``/api/export``) writes ``results/exports/eval_<YYYYmmdd_HHMMSS>/``:

* ``boxplot_<metric>.png`` for every metric: the page's Tukey box plots (box Q1-Q3, median line, mean diamond,
  whiskers to the furthest value within 1.5 IQR, dots beyond), per run (scenarios pooled over the seeds) or per seed;
* ``table.csv`` / ``table.png``: the page's comparison table (run rows = mean +- std over seeds of the per-seed
  means; seed rows = mean +- std over the scenarios with the 95 % bootstrap CI);
* ``manifest.json``.
"""
import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROLE_HEX = ['#38bdf8', '#ec4899', '#84cc16', '#facc15', '#a78bfa']
LETTER_HEX = {'c': '#38bdf8', 'D': '#ec4899', 'r': '#84cc16',
              'R': '#dc2626', 'G': '#16a34a', 'B': '#2563eb', 'I': '#000000', 'S': '#ffffff'}   # v4 jobs (2026-12-07)
MATRIX_PANELS = 6


def stamp():
    """Folder name of one export (local time)."""
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


# ------------------------------------------------------------------------------------------ training dashboard
def has_weights(d):
    """``d`` holds execution weights: ``agent.th`` (DyCon) or ``mac.th`` (COPA / A-QMIX baselines)."""
    from dycon.final_eval import WEIGHT_FILES
    return any((Path(d) / f).exists() for f in WEIGHT_FILES)


def checkpoints(run_dir):
    """Complete checkpoints of a run: ``[(step, dir)]`` ascending."""
    out = []
    for p in sorted((Path(run_dir) / 'checkpoints').glob('step_*')):
        if has_weights(p) and (p / 'effective_config.yaml').exists():
            try:
                out.append((int(p.name[5:]), p))
            except ValueError:
                continue
    return out


def best_policy(run_dir):
    """``(label, step, dir)`` of the end-of-training policy: ``best_val`` if it exists, else the last checkpoint."""
    run_dir = Path(run_dir)
    best = run_dir / 'best_val'
    if has_weights(best) and (best / 'effective_config.yaml').exists():
        step = None
        try:
            step = int(json.loads((run_dir / 'best_val.json').read_text()).get('step'))
        except (OSError, ValueError, TypeError):
            pass
        return 'best', step, best
    ck = checkpoints(run_dir)
    return ('last', ck[-1][0], ck[-1][1]) if ck else (None, None, None)


def run_parts(run_id):
    """``('dycon', 1001)`` from ``dycon/seed1001``."""
    method, _, seed = run_id.partition('/')
    try:
        return method, int(seed.replace('seed', ''))
    except ValueError:
        return method, None


def export_options(root):
    """Seeds of a launch with what can be exported (payload of ``/api/export_options``)."""
    from dycon.dashboard import find_runs
    from dycon.strategy import load_index
    runs = []
    for run_id, path in find_runs(root):
        method, seed = run_parts(run_id)
        ck = checkpoints(path)
        label, step, _ = best_policy(path)
        runs.append(dict(id=run_id, method=method, seed=seed, strategy_steps=load_index(path),
                         first_step=ck[0][0] if ck else None, end_label=label, end_step=step))
    return dict(runs=runs)


def reward_export(root, out_dir, plt=None):
    """``reward_mean_std.csv`` / ``.png`` (mean +- std over all seeds, per method); returns the file names."""
    from dycon.dashboard import MetricsCache, api_metrics
    data = api_metrics(root, MetricsCache(), 'reward', True, 10 ** 9)
    series = [s for s in data['series'] if s.get('mean')]
    if not series:
        return []
    with open(out_dir / 'reward_mean_std.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'n_seeds', 'env_steps', 'reward_mean', 'reward_std'])
        for s in series:
            name = s['label'].split(' (n=')[0]
            for (x, m), (_, hi) in zip(s['mean'], s['hi']):
                w.writerow([name, s['n'], int(round(x)), '%.6g' % m, '%.6g' % (hi - m)])
    plt = plt or _plt()
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=120)
    for k, s in enumerate(series):
        x = np.array([p[0] for p in s['mean']])
        col = ROLE_HEX[k % len(ROLE_HEX)] if len(series) > 1 else '#f97316'
        ax.plot(x, [p[1] for p in s['mean']], color=col, lw=1.8, label=s['label'])
        ax.fill_between(x, [p[1] for p in s['lo']], [p[1] for p in s['hi']], color=col, alpha=0.25, lw=0)
    ax.set_xlabel('environment steps')
    ax.set_ylabel('training reward (mean of the last 100 episodes)')
    ax.set_title('%s: reward, mean ± std over seeds' % Path(root).name)
    ax.grid(alpha=0.3)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(out_dir / 'reward_mean_std.png')
    plt.close(fig)
    return ['reward_mean_std.csv', 'reward_mean_std.png']


def strategy_export(run_dir, step, out_dir, prefix, plt=None):
    """PNG + CSV of one strategy recording; returns the file names."""
    from dycon.strategy import LETTER_RGB, ink, is_job_plan, own_roles, role_letters, temperature_rgb
    src = Path(run_dir) / 'strategy' / ('step_%09d.npz' % int(step))
    with np.load(src) as z:
        P = np.asarray(z['P_own'], dtype=float)                 # [T, N(owner), N(row), m], NaN = not held
        D = np.asarray(z['D'], dtype=float)
        alive = np.asarray(z['alive']).astype(bool)
        names = [str(r) for r in z['role_names']]
        scenario_id = int(z['scenario_id']) if 'scenario_id' in z.files else -1
    T, N, _, m = P.shape
    letters = role_letters(names)
    colour = [LETTER_HEX.get(letters[k], ROLE_HEX[k % len(ROLE_HEX)]) for k in range(m)]
    jobs = is_job_plan(letters)            # v4: letter + probability per cell, colour blended toward grey by 1 - p
    with open(out_dir / (prefix + '.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'owner_i', 'row_j', 'role_letter', 'role_name'] + ['p_%s' % n for n in names])
        for t in range(T):
            for i in range(N):
                for j in range(N):
                    row = P[t, i, j]
                    if np.isfinite(row).all():
                        k = int(row.argmax())
                        w.writerow([t, i, j, letters[k], names[k]] + ['%.4f' % v for v in row])
    plt = plt or _plt()
    from matplotlib.colors import to_rgb
    own = own_roles(P)                                            # [T, N]
    img = np.zeros((N, T, 3))
    img[:] = 0.08
    for t in range(T):
        for j in range(N):
            k = own[t, j]
            if k >= 0 and alive[t, j]:
                p = float(P[t, j, j, k])
                if jobs:
                    img[j, t] = np.array(temperature_rgb(LETTER_RGB[letters[k]], p)) / 255.0
                else:
                    img[j, t] = np.array(to_rgb(colour[k])) * (0.35 + 0.65 * p)
    shown = [a for a in range(N) if alive[:, a].any()]
    panels = sorted(set(np.linspace(0, T - 1, MATRIX_PANELS).round().astype(int).tolist()))
    fig = plt.figure(figsize=(12, 9), dpi=110)
    gs = fig.add_gridspec(3, len(panels), height_ratios=[1.1, 0.8, 1.4])
    ax = fig.add_subplot(gs[0, :])
    ax.imshow(img[shown], aspect='auto', interpolation='nearest')
    ax.set_yticks(range(len(shown)), ['agent %d' % a for a in shown])
    ax.set_xlabel('step t')
    ax.set_title('Job over time per agent (own row argmax; colour strength = probability, grey = uncertain; '
                 'dark = absent)' if jobs else
                 'Role over time per agent (own row argmax; brightness = probability; dark = absent)')
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(np.arange(T), D, color='#f97316', lw=1.4)
    ax2.set_xlim(0, T - 1)
    ax2.set_ylabel('D_t')
    ax2.set_title('Consensus disagreement D_t (JS between connected copies; 0 = full agreement)')
    ax2.grid(alpha=0.3)
    for c, t in enumerate(panels):
        a = fig.add_subplot(gs[2, c])
        grid = np.ones((len(shown), len(shown), 3)) * 0.12
        for r, i in enumerate(shown):
            for q, j in enumerate(shown):
                row = P[t, i, j]
                if np.isfinite(row).all():
                    k = int(row.argmax())
                    if jobs:                                # letter, its probability underneath, temperature colour
                        fill = temperature_rgb(LETTER_RGB[letters[k]], float(row[k]))
                        grid[r, q] = np.array(fill) / 255.0
                        txt = tuple(c / 255.0 for c in ink(fill))
                        a.text(q, r - 0.08, letters[k], ha='center', va='center', fontsize=9, color=txt,
                               fontweight='bold')
                        a.text(q, r + 0.28, '%.2f' % row[k], ha='center', va='center', fontsize=5.5, color=txt)
                        if letters[k] == 'S':
                            a.add_patch(plt.Rectangle((q - 0.48, r - 0.48), 0.96, 0.96, fill=False, ec='#9ca3af',
                                                      lw=0.6))
                    else:
                        grid[r, q] = to_rgb(colour[k])
                        a.text(q, r, letters[k], ha='center', va='center', fontsize=9, color='black')
        a.imshow(grid, interpolation='nearest')
        a.set_xticks(range(len(shown)), [str(j) for j in shown], fontsize=7)
        a.set_yticks(range(len(shown)), [str(i) for i in shown], fontsize=7)
        a.set_title('t = %d' % t, fontsize=9)
        if c == 0:
            a.set_ylabel('copy of agent i', fontsize=8)
        a.set_xlabel('agent j', fontsize=8)
    legend = '   '.join('%s = %s' % (letters[k], names[k]) for k in range(m))
    fig.suptitle('Strategy matrix  %s  step %s  (test scene #%d)\n%s' % (prefix, '{:,}'.format(int(step)), scenario_id,
                                                                        legend), fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / (prefix + '.png'))
    plt.close(fig)
    return [prefix + '.csv', prefix + '.png']


def test_scene(cfg):
    """The fixed test scene of the strategy matrix (also used for the exported GIFs)."""
    from dycon.env.scenario import load_set
    return load_set(cfg.evaluation.val_set)[int(cfg.assumptions.strategy_scenario)]


def policy_gif(weights_dir, out_path):
    """Dashboard-style GIF of the policy in ``weights_dir`` on the test scene; returns the return."""
    from dycon.config import load_run_config
    from dycon.dashboard import _save_gif, rollout_frames
    cfg = load_run_config(Path(weights_dir) / 'effective_config.yaml')
    cfg.device = 'cpu'
    frames, total = rollout_frames(cfg, str(weights_dir), test_scene(cfg))
    _save_gif(frames, str(out_path), fps=cfg.dashboard.fps, loop=True)
    return total


def run_training_export(root, runs, steps, out_dir, report=None):
    """Write every file of one training-dashboard export into ``out_dir`` (see the module docstring).

    Args:
        root: Launch folder ``results/<TAG>``.
        runs: Selected run ids (``dycon/seed1001``, ...).
        steps: Selected strategy steps (ints); a step not recorded for a run is skipped (listed in the manifest).
        out_dir: Output folder (created).
        report: Optional ``report(done, total, message)`` progress callback.
    """
    from dycon.dashboard import find_runs
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = report or (lambda *a: None)
    known = dict(find_runs(root))
    runs = [r for r in runs if r in known]
    from dycon.strategy import load_index
    jobs = [('reward', None, None)]
    skipped = []
    for r in runs:
        have = set(load_index(known[r]))
        for s in steps:
            (jobs if s in have else skipped).append(('strategy', r, s) if s in have else
                                                    dict(run=r, step=s, reason='no strategy recording at this step'))
        jobs += [('gif_first', r, None), ('gif_end', r, None)]
    files = []
    plt = _plt()
    for n, (kind, r, s) in enumerate(jobs):
        report(n, len(jobs), '%s %s %s' % (kind, r or '', s or ''))
        try:
            if kind == 'reward':
                files += reward_export(root, out_dir, plt)
                continue
            method, seed = run_parts(r)
            base = '%s_seed%s' % (method, seed)
            if kind == 'strategy':
                files += strategy_export(known[r], s, out_dir, 'strategy_%s_step%09d' % (base, s), plt)
            elif kind == 'gif_first':
                ck = checkpoints(known[r])
                if not ck:
                    skipped.append(dict(run=r, item='first policy GIF', reason='no checkpoint'))
                    continue
                name = 'policy_first_%s_step%09d.gif' % (base, ck[0][0])
                policy_gif(ck[0][1], out_dir / name)
                files.append(name)
            else:
                label, step, d = best_policy(known[r])
                if d is None:
                    skipped.append(dict(run=r, item='end-of-training GIF', reason='no checkpoint'))
                    continue
                name = 'policy_%s_%s_step%s.gif' % (label, base, '%09d' % step if step is not None else 'unknown')
                policy_gif(d, out_dir / name)
                files.append(name)
        except Exception as error:                            # one failing item never stops the export
            skipped.append(dict(run=r, item=kind, step=s, reason=repr(error)))
    manifest = dict(kind='training_dashboard', launch=str(root), created=datetime.now().isoformat(timespec='seconds'),
                    runs=runs, steps=list(steps), files=files, skipped=skipped,
                    test_scene='val set #assumptions.strategy_scenario (same scene as the strategy matrix)')
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    report(len(jobs), len(jobs), 'done')
    return manifest


def _write_status(out_dir, **status):
    tmp = Path(out_dir) / 'status.json.tmp'
    tmp.write_text(json.dumps(dict(status, updated=time.time())))
    os.replace(tmp, Path(out_dir) / 'status.json')


def _training_worker(root, runs, steps, out_dir):
    """Separate process: nice 10, one CPU thread, so the export never slows the training."""
    try:
        os.nice(10)
    except OSError:
        pass
    import torch
    torch.set_num_threads(1)
    try:
        manifest = run_training_export(root, runs, steps, out_dir,
                                       lambda d, t, msg: _write_status(out_dir, state='running', done=d, total=t,
                                                                       message=msg))
        _write_status(out_dir, state='done', done=1, total=1, message='saved to %s' % out_dir,
                      files=manifest['files'], skipped=manifest['skipped'])
    except Exception as error:                                # pragma: no cover - reported to the page
        _write_status(out_dir, state='failed', done=0, total=1, message=repr(error))


def start_training_export(root, runs, steps):
    """Start an export in a background process; returns its id (the folder name under ``<root>/exports``)."""
    import multiprocessing
    out_dir = Path(root) / 'exports' / stamp()
    while out_dir.exists():
        time.sleep(1)
        out_dir = Path(root) / 'exports' / stamp()
    out_dir.mkdir(parents=True)
    _write_status(out_dir, state='starting', done=0, total=1, message='starting')
    proc = multiprocessing.get_context('spawn').Process(target=_training_worker,
                                                        args=(str(root), list(runs), list(steps), str(out_dir)),
                                                        daemon=False)
    proc.start()
    return out_dir.name


def export_status(root, export_id):
    """Progress of one export (None if unknown)."""
    if not export_id or os.path.basename(export_id) != export_id:
        return None
    path = Path(root) / 'exports' / export_id / 'status.json'
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    data['folder'] = str(path.parent)
    return data


# ----------------------------------------------------------------------------------------------- eval board
def group_key(e):
    """Same grouping as the eval page: ``TAG / label (sensing)``."""
    return '%s / %s (%s)' % (e['tag'], e['label'], e.get('sensing') or 'mode ' + str(e['obs_mode']))


def run_stats(items, m):
    """Run row of the page: mean +- sample std over the seeds of their per-seed means."""
    v = [e['metrics'][m]['mean'] for e in items if e['metrics'][m]['mean'] is not None]
    if not v:
        return None, None, 0
    mean = sum(v) / len(v)
    std = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return mean, std, len(v)


def _fmt(v, d=3):
    return '-' if v is None else ('%.1f' % v if abs(v) >= 100 else '%.*f' % (d, v))


def training_curves_export(logdir, sel, groups, order, colour, out_dir, plt):
    """``training_curves.png`` / ``.csv``: ONE graph, the Val reward during training of every selected run (user, 2026-12-01).

    Per run (box-plot group): the seeds are aligned on their common checkpoints (truncated to the shortest); the line
    is the mean, the band +/- one std; one circle at the run's mean best policy (mean best step, mean best score of
    the seeds, :func:`dycon.eval_dashboard.training_curve`). Same colours as the box plots, legend with the number of
    seeds. Returns the file names (none if no seed has a history).
    """
    from dycon.eval_dashboard import training_curve
    runs = []
    for g in order:
        cs = [c for c in (training_curve(logdir, e['id']) for e in groups[g]) if c]
        if not cs:
            continue
        n = min(len(c['steps']) for c in cs)
        steps = np.array(cs[0]['steps'][:n])
        v = np.array([c['val'][:n] for c in cs])
        mean, std = v.mean(0), (v.std(0, ddof=1) if len(cs) > 1 else np.zeros(n))
        b = [c for c in cs if c['best_step'] is not None and c['best_score'] is not None]
        best = (float(np.mean([c['best_step'] for c in b])), float(np.mean([c['best_score'] for c in b]))) if b else None
        runs.append((g, len(cs), steps, mean, std, best))
    if not runs:
        return []
    with open(out_dir / 'training_curves.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'n_seeds', 'env_steps', 'mean', 'std', 'row'])
        for g, ns, steps, mean, std, best in runs:
            for x, m, s in zip(steps, mean, std):
                w.writerow([g, ns, int(x), '%.6g' % m, '%.6g' % s, 'curve'])
            if best:
                w.writerow([g, ns, int(round(best[0])), '%.6g' % best[1], '', 'mean_best'])
    fig, ax = plt.subplots(figsize=(12, 6), dpi=120)
    for g, ns, steps, mean, std, best in runs:
        x = steps / 1e6
        ax.fill_between(x, mean - std, mean + std, color=colour[g], alpha=0.18, lw=0)
        ax.plot(x, mean, color=colour[g], lw=2, label='%s (%d seed%s)' % (g, ns, '' if ns == 1 else 's'))
        if best:
            ax.plot([best[0] / 1e6], [best[1]], 'o', ms=7, color=colour[g], mec='white', mew=1.4, zorder=5)
    ax.plot([], [], 'o', ms=7, color='grey', mec='white', label='mean best policy (mean step, mean score)')
    ax.set_xlabel('environment steps (millions)')
    ax.set_ylabel('Val reward (greedy, Val scenarios)')
    ax.set_title('Val reward during training: mean ± std over seeds per run', fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(out_dir / 'training_curves.png')
    plt.close(fig)
    return ['training_curves.csv', 'training_curves.png']


def export_evals(logdir, ids, boxmode='boxrun', out_dir=None, order=None):
    """Box plots of every metric, the comparison table and the training curves of the selected evaluations; returns the manifest.

    ``order``: run tags in the wanted order of the boxes, table rows and legend (``dycon4.eval_groups --order input``,
    e.g. growing observation radius); tags not listed follow alphabetically. None = alphabetical (the page's Save).
    """
    from dycon.eval_dashboard import episode_values, find_evals
    from dycon.eval_metrics import LABELS, METRICS, SHORT
    logdir = Path(logdir)
    sel = [e for e in find_evals(logdir) if e['id'] in set(ids)]
    if not sel:
        raise ValueError('no evaluation selected')
    out_dir = Path(out_dir) if out_dir else logdir / 'exports' / ('eval_' + stamp())
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {}
    for e in sel:
        groups.setdefault(group_key(e), []).append(e)
    if order:
        rank = {tag: k for k, tag in enumerate(order)}
        order = sorted(groups, key=lambda g: (rank.get(groups[g][0]['tag'], len(rank)), g))
    else:
        order = sorted(groups)
    for g in order:
        groups[g].sort(key=lambda e: e['seed'] or 0)
    files = []
    # Comparison table.
    header = ['row', 'run / seed', 'mode', 'ckpt_step', 'N']
    for m in METRICS:
        header += ['%s_mean' % m, '%s_std' % m, '%s_ci95_lo' % m, '%s_ci95_hi' % m]
    header.append('evaluated')
    rows, cells, kinds = [], [], []
    for g in order:
        items = groups[g]
        r = ['run', '%s (%d seed(s))' % (g, len(items)), items[0]['obs_mode'], '', '']
        c = [r[1], str(items[0]['obs_mode']), '', '']
        for m in METRICS:
            mean, std, _ = run_stats(items, m)
            r += [mean, std, '', '']
            c.append('-' if mean is None else '%s ± %s' % (_fmt(mean), _fmt(std)))
        rows.append(r + [''])
        cells.append(c)
        kinds.append('run')
        for e in items:
            r = ['seed', e['run'], e['obs_mode'], e['checkpoint_step'], e['episodes']]
            c = ['   ' + str(e['run']), str(e['obs_mode']), '{:,}'.format(e['checkpoint_step'] or 0), str(e['episodes'])]
            for m in METRICS:
                x = e['metrics'][m]
                ci = x.get('ci95') or [None, None]
                r += [x['mean'], x['std'], ci[0], ci[1]]
                s = '-' if x['mean'] is None else '%s ± %s' % (_fmt(x['mean']), _fmt(x['std']))
                if ci[0] is not None:
                    s += '\n[%s, %s]' % (_fmt(ci[0]), _fmt(ci[1]))
                c.append(s)
            rows.append(r + [(e.get('evaluated_local') or '').replace('T', ' ')])
            cells.append(c)
            kinds.append('seed')
    with open(out_dir / 'table.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(['' if v is None else v for v in r])
    files.append('table.csv')
    plt = _plt()
    cols = ['run / seed', 'mode', 'ckpt step', 'N'] + [SHORT.get(m, m) for m in METRICS]
    fig_h = 1.0 + 0.42 * len(cells)
    fig, ax = plt.subplots(figsize=(max(14, 1.6 * len(cols)), fig_h), dpi=110)
    ax.axis('off')
    first = 0.24                                                # wide first column: the run / seed names
    rest = (1.0 - first - 0.045 - 0.07 - 0.045) / len(METRICS)
    tab = ax.table(cellText=cells, colLabels=cols, loc='center', cellLoc='center',
                   colWidths=[first, 0.045, 0.07, 0.045] + [rest] * len(METRICS))
    tab.auto_set_font_size(False)
    tab.set_fontsize(7)
    tab.scale(1, 2.1)
    for (r, _), cell in tab.get_celld().items():
        if r == 0 or (r > 0 and kinds[r - 1] == 'run'):
            cell.set_text_props(weight='bold')
        if r > 0 and kinds[r - 1] == 'run':
            cell.set_facecolor('#e2e8f0')
    ax.set_title('Comparison: run rows = mean ± std over seeds; seed rows = mean ± std over scenarios '
                 '[95 % bootstrap CI]', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / 'table.png')
    plt.close(fig)
    files.append('table.png')
    # Box plots, one figure per metric.
    values = {e['id']: episode_values(logdir, e['id']) or {} for e in sel}

    def clean(v):
        return [x for x in v if x is not None and math.isfinite(x)]
    colour = {g: ['#0098FF', '#f97316', '#a78bfa', '#4ade80', '#f43f5e', '#facc15', '#2dd4bf', '#e879f9'][k % 8]
              for k, g in enumerate(order)}
    for m in METRICS:
        if boxmode == 'boxseed':
            boxes = [('%s s%s' % (e['tag'], e['seed']), g, clean(values[e['id']].get(m, [])))
                     for g in order for e in groups[g]]
        else:
            boxes = [(g, g, clean([v for e in groups[g] for v in values[e['id']].get(m, [])])) for g in order]
        boxes = [b for b in boxes if b[2]]
        if not boxes:
            continue
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(boxes) + 2), 5), dpi=110)
        bp = ax.boxplot([b[2] for b in boxes], whis=1.5, showmeans=True, patch_artist=True, widths=0.55,
                        meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=6),
                        medianprops=dict(color='black', lw=2), flierprops=dict(marker='o', markersize=3, alpha=0.4))
        for patch, b in zip(bp['boxes'], boxes):
            patch.set_facecolor(colour[b[1]])
            patch.set_alpha(0.55)
        for k, b in enumerate(boxes):
            ax.text(k + 1, max(b[2]), ' %s' % _fmt(float(np.median(b[2])), 2), ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(1, len(boxes) + 1), ['%s\nn = %d' % (b[0], len(b[2])) for b in boxes], fontsize=7,
                      rotation=15 if len(boxes) > 3 else 0)
        ax.set_title('%s  (%s; label: median)' % (LABELS.get(m, m), 'scenarios pooled over the seeds'
                                                   if boxmode != 'boxseed' else 'per seed, over the scenarios'), fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        fig.tight_layout()
        name = 'boxplot_%s.png' % m
        fig.savefig(out_dir / name)
        plt.close(fig)
        files.append(name)
    files += training_curves_export(logdir, sel, groups, order, colour, out_dir, plt)
    manifest = dict(kind='eval_board', created=datetime.now().isoformat(timespec='seconds'), evals=[e['id'] for e in sel],
                    boxmode=boxmode, files=files, folder=str(out_dir))
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
