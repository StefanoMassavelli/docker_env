"""Manual final evaluation of a training launch (every seed at once) on a frozen test set.

Usage (inside the container, from the project root)::

    python3 -B -m dycon.evaluate --run T_run3                      # all seeds of T_run3 (find_run), S5, best_val
    python3 -B -m dycon.evaluate --run T_run3 --set D3->5 --ckpt last
    python3 -B -m dycon.evaluate --run T_run3/dycon/seed1001        # one seed only
    python3 -B -m dycon.evaluate --run T_run1 T_run3                 # launches one after the other
    python3 -B -m dycon.evaluate --list-runs                         # what can be evaluated

What one evaluation does (per seed):

* loads the checkpoint (``--ckpt best`` = ``best_val/``, chosen on Val reward only and
  never on a test set; ``last`` = newest ``checkpoints/step_*``; or a step number);
* plays the stored, frozen scenarios of the set (default S5: 1000 scenarios with 5
  fixed agents), each once, 145 steps, greedy (epsilon = 0), no updates, no rendering,
  no strategy replay (the policy GIF below is one separate episode, after the evaluation);
* the observation mode is the one the run was trained in (read from its saved
  config); ``--obs-mode`` different from it is refused.

All seeds of a launch run at the same time, one process each (as ``dycon.run_seeds``,
under NVIDIA MPS on CUDA), with one progress bar per seed. Several launches are
evaluated one after the other.

Outputs of one seed, in ``<run>/evals/<set>_<ckpt>_<YYYYmmdd-HHMMSS>/``:

* ``eval.json``     run id, method, seed, set, checkpoint label and step, observation
                    mode, local date-time with time zone, N, the per-episode rewards and,
                    per metric, mean / std / variance / median / min / max / 95 % bootstrap
                    CI of the mean (see docs/eval_metrics.md);
* ``episodes.csv``  one row per scenario;
* ``final_eval_hist.png`` / ``.pdf``  histogram of the episodic rewards;
* ``final_eval_metrics.png`` / ``.pdf`` one histogram panel per task metric;
* one summary line printed and appended to the run's training log.

The launch also gets ``results/<TAG>/evals/<set>_<ckpt>_<timestamp>.json`` with the
per-seed means and their mean +/- std over seeds.

Only when the final evaluation runs, ``results/<TAG>/dashboard/`` also gets:

* ``<method>_seed<N>/best_policy.gif`` (``policy_last.gif`` / ``policy_step<N>.gif`` for other
  checkpoints): the evaluated policy, greedy, on one fixed stored scenario
  (``assumptions.final_eval_gif_set`` #``final_eval_gif_index`` = S5 #0, 145 steps), the same for every
  seed and run; replaced at every evaluation; ``--no_gif`` skips it (visual only, never selects anything);
* ``final_eval_<set>_<ckpt>_<timestamp>.png``: one image with only the metric tables (per seed
  mean +/- std and the mean +/- std over seeds; per seed 95 % CI of the mean).
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from dycon import paths

RESULTS = paths.results_root('dycon')
TEST_SETS = ('S5', 'S3', 'S4', 'D3to5', 'D5to3', 'Dvar',
             'S5_inv2', 'S5_inv3',   # 2 / 3 simultaneous invaders (dycon/scenarios_multi_invader.py; 2026-12-02)
             'S5_scarce', 'S5_scarce_inv2', 'S5_scarce_inv3')   # 4 resources, back after 15 steps (dycon/scenarios_scarce.py; 2027-01-01)
SET_ALIASES = {'D3->5': 'D3to5', 'D5->3': 'D5to3', 'd3->5': 'D3to5', 'd5->3': 'D5to3'}
REWARD = 'reward'


# =============================================================================
# Runs and checkpoints
# =============================================================================

def set_name(name):
    """Canonical stored-set name (``D3->5`` -> ``D3to5``); refuses sets that are not test sets."""
    name = SET_ALIASES.get(name, name)
    if name not in TEST_SETS:
        raise SystemExit('unknown evaluation set %r; choose one of %s' % (name, ', '.join(TEST_SETS)))
    return name


def launch_root(spec, results):
    """``results`` if it holds the tag of ``spec``, else the folder :func:`dycon.paths.find_run` finds it in."""
    tag = spec.strip('/').split('/')[0]
    if (Path(results) / tag).is_dir():
        return Path(results)
    found = paths.find_run(tag)
    return found.parent if found else Path(results)


def seed_runs(spec, results=RESULTS):
    """Run directories selected by ``spec``.

    Args:
        spec: ``TAG`` (every method / seed of ``results/TAG``) or ``TAG/method/seedN`` (one run).
        results: Results folder (a tag not in it is looked up with :func:`dycon.paths.find_run`).

    Returns:
        List of ``(run_id, path)``, ``run_id = TAG/method/seedN``.
    """
    from dycon.dashboard import find_runs
    results = launch_root(spec, results)
    path = Path(results) / spec
    if not path.is_dir():
        raise SystemExit('no run %r under %s (see --list-runs)' % (spec, results))
    if (path / 'effective_config.yaml').exists():
        return [(spec.strip('/'), path)]
    runs = [('%s/%s' % (spec.strip('/'), rid), p) for rid, p in find_runs(path)]
    if not runs:
        raise SystemExit('%s holds no training run (no effective_config.yaml below it)' % path)
    return runs


def latest_tag(results=RESULTS):
    """Tag of the newest launch (the last training), or None."""
    from dycon.dashboard import latest_launch
    tag, _ = latest_launch(results)
    return tag


WEIGHT_FILES = ('agent.th', 'mac.th')   # DyCon agent / COPA-based baselines (copa, aqmix*, copa_without_vi)


def checkpoint_dir(run, ckpt):
    """``(path, step, label)`` of the checkpoint ``ckpt`` (best | last | step number) of a run."""
    run = Path(run)
    steps = sorted(int(p.name.split('_')[1]) for p in (run / 'checkpoints').glob('step_*') if p.is_dir())
    if ckpt == 'best':
        path = run / 'best_val'
        if not any((path / f).exists() for f in WEIGHT_FILES):
            raise SystemExit('%s has no best_val/ checkpoint yet (no Val evaluation finished)' % run)
        try:
            step = int(json.loads((run / 'best_val.json').read_text())['step'])
        except (OSError, ValueError, KeyError, TypeError):
            step = None
        return path, step, 'best'
    if ckpt == 'last':
        if not steps:
            raise SystemExit('%s has no checkpoints/' % run)
        return run / 'checkpoints' / ('step_%09d' % steps[-1]), steps[-1], 'last'
    try:
        step = int(ckpt)
    except ValueError:
        raise SystemExit('--ckpt must be best, last or a step number, not %r' % ckpt)
    path = run / 'checkpoints' / ('step_%09d' % step)
    if not path.is_dir():
        raise SystemExit('%s has no checkpoint at step %d (available: %s)' % (run, step, steps[-5:]))
    return path, step, 'step%d' % step


def finished_checkpoints(run):
    """Steps of the complete checkpoints of a run, ascending (the trainer copies ``effective_config.yaml``
    into a checkpoint last, so a checkpoint being written right now is left out)."""
    ck = Path(run) / 'checkpoints'
    return sorted(int(p.name.split('_')[1]) for p in ck.glob('step_*')
                  if (p / 'effective_config.yaml').exists() and any((p / f).exists() for f in WEIGHT_FILES)) \
        if ck.is_dir() else []


def best_checkpoint(run):
    """``(path, step)`` of the best-on-Val checkpoint of a run, or None while there is none.

    The step comes from ``best_val.json``; its ``checkpoints/step_<step>/`` copy is preferred because it is
    never rewritten (``best_val/`` is replaced by the trainer whenever Val improves), so it is safe to read
    while the run is still training. Falls back to ``best_val/``.
    """
    run = Path(run)
    try:
        step = int(json.loads((run / 'best_val.json').read_text())['step'])
    except (OSError, ValueError, KeyError, TypeError):
        step = None
    if step is not None and step in finished_checkpoints(run):
        return run / 'checkpoints' / ('step_%09d' % step), step
    if any((run / 'best_val' / f).exists() for f in WEIGHT_FILES) and (run / 'best_val' / 'effective_config.yaml').exists():
        return run / 'best_val', step
    return None


def run_config(run, ckpt_path=None):
    """Saved configuration of a run (checkpoint copy first, else the run's own)."""
    from dycon.config import load_run_config
    for p in ([Path(ckpt_path)] if ckpt_path else []) + [Path(run)]:
        if (p / 'effective_config.yaml').exists():
            return load_run_config(p / 'effective_config.yaml')
    raise SystemExit('%s has no effective_config.yaml' % run)


def list_runs(results=RESULTS):
    """One row per seed run under ``results``: id, method, seed, mode, steps, start, status, best Val."""
    import yaml
    from dycon import runmeta
    from dycon.config import METHODS, sensing_label
    from dycon.dashboard import find_runs
    from dycon.progress import read_progress
    rows = []
    for launch in sorted(p for p in Path(results).iterdir() if p.is_dir()):
        for rid, path in find_runs(launch):
            try:
                cfg = yaml.safe_load((path / 'effective_config.yaml').read_text()) or {}
            except (OSError, ValueError):
                cfg = {}
            if cfg.get('method') not in METHODS or 'obs' not in cfg:
                continue                      # older toolkit layouts: not loadable by this evaluator
            prog = read_progress(path) or {}
            meta = runmeta.read(path) or runmeta.read(launch) or {}
            try:
                best = json.loads((path / 'best_val.json').read_text())
            except (OSError, ValueError):
                best = {}
            status = 'completed' if (path / 'completed.json').exists() else meta.get('status', '?')
            rows.append(dict(id='%s/%s' % (launch.name, rid), method=cfg.get('method', '?'),
                             seed=cfg.get('seed', '?'), obs_mode=(cfg.get('obs') or {}).get('mode', 'A'),
                             sensing=sensing_label(cfg),
                             steps=prog.get('step'), start=meta.get('start_local', '-'), status=status,
                             best_val=best.get('score')))
    return rows


def print_runs(rows):
    """Print :func:`list_runs` as a table."""
    if not rows:
        print('no training runs under %s' % RESULTS)
        return
    w = max(len(r['id']) for r in rows)
    print('%-*s %-16s %6s %-30s %10s  %-25s %-10s %8s' % (w, 'id', 'method', 'seed', 'sensing', 'steps', 'start',
                                                         'status', 'bestVal'))
    for r in rows:
        print('%-*s %-16s %6s %-30s %10s  %-25s %-10s %8s' % (
            w, r['id'], r['method'], r['seed'], r.get('sensing', r['obs_mode']),
            '-' if r['steps'] is None else '{:,}'.format(r['steps']), r['start'], r['status'],
            '-' if r['best_val'] is None else '%.2f' % r['best_val']))
    print('\nEvaluate a whole launch (all seeds at once): python3 -B -m dycon.evaluate --run TAG')


# =============================================================================
# Statistics and figures
# =============================================================================

def describe(values, resamples, seed):
    """Mean, std, variance (ddof 1), standard error, median, min, max and 95 % bootstrap CI of the mean.

    NaN values are dropped (``n`` counts the rest). The bootstrap uses ``resamples``
    resamples with a fixed ``seed``, so the interval is reproducible.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n == 0:
        return dict(n=0, mean=None, std=None, var=None, se=None, median=None, min=None, max=None, ci95=[None, None])
    var = float(v.var(ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    means = []
    chunk = max(1, 2_000_000 // n)
    left = int(resamples)
    while left > 0:
        k = min(chunk, left)
        means.append(v[rng.integers(0, n, (k, n))].mean(1))
        left -= k
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return dict(n=n, mean=float(v.mean()), std=math.sqrt(var), var=var, se=math.sqrt(var / n), median=float(np.median(v)),
                min=float(v.min()), max=float(v.max()), ci95=[float(lo), float(hi)])


def _style(plt):
    """Clean, paper-column style (small fonts, no top / right spines)."""
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})


def hist_panel(ax, values, label, bins, colour='#2563eb', title=None):
    """Histogram + mean line + mean +/- 1 std band on one axis; mean, std and N in the panel title."""
    from matplotlib.ticker import MaxNLocator
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    ax.set_xlabel(label)
    ax.set_ylabel('scenarios')
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if v.size == 0:
        ax.set_title((title + '\n' if title else '') + 'no data', fontsize=7.5)
        return
    mean, std = float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0
    ax.axvspan(mean - std, mean + std, color=colour, alpha=0.13, lw=0, label='mean $\\pm$ 1 std')
    uniq = np.unique(v)
    if uniq.size <= bins and np.allclose(uniq, np.round(uniq)):   # integer counts: one bar per value
        edges = np.arange(uniq.min() - 0.5, uniq.max() + 1.5)
    else:
        edges = bins
    ax.hist(v, bins=edges, color=colour, alpha=0.85, edgecolor='white', linewidth=0.4)
    ax.axvline(mean, color='#111827', lw=1.1, label='mean')
    stats = 'mean %.3g   std %.3g   N %d' % (mean, std, v.size)
    ax.set_title((title + '\n' if title else '') + stats, fontsize=7.5)


def save_reward_hist(rewards, out, bins, title):
    """``final_eval_hist.png`` / ``.pdf`` (episodic reward)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _style(plt)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    hist_panel(ax, rewards, 'episodic reward (M1)', bins, title=title)
    ax.legend(loc='best', fontsize=6.5, frameon=True, framealpha=0.85, edgecolor='none')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(Path(out) / ('final_eval_hist.' + ext), dpi=200)
    plt.close(fig)


# =============================================================================
# One seed (child process)
# =============================================================================

def write_progress(out, done, total, reward, started, phase):
    """``progress.json`` read by the launcher's progress bars (step = episodes done)."""
    data = dict(step=done, total_steps=total, reward=reward, elapsed=time.time() - started, phase=phase,
                best_val=None, updated_at=time.time())
    tmp = Path(out) / 'progress.json.tmp'
    tmp.write_text(json.dumps(data))
    tmp.replace(Path(out) / 'progress.json')


def policy_gif_path(run, ckpt_label, method, seed):
    """``results/<TAG>/dashboard/<method>_seed<N>/best_policy.gif`` (or ``policy_<ckpt>.gif``)."""
    name = 'best_policy.gif' if ckpt_label == 'best' else 'policy_%s.gif' % ckpt_label
    return Path(run).parents[1] / 'dashboard' / ('%s_seed%d' % (method, int(seed))) / name


def save_policy_gif(cfg, weights_dir, out_path):
    """Render the policy in ``weights_dir`` (greedy, CPU) on the fixed scenario of the assumptions.

    Visual only. Returns ``(path, scenario description)``, or ``(None, error text)``: a rendering problem never
    fails the evaluation.
    """
    import copy
    try:
        from dycon.config import validate
        from dycon.dashboard import _save_gif, rollout_frames
        from dycon.env.scenario import load_set
        a = cfg.assumptions
        set_, index = str(a.final_eval_gif_set), int(a.final_eval_gif_index)
        scenario = load_set(set_)[index]
        run_cfg = copy.deepcopy(cfg)
        run_cfg.device = 'cpu'
        validate(run_cfg)
        frames, total = rollout_frames(run_cfg, str(weights_dir), scenario)
        _save_gif(frames, out_path, fps=cfg.dashboard.fps, loop=True)
        return Path(out_path), '%s #%d (%d steps, return %.2f)' % (set_, index, run_cfg.env.max_steps, total)
    except Exception as error:                                        # pragma: no cover - reported, not raised
        return None, repr(error)


def evaluate_seed(run, run_id, ckpt, set_, episodes, out, obs_mode=None, device=None, n_envs=None, gif=True):
    """Evaluate one seed run and write every output (see module docstring).

    Returns:
        The ``eval.json`` dict.
    """
    import torch
    from dycon import runmeta
    from dycon.config import validate
    from dycon.env.scenario import load_set
    from dycon.evaluate import evaluate_scenarios
    from dycon.config import sensing_label
    from dycon.eval_metrics import (METRICS, SPLIT_METRICS, episode_counts, metric_labels, pooled_success_rate,
                                    save_metric_hists)
    started = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path, step, label = checkpoint_dir(run, ckpt)
    cfg = run_config(run, path)
    if obs_mode and obs_mode != cfg.obs.mode:
        raise SystemExit('%s was trained in observation mode %s; refusing to evaluate it in mode %s'
                         % (run_id, cfg.obs.mode, obs_mode))
    if device:
        cfg.device = device
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        cfg.device = 'cpu'
    validate(cfg)
    a = cfg.assumptions
    print('Final evaluation of %s: checkpoint %s (step %s), set %s, %d episodes, mode %s, device %s'
          % (run_id, label, step, set_, episodes, cfg.obs.mode, cfg.device), flush=True)
    print('Assumptions: eval_bootstrap_resamples = %d, eval_bootstrap_seed = %d, eval_hist_bins = %d'
          % (a.eval_bootstrap_resamples, a.eval_bootstrap_seed, a.eval_hist_bins), flush=True)
    scenarios = load_set(set_)
    if episodes > len(scenarios):
        raise SystemExit('set %s has only %d stored scenarios (asked for %d)' % (set_, len(scenarios), episodes))
    scenarios = scenarios[:episodes]
    from dycon.scenarios_multi_invader import set_env_for
    set_env_for(cfg, scenarios)                          # invader count and scarce resources of the set
    paths.setup()
    from dycon.env.vec_env import VecEnv
    from dycon.methods import build, dims_from_obs
    venv = VecEnv(cfg, n_envs or cfg.evaluation.n_envs, cfg.seed)        # before CUDA is initialised
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    method = build(cfg, dims_from_obs(venv.reset(), cfg), train=False)
    method.load_for_eval(path)
    write_progress(out, 0, episodes, None, started, 'evaluating')

    def on_chunk(rows):
        """Progress bar update after every batch of parallel episodes."""
        write_progress(out, len(rows), episodes, float(np.mean([r['M1_reward'] for r in rows])), started,
                       'evaluating')

    tag = dict(run=run_id, method=cfg.method, seed=cfg.seed, checkpoint=label, checkpoint_step=step,
               obs_mode=cfg.obs.mode)
    rows = evaluate_scenarios(method, venv, scenarios, cfg, tag, on_chunk=on_chunk, extra=episode_counts)
    venv.close()
    with (out / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        r[REWARD] = r['M1_reward']
    stats = {m: describe([r[m] for r in rows], a.eval_bootstrap_resamples, a.eval_bootstrap_seed)
             for m in METRICS + SPLIT_METRICS}
    if 'heading_flip_rate' in rows[0]:            # mode B diagnostic (not plotted)
        stats['heading_flip_rate'] = describe([r['heading_flip_rate'] for r in rows], a.eval_bootstrap_resamples,
                                              a.eval_bootstrap_seed)
    now = time.time()
    tz = runmeta.zone_name(cfg)
    local, utc = runmeta.stamps(now, tz)
    result = dict(run=run_id, run_dir=str(run), method=cfg.method, seed=cfg.seed, set=set_, checkpoint=label,
                  checkpoint_step=step, checkpoint_dir=str(path), obs_mode=cfg.obs.mode, sensing=sensing_label(cfg),
                  episodes=len(rows),
                  episode_steps=cfg.env.max_steps, epsilon=0.0, T_r=cfg.consensus.T_r_end,
                  evaluated_local=local, timezone=tz, evaluated_utc=utc, duration_s=now - started,
                  bootstrap=dict(resamples=a.eval_bootstrap_resamples, seed=a.eval_bootstrap_seed),
                  metrics=stats, metric_labels=metric_labels(),
                  defense_success_rate_pooled=pooled_success_rate(rows),
                  eval_dir=str(out), episode_rewards=[r[REWARD] for r in rows],
                  per_episode={m: [r[m] for r in rows] for m in METRICS + SPLIT_METRICS if m != REWARD})
    result = clean_json(result)
    (out / 'eval.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    title = '%s  %s  (%s, step %s)' % (run_id, set_, label, '-' if step is None else '{:,}'.format(step))
    save_reward_hist(result['episode_rewards'], out, a.eval_hist_bins, title)
    save_metric_hists(rows, out, a.eval_hist_bins, title)
    line = summary_line(result)
    print(line, flush=True)
    log = Path(run).parents[1] / 'logs' / ('%s-seed%d.log' % (cfg.method, cfg.seed))
    if log.parent.is_dir():
        with log.open('a') as f:
            f.write(line + '  -> ' + str(out) + '\n')
    if gif:
        target = policy_gif_path(run, label if label in ('best', 'last') else 'step%s' % step, cfg.method, cfg.seed)
        print('Rendering the policy GIF (%s #%d) ...' % (a.final_eval_gif_set, a.final_eval_gif_index), flush=True)
        gif_path, info = save_policy_gif(cfg, path, target)
        if gif_path is None:
            print('WARNING: policy GIF not written (%s)' % info, flush=True)
        else:
            print('Policy GIF: %s  [%s]' % (gif_path, info), flush=True)
            result.update(policy_gif=str(gif_path), policy_gif_scenario=info)
            (out / 'eval.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    write_progress(out, len(rows), episodes, stats[REWARD]['mean'], started, 'done')
    (out / 'completed.json').write_text(json.dumps(dict(finished=local)) + '\n')
    return result


def clean_json(value):
    """Plain-JSON copy: numpy scalars to Python numbers, NaN / inf to None."""
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def summary_line(result):
    """One-line summary of an evaluation (console + run log)."""
    r = result['metrics'][REWARD]
    return ('[final-eval] %s  set %s  ckpt %s (step %s)  mode %s  N %d  reward %.3f +/- %.3f  '
            '(median %.3f, min %.3f, max %.3f, 95%% CI [%.3f, %.3f])  %s'
            % (result['run'], result['set'], result['checkpoint'], result['checkpoint_step'], result['obs_mode'],
               r['n'], r['mean'], r['std'], r['median'], r['min'], r['max'], r['ci95'][0], r['ci95'][1],
               result['evaluated_local']))


# =============================================================================
# Launch level (parent process)
# =============================================================================

def stamp():
    """Timestamp used in output folder names."""
    return time.strftime('%Y%m%d-%H%M%S')


def evaluate_launch(spec, ckpt, set_, episodes, obs_mode=None, device=None, n_envs=None, results=RESULTS,
                    mps=True, printer=None, poll=2.0, gif=True, max_parallel=None):
    """Evaluate every seed of ``spec`` in parallel (one process each), at most ``assumptions.max_parallel_runs``
    of the current config at a time (user 2026-11-25; 5), or ``max_parallel`` when given (``--max_parallel``).

    Returns:
        ``(exit_code, summary dict or None)``.
    """
    from dycon.jobs import Job, run_jobs
    results = launch_root(spec, results)
    runs = seed_runs(spec, results)
    when = stamp()
    folder = '%s_%s_%s' % (set_, ckpt if ckpt in ('best', 'last') else 'step' + str(ckpt), when)
    k = 1
    while any((Path(p) / 'evals' / folder).exists() for _, p in runs):      # same second: never reuse a folder
        k += 1
        folder = '%s_%s_%s-%d' % (set_, ckpt if ckpt in ('best', 'last') else 'step' + str(ckpt), when, k)
    jobs = []
    for rid, path in runs:
        checkpoint_dir(path, ckpt)                      # fail early (missing checkpoint) before starting anything
        cfg = run_config(path)
        if obs_mode and obs_mode != cfg.obs.mode:
            raise SystemExit('%s was trained in observation mode %s; refusing to evaluate it in mode %s'
                             % (rid, cfg.obs.mode, obs_mode))
        out = Path(path) / 'evals' / folder
        cmd = [sys.executable, '-B', '-u', '-m', 'dycon.final_eval', '--one', str(path), '--run-id', rid,
               '--ckpt', str(ckpt), '--set', set_, '--episodes', str(episodes), '--out', str(out)]
        for flag, value in (('--obs-mode', obs_mode), ('--device', device), ('--n_envs', n_envs)):
            if value is not None:
                cmd += [flag, str(value)]
        if not gif:
            cmd.append('--no_gif')
        jobs.append(Job(name=rid, cmd=cmd, out=out, log=out / 'eval.log', total_steps=episodes))
    from dycon.config import load
    parallel = int(max_parallel or load().assumptions.get('max_parallel_runs', 0) or 0) or len(jobs)
    print('Final evaluation: %d run(s) of %s, at most %d at a time, set %s, checkpoint %s, %d episodes each'
          % (len(jobs), spec, min(parallel, len(jobs)), set_, ckpt, episodes), flush=True)
    use_mps = mps and (device or run_config(runs[0][1]).device) == 'cuda'
    code = run_jobs(jobs, parallel, ['0'], poll, None, cwd=str(paths.ROOT), mps=use_mps, printer=printer)
    done = []
    for job in jobs:
        try:
            done.append(json.loads((Path(job.out) / 'eval.json').read_text()))
        except (OSError, ValueError):
            print('FAILED: %s (see %s)' % (job.name, job.log), flush=True)
    if not done:
        return code or 1, None
    summary = launch_summary(done)
    tag_dir = Path(results) / spec.split('/')[0]
    (tag_dir / 'evals').mkdir(exist_ok=True)
    target = tag_dir / 'evals' / (folder + '.json')
    target.write_text(json.dumps(clean_json(summary), indent=2) + '\n')
    print_summary(summary)
    print('Saved: %s' % target, flush=True)
    png = tag_dir / 'dashboard' / ('final_eval_' + folder + '.png')
    try:
        save_tables_png(summary, done, png, spec)
        print('Saved: %s' % png, flush=True)
    except Exception as error:                                        # pragma: no cover - reported, not raised
        print('WARNING: metric-table PNG not written (%r)' % error, flush=True)
    for r in done:
        if r.get('policy_gif'):
            print('Saved: %s' % r['policy_gif'], flush=True)
    return code, summary


def launch_summary(results):
    """Per-seed means of every metric and their mean +/- std over seeds."""
    from dycon.eval_metrics import METRICS
    seeds = [dict(run=r['run'], seed=r['seed'], method=r['method'], checkpoint_step=r['checkpoint_step'],
                  means={m: r['metrics'][m]['mean'] for m in METRICS},
                  stds={m: r['metrics'][m]['std'] for m in METRICS}) for r in results]
    over = {}
    for m in METRICS:
        v = np.array([s['means'][m] for s in seeds if s['means'][m] is not None], dtype=float)
        over[m] = dict(mean=float(v.mean()) if v.size else None,
                       std=float(v.std(ddof=1)) if v.size > 1 else (0.0 if v.size else None), n_seeds=int(v.size))
    first = results[0]
    return dict(set=first['set'], checkpoint=first['checkpoint'], obs_mode=first['obs_mode'],
                episodes=first['episodes'], evaluated_local=first['evaluated_local'], seeds=seeds,
                over_seeds=over, eval_dirs=[r['eval_dir'] for r in results])


def fmt(value, digits=3):
    """Number for a table cell ('-' when undefined)."""
    return '-' if value is None else '%.*f' % (digits, value)


def save_tables_png(summary, results, out, spec=''):
    """One PNG made only of the final-evaluation metric tables.

    Table 1: per seed mean +/- std over the scenarios, then the mean +/- std over seeds of the per-seed means.
    Table 2: per seed 95 % bootstrap CI of the mean. Columns: every metric plus the pooled success rate.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from dycon.eval_metrics import METRICS, SHORT
    by_run = {r['run']: r for r in results}
    cols = [SHORT.get(m, m) for m in METRICS] + ['Pooled success rate']
    rows1, rows2, names = [], [], []
    for s in summary['seeds']:
        r = by_run.get(s['run'], {})
        pooled = (r.get('defense_success_rate_pooled') or {}).get('rate')
        names.append('seed %s  (step %s)' % (s['seed'], '-' if s['checkpoint_step'] is None
                                              else '{:,}'.format(s['checkpoint_step'])))
        rows1.append(['-' if s['means'][m] is None else '%s ± %s' % (fmt(s['means'][m]), fmt(s['stds'][m]))
                      for m in METRICS] + [fmt(pooled)])
        ci = [((r.get('metrics') or {}).get(m) or {}).get('ci95') for m in METRICS]
        rows2.append(['-' if not c or c[0] is None else '[%s, %s]' % (fmt(c[0]), fmt(c[1])) for c in ci])
    o = summary['over_seeds']
    pooled = [(by_run.get(s['run'], {}).get('defense_success_rate_pooled') or {}).get('rate') for s in summary['seeds']]
    pooled = [p for p in pooled if p is not None]
    p_txt = '-' if not pooled else '%s ± %s' % (fmt(float(np.mean(pooled))),
                                                fmt(float(np.std(pooled, ddof=1)) if len(pooled) > 1 else 0.0))
    rows1.append(['-' if o[m]['mean'] is None else '%s ± %s' % (fmt(o[m]['mean']), fmt(o[m]['std'])) for m in METRICS]
                 + [p_txt])
    names1 = names + ['OVER %d SEEDS (mean ± std)' % len(summary['seeds'])]
    first = results[0] if results else {}
    mode = first.get('sensing') or summary.get('obs_mode', 'A')
    if not first.get('sensing'):
        try:
            from dycon.config import sensing_label
            mode = sensing_label(run_config(first.get('run_dir', ''), first.get('checkpoint_dir')))
        except BaseException:                                          # older eval.json without run_dir
            pass
    title = ('Final evaluation  %s   set %s   checkpoint %s   %d scenarios × %s steps per seed   mode %s   %s'
             % (spec or summary['seeds'][0]['run'].split('/')[0], summary['set'], summary['checkpoint'],
                summary['episodes'], first.get('episode_steps', 145), mode, summary.get('evaluated_local', '')))
    h1, h2 = len(names1) + 1, len(names) + 1                           # table rows incl. header
    fig = plt.figure(figsize=(3.4 + 1.9 * len(cols), 1.0 + 0.34 * (h1 + h2 + 2.4)))
    fig.suptitle(title, fontsize=10, fontweight='bold')
    grid = fig.add_gridspec(2, 1, height_ratios=[h1 + 1.2, h2 + 1.2], hspace=0.25)
    for k, (heading, body, labels, columns) in enumerate((
            ('Per scenario: mean ± std over the episodes of each seed; last row: mean ± std over seeds', rows1,
             names1, cols),
            ('95 % bootstrap CI of the mean (per seed)', rows2, names, cols[:-1]))):
        ax = fig.add_subplot(grid[k])
        ax.axis('off')
        ax.set_title(heading, fontsize=9, loc='left')
        widths = [2.6] + [1.5] * (len(columns))
        full = [2.6] + [1.5] * len(cols)
        frac = sum(widths) / sum(full)
        table = ax.table(cellText=[[lab] + row for lab, row in zip(labels, body)],
                         colLabels=['Seed (checkpoint step)'] + list(columns), cellLoc='center', loc='upper left',
                         colWidths=[w / sum(full) for w in widths], bbox=[0.0, 0.0, frac, 0.86])
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for (i, j), cell in table.get_celld().items():
            if i == 0:
                cell.set_text_props(fontweight='bold')
                cell.set_facecolor('#e8edf3')
            if j == 0 and i > 0:
                cell.set_text_props(ha='left')
            if k == 0 and i == len(body):
                cell.set_text_props(fontweight='bold')
                cell.set_facecolor('#fff4d6')
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.55 / fig.get_figheight(), bottom=0.03)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def print_summary(summary):
    """Final table: per seed mean +/- std, then mean +/- std over seeds."""
    from dycon.eval_metrics import METRICS, metric_labels
    labels = metric_labels()
    print('\n=== Final evaluation, set %s, checkpoint %s, %d episodes per seed ===' % (
        summary['set'], summary['checkpoint'], summary['episodes']))
    w = max(len(s['run']) for s in summary['seeds'])
    for m in METRICS:
        print('%s' % labels[m])
        for s in summary['seeds']:
            mean, std = s['means'][m], s['stds'][m]
            print('  %-*s %s' % (w, s['run'], '-' if mean is None else '%10.3f +/- %.3f' % (mean, std)))
        o = summary['over_seeds'][m]
        print('  %-*s %s   (mean +/- std over %d seeds of the per-seed means)' % (
            w, 'OVER SEEDS', '-' if o['mean'] is None else '%10.3f +/- %.3f' % (o['mean'], o['std']), o['n_seeds']))


# =============================================================================
# CLI
# =============================================================================

def add_arguments(parser):
    """Final-evaluation flags (shared with ``dycon.evaluate``)."""
    parser.add_argument('--run', nargs='*', help='launch tag(s) (all seeds at once) or TAG/method/seedN; '
                                                 'no value = the last training')
    parser.add_argument('--list-runs', '--list_runs', dest='list_runs', action='store_true',
                        help='print the runs that can be evaluated')
    parser.add_argument('--ckpt', default='best', help='best (Val-selected, default) | last | step number')
    parser.add_argument('--set', '--final-eval-set', dest='eval_set', default='S5',
                        help='S5 (default), S3, S4, D3->5, D5->3, Dvar')
    parser.add_argument('--episodes', type=int, default=None, help='scenarios per seed (default: 1000)')
    parser.add_argument('--obs-mode', '--obs_mode', dest='obs_mode', choices=['A', 'B'],
                        help='must match the mode the run was trained in (default: read from the run)')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--n_envs', type=int, help='parallel environments per seed (default: evaluation.n_envs)')
    parser.add_argument('--no_mps', action='store_true', help='do not use NVIDIA MPS for the parallel seeds')
    parser.add_argument('--max_parallel', type=int,
                        help='seeds evaluated at once (default: assumptions.max_parallel_runs = 5)')
    parser.add_argument('--no_gif', action='store_true',
                        help='do not render the policy GIF (results/<TAG>/dashboard/<method>_seed<N>/best_policy.gif)')
    return parser


def main(argv=None):
    """Launcher (``--run`` / ``--list-runs``) or, with ``--one``, the evaluation of one seed."""
    from dycon.commands import epilog
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=epilog())
    add_arguments(parser)
    parser.add_argument('--one', help=argparse.SUPPRESS)
    parser.add_argument('--run-id', dest='run_id', help=argparse.SUPPRESS)
    parser.add_argument('--out', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    return run_cli(args)


def run_cli(args):
    """Execute parsed final-evaluation arguments."""
    from dycon.config import load
    episodes = args.episodes or load(None, {}).assumptions.eval_episodes
    if getattr(args, 'one', None):
        evaluate_seed(Path(args.one), args.run_id, args.ckpt, set_name(args.eval_set), episodes, args.out,
                      args.obs_mode, args.device, args.n_envs, gif=not getattr(args, 'no_gif', False))
        return 0
    if args.list_runs:
        print_runs(list_runs())
        return 0
    specs = args.run or []
    if not specs:
        tag = latest_tag()
        if tag is None:
            raise SystemExit('no training launch found under %s; use --run TAG' % RESULTS)
        print('No --run given: evaluating the last training, %s' % tag, flush=True)
        specs = [tag]
    set_ = set_name(args.eval_set)
    code = 0
    for spec in specs:
        c, _ = evaluate_launch(spec, args.ckpt, set_, episodes, args.obs_mode, args.device, args.n_envs,
                               mps=not args.no_mps, gif=not getattr(args, 'no_gif', False),
                               max_parallel=getattr(args, 'max_parallel', None))
        code = code or c
    print('FINAL_EVAL_COMPLETE' if code == 0 else 'FINAL_EVAL_FAILED (exit %d)' % code, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
