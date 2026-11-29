"""Periodic evaluation of a training run: is each metric still rising, or flat? (user request 2026-11-19)

Same procedure as the final evaluation (:mod:`dycon.final_eval`): greedy policy (epsilon 0,
T_r = T_r_end, COPA coach mean), stored scenarios of a frozen set, the same metrics (M1, defences
succeeded / failed / success rate, resources collected, deliveries, and the failed-defence split
of :func:`dycon.eval_metrics.defence_split`), mean / std / standard error / 95 % bootstrap CI.
Only the number of scenarios differs: the FIRST ``assumptions.periodic_eval_n`` (200) scenarios of
``assumptions.periodic_eval_set`` (S5), the same ones at every evaluation point. It is monitoring
only: it never selects a checkpoint (best_val is still chosen on Val).

* **During training** (``--eval-every N``): every N steps the trainer saves the execution weights
  to ``<run>/periodic_eval/step_XXXXXXXXX/weights/`` and the background Val worker
  (:mod:`dycon.val_worker`) evaluates them; training never waits.
* **On an existing run** (its saved ``checkpoints/step_*``)::

      python3 -B -m dycon.periodic_eval --run TAG[/method/seedN] [--every 500000] [--episodes 200] [--set S5]

  one process per seed, all seeds at the same time; steps already evaluated are skipped
  (``--redo`` evaluates them again). ``--every`` keeps the checkpoints whose step is a multiple
  of it (default: every saved checkpoint).

Outputs per evaluation point: ``<run>/periodic_eval/step_XXXXXXXXX/eval.json`` (statistics and
per-scenario values, the final-eval schema with ``step`` instead of a checkpoint label), and
``<run>/periodic_eval.csv`` (one row per step and metric: mean, se, std, n). The training dashboard
draws them as box plots against steps (card "Periodic evaluation", shown only when a run has them).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from dycon import paths

PERIODIC = 'periodic_eval'
CSV_NAME = 'periodic_eval.csv'


def point_dir(run, step):
    """``<run>/periodic_eval/step_XXXXXXXXX``."""
    return Path(run) / PERIODIC / ('step_%09d' % int(step))


def evaluate_point(cfg, weights, step, out, envs=None, n_envs=None, run_id=None, episodes=None, set_=None):
    """Evaluate the execution weights in ``weights`` (environment step ``step``); write ``out/eval.json``.

    Args:
        cfg: Run configuration (the weights' own observation settings).
        weights: Directory with ``agent.th`` (DyCon) or ``mac.th`` [+ ``coach.th``] (baselines).
        step: Environment step of the weights.
        out: Output folder (created).
        envs: Optional cache dict holding a ``VecEnv`` under ``'val'`` (reused across calls).
        n_envs: Parallel environments (default ``evaluation.n_envs``).
        episodes / set_: Override ``assumptions.periodic_eval_n`` / ``periodic_eval_set``.

    Returns:
        The ``eval.json`` dict.
    """
    from dycon import runmeta
    from dycon.config import sensing_label
    from dycon.env.scenario import load_set
    from dycon.env.vec_env import VecEnv
    from dycon.eval_metrics import METRICS, SPLIT_METRICS, episode_counts, metric_labels, pooled_success_rate
    from dycon.evaluate import evaluate_scenarios
    from dycon.final_eval import REWARD, clean_json, describe
    from dycon.methods import build, dims_from_obs
    a = cfg.assumptions
    set_ = set_ or a.periodic_eval_set
    n = int(episodes or a.periodic_eval_n)
    scenarios = load_set(set_)
    if n > len(scenarios):
        raise SystemExit('set %s has only %d stored scenarios (asked for %d)' % (set_, len(scenarios), n))
    started = time.time()
    envs = {} if envs is None else envs
    if 'val' not in envs:
        envs['val'] = VecEnv(cfg, n_envs or cfg.evaluation.n_envs, cfg.seed, in_process=envs.get('in_process', False))
    venv = envs['val']
    method = build(cfg, dims_from_obs(venv.reset(), cfg), train=False)
    method.load_for_eval(weights)
    rows = evaluate_scenarios(method, venv, scenarios[:n], cfg, dict(method=cfg.method, seed=cfg.seed),
                              extra=episode_counts)
    for r in rows:
        r[REWARD] = r['M1_reward']
    keys = METRICS + SPLIT_METRICS
    stats = {m: describe([r[m] for r in rows], a.eval_bootstrap_resamples, a.eval_bootstrap_seed) for m in keys}
    now = time.time()
    tz = runmeta.zone_name(cfg)
    local, utc = runmeta.stamps(now, tz)
    result = dict(run=run_id, method=cfg.method, seed=cfg.seed, step=int(step), weights=str(weights), set=set_,
                  episodes=len(rows), episode_steps=cfg.env.max_steps, obs_mode=cfg.obs.mode,
                  sensing=sensing_label(cfg), epsilon=0.0, T_r=cfg.consensus.T_r_end,
                  freeze_schedules_at=cfg.training.get('freeze_schedules_at'), evaluated_local=local, timezone=tz,
                  evaluated_utc=utc, duration_s=now - started,
                  bootstrap=dict(resamples=a.eval_bootstrap_resamples, seed=a.eval_bootstrap_seed),
                  metrics=stats, metric_labels=metric_labels(), defense_success_rate_pooled=pooled_success_rate(rows),
                  episode_rewards=[r[REWARD] for r in rows],
                  per_episode={m: [r[m] for r in rows] for m in keys if m != REWARD})
    result = clean_json(result)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / 'eval.json.tmp'
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(out / 'eval.json')
    return result


def summary_line(result):
    """One line per evaluation point (training log / console): mean +/- SE of the main metrics."""
    m = result['metrics']
    part = lambda k, d=2: '%s %s +/- %s' % (k, '-' if m[k]['mean'] is None else '%.*f' % (d, m[k]['mean']),   # noqa: E731
                                            '-' if m[k]['se'] is None else '%.*f' % (d, m[k]['se']))
    return ('[periodic] step %s  %s %d  %s  %s  %s  %s  %s  %s' % (
        '{:,}'.format(result['step']), result['set'], result['episodes'], part('reward'), part('defenses_succeeded'),
        part('defenses_failed'), part('defense_success_rate', 3), part('resources_collected'), part('deliveries')))


def read_points(run):
    """Every periodic evaluation of a run, sorted by step: list of ``eval.json`` dicts."""
    out = []
    for f in sorted((Path(run) / PERIODIC).glob('step_*/eval.json')):
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: r['step'])


def write_csv(run):
    """Rewrite ``<run>/periodic_eval.csv`` from every ``eval.json`` (step, metric, mean, se, std, n, set)."""
    from dycon.eval_metrics import METRICS, SPLIT_METRICS
    points = read_points(run)
    path = Path(run) / CSV_NAME
    tmp = path.with_name(CSV_NAME + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['env_steps', 'metric', 'mean', 'se', 'std', 'n', 'set'])
        for p in points:
            for m in METRICS + SPLIT_METRICS:
                s = p['metrics'].get(m) or {}
                w.writerow([p['step'], m, s.get('mean'), s.get('se'), s.get('std'), s.get('n'), p['set']])
    tmp.replace(path)
    return path


def checkpoint_steps(run, every=None):
    """Steps of the saved ``checkpoints/step_*`` of a run (multiples of ``every`` only, if given)."""
    steps = sorted(int(p.name.split('_')[1]) for p in (Path(run) / 'checkpoints').glob('step_*') if p.is_dir())
    return [s for s in steps if not every or s % int(every) == 0]


# ----------------------------------------------------------------------------- post-hoc (existing runs)
def evaluate_run(run, run_id, steps, episodes=None, set_=None, device=None, n_envs=None, job_dir=None):
    """Child process: evaluate the given checkpoint steps of one seed run, one after the other.

    ``job_dir`` (default ``<run>/periodic_eval``) receives ``progress.json`` and ``completed.json``.
    """
    import torch
    from dycon.config import validate
    from dycon.final_eval import run_config, write_progress
    cfg = run_config(run)
    if device:
        cfg.device = device
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        cfg.device = 'cpu'
    validate(cfg)
    paths.setup()
    out = Path(job_dir) if job_dir else Path(run) / PERIODIC
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    envs = {}
    write_progress(out, 0, len(steps), None, started, 'evaluating')
    try:
        for k, step in enumerate(steps):
            ck = Path(run) / 'checkpoints' / ('step_%09d' % step)
            result = evaluate_point(run_config(run, ck), ck, step, point_dir(run, step), envs, n_envs, run_id,
                                    episodes, set_)
            print(summary_line(result), flush=True)
            write_csv(run)
            write_progress(out, k + 1, len(steps), result['metrics']['reward']['mean'], started, 'evaluating')
    finally:
        if 'val' in envs:
            envs['val'].close()
    write_progress(out, len(steps), len(steps), None, started, 'done')
    (out / 'completed.json').write_text(json.dumps(dict(steps=list(steps), seconds=time.time() - started)) + '\n')
    return 0


def evaluate_spec(spec, every=None, episodes=None, set_=None, device=None, n_envs=None, redo=False, mps=True,
                  results=None):
    """Evaluate the checkpoints of every seed of ``spec`` (one process per seed, all at once)."""
    from dycon.final_eval import RESULTS, run_config, seed_runs, stamp
    from dycon.jobs import Job, run_jobs
    runs = seed_runs(spec, results or RESULTS)
    jobs = []
    when = stamp()
    for rid, path in runs:
        steps = checkpoint_steps(path, every)
        if not redo:
            steps = [s for s in steps if not (point_dir(path, s) / 'eval.json').exists()]
        if not steps:
            print('%s: nothing to evaluate (no checkpoint%s left)' % (rid, '' if redo else ' not yet evaluated'),
                  flush=True)
            continue
        out = Path(path) / PERIODIC / ('posthoc_' + when)      # this job's progress / log / completed.json
        k = 1
        while out.exists():
            k += 1
            out = Path(path) / PERIODIC / ('posthoc_%s-%d' % (when, k))
        cmd = [sys.executable, '-B', '-u', '-m', 'dycon.periodic_eval', '--one', str(path), '--run-id', rid,
               '--job-dir', str(out), '--steps'] + [str(s) for s in steps]
        for flag, value in (('--episodes', episodes), ('--set', set_), ('--device', device), ('--n_envs', n_envs)):
            if value is not None:
                cmd += [flag, str(value)]
        jobs.append(Job(name=rid, cmd=cmd, out=out, log=out / 'periodic_eval.log', total_steps=len(steps)))
    if not jobs:
        return 0
    print('Periodic evaluation: %d run(s) of %s at the same time' % (len(jobs), spec), flush=True)
    use_mps = mps and (device or run_config(runs[0][1]).device) == 'cuda'
    return run_jobs(jobs, None, ['0'], 2.0, None, cwd=str(paths.ROOT), mps=use_mps)


def main(argv=None):
    """``--run TAG[/method/seedN] ...`` (launcher) or, with ``--one``, the evaluation of one seed."""
    from dycon.commands import epilog
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=epilog())
    parser.add_argument('--run', nargs='+', help='launch tag(s) (all seeds at once) or TAG/method/seedN')
    parser.add_argument('--every', type=int, help='only checkpoints whose step is a multiple of this (default: all)')
    parser.add_argument('--episodes', type=int, help='scenarios per point (default assumptions.periodic_eval_n = 200)')
    parser.add_argument('--set', dest='eval_set', help='stored set (default assumptions.periodic_eval_set = S5)')
    parser.add_argument('--redo', action='store_true', help='evaluate again the steps that already have a result')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--n_envs', type=int, help='parallel environments per seed (default: evaluation.n_envs)')
    parser.add_argument('--no_mps', action='store_true', help='do not use NVIDIA MPS for the parallel seeds')
    parser.add_argument('--one', help=argparse.SUPPRESS)
    parser.add_argument('--run-id', dest='run_id', help=argparse.SUPPRESS)
    parser.add_argument('--steps', type=int, nargs='*', help=argparse.SUPPRESS)
    parser.add_argument('--job-dir', dest='job_dir', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    from dycon.final_eval import set_name
    set_ = set_name(args.eval_set) if args.eval_set else None
    if args.one:
        return evaluate_run(Path(args.one), args.run_id, args.steps or [], args.episodes, set_, args.device,
                            args.n_envs, args.job_dir)
    if not args.run:
        parser.error('--run TAG is required (see: bash scripts/final_eval.sh --list-runs)')
    code = 0
    for spec in args.run:
        code = code or evaluate_spec(spec, args.every, args.episodes, set_, args.device, args.n_envs, args.redo,
                                     mps=not args.no_mps)
    print('PERIODIC_EVAL_COMPLETE' if code == 0 else 'PERIODIC_EVAL_FAILED (exit %d)' % code, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
