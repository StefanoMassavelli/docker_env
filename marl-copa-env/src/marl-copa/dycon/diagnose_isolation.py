"""Isolation diagnosis (task 2a): do agents perform worse when they have no radio neighbour?

Usage (inside the container, from the project root)::

    python3 -B -m dycon.diagnose_isolation --checkpoint results/T_run1/dycon/seed1001/best_val \\
        results/T_run1/dycon/seed1003/best_val results/T_run1/dycon/seed1005/best_val \\
        [--sets S3 S4 S5 D3to5 Dvar] [--episodes 300] [--output docs/diagnosis_isolation.md] \\
        [--device cuda] [--jobs 15]

Parallel mode (``--jobs J``): every (checkpoint, set) pair is a separate worker
process (``--part``) with its environments in-process and its policy batched on
``--device``; up to J workers run at once, on one GPU shared through NVIDIA MPS
(:class:`dycon.jobs.MPS`, started and stopped here). The workers write their
per-episode statistics to JSON files that the parent merges, so the result is
identical to the sequential mode (each worker uses the checkpoint's own seed).

Nothing about the policy or the environment changes: the stored scenarios
are replayed greedily as in :mod:`dycon.evaluate`. Every step records the
neighbour count of each active agent in the communication graph G_t (radius r_c).

What is measured, per set, pooled over the checkpoints:

* ``iso_frac``: share of active agent-steps with zero neighbours;
* ``reward per agent-step``, isolated vs connected. The team reward cannot be
  split exactly, so each **task event** of the event log is credited to the
  agent that made it (collect: 10 x skill, deliver: +1, catch: +4) at the step
  it acted (observation step = event step - 1). Breaches (-4) belong to the
  team and are reported separately;
* the paired per-episode difference ``isolated - connected`` (episodes with
  both kinds of agent-steps), with a 95 % bootstrap CI (10,000 resamples);
* the correlation between an episode's return and its isolation fraction.

Verdict rule (written in the report): the hypothesis "isolated agents do
worse" is CONFIRMED on a set if the paired difference is negative with a CI
excluding 0 **and** iso_frac >= 5 %; REJECTED if the CI is entirely >= 0 or
isolation is negligible; otherwise INCONCLUSIVE. Isolation is not randomised,
so a difference shows association, not cause (e.g. isolated agents are often
far from home, where the resources are).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dycon import paths

CREDIT = {'collect': None, 'deliver': 1.0, 'catch': 4.0}     # None = 10 x skill (event field 'reward')


def episode_stats(sc, trace, events):
    """Per-episode isolation and credited-reward sums.

    Returns:
        Dict with agent-step counts and credited rewards for isolated / connected
        steps, breaches, the return, the start team size and the isolation fraction.
    """
    nb = np.stack(trace.neighbours)                                   # [T, N], -1 = inactive
    T = nb.shape[0]
    credit = np.zeros(nb.shape)
    for ev in events:
        if ev['event'] in CREDIT and ev.get('agent_id') is not None:
            t = int(ev['step']) - 1                                   # acted at observation step t
            if 0 <= t < T:
                credit[t, int(ev['agent_id'])] += float(ev['reward'])
    act = nb >= 0
    iso = act & (nb == 0)
    con = act & (nb > 0)
    return dict(n_iso=int(iso.sum()), n_con=int(con.sum()), r_iso=float(credit[iso].sum()),
                r_con=float(credit[con].sum()), breaches=sum(e['event'] == 'breach' for e in events),
                ret=float(np.sum(trace.reward)), start_n=int(sc['start_n']),
                iso_frac=float(iso.sum() / max(act.sum(), 1)))


def bootstrap_ci(x, n=10000, seed=0):
    """95 % percentile bootstrap CI of the mean of ``x`` (NaN pair if empty)."""
    x = np.asarray(x, float)
    if x.size == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, (n, x.size))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_set(stats):
    """Aggregate the per-episode dicts of one set."""
    n_iso = sum(s['n_iso'] for s in stats)
    n_con = sum(s['n_con'] for s in stats)
    paired = [s['r_iso'] / s['n_iso'] - s['r_con'] / s['n_con'] for s in stats if s['n_iso'] and s['n_con']]
    lo, hi = bootstrap_ci(paired)
    ret = np.array([s['ret'] for s in stats])
    frac = np.array([s['iso_frac'] for s in stats])
    corr = float(np.corrcoef(ret, frac)[0, 1]) if frac.std() > 0 and ret.std() > 0 else float('nan')
    out = dict(episodes=len(stats), iso_frac=n_iso / max(n_iso + n_con, 1),
               r_iso=sum(s['r_iso'] for s in stats) / max(n_iso, 1) if n_iso else float('nan'),
               r_con=sum(s['r_con'] for s in stats) / max(n_con, 1) if n_con else float('nan'),
               paired_diff=float(np.mean(paired)) if paired else float('nan'), ci=(lo, hi), n_paired=len(paired),
               breaches_per_ep=float(np.mean([s['breaches'] for s in stats])), M1=float(ret.mean()),
               corr_return_isofrac=corr,
               episodes_any_isolation=float(np.mean([s['n_iso'] > 0 for s in stats])))
    if out['iso_frac'] < 0.05 or (lo >= 0):
        out['verdict'] = 'REJECTED'
    elif hi < 0:
        out['verdict'] = 'CONFIRMED'
    else:
        out['verdict'] = 'INCONCLUSIVE'
    return out


def report(results, checkpoints, episodes):
    """Markdown report text."""
    lines = ['# Isolation diagnosis (task 2a)', '',
             'Policies: ' + ', '.join('`%s`' % c for c in checkpoints) + '. Greedy replay of the first %d scenarios of '
             'each stored set per policy (same protocol as `dycon.evaluate`; nothing changed in the policy or the '
             'environment). Generated by `python3 -B -m dycon.diagnose_isolation`.' % episodes, '',
             'Isolated = active agent with zero neighbours in G_t (radio range r_c = 0.4 L). Reward per agent-step = '
             'task events credited to the acting agent (collect 10 x skill, deliver +1, catch +4); breaches (-4) are '
             'team-level and listed separately.', '',
             '| Set | episodes | isolated agent-steps | episodes with isolation | reward / agent-step isolated | '
             'reward / agent-step connected | paired diff (iso - con) [95% CI] | corr(return, iso frac) | '
             'breaches / ep | M1 | verdict |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for name, r in results.items():
        lines.append('| %s | %d | %.1f %% | %.0f %% | %.3f | %.3f | %+.3f [%+.3f, %+.3f] (n=%d) | %+.2f | %.2f | %.2f | **%s** |' % (
            name, r['episodes'], 100 * r['iso_frac'], 100 * r['episodes_any_isolation'], r['r_iso'], r['r_con'],
            r['paired_diff'], r['ci'][0], r['ci'][1], r['n_paired'], r['corr_return_isofrac'], r['breaches_per_ep'],
            r['M1'], r['verdict']))
    lines += ['', 'Verdict rule: CONFIRMED if the paired difference is < 0 with the CI excluding 0 and isolation '
              '>= 5 % of agent-steps; REJECTED if isolation < 5 % or the CI is entirely >= 0; else INCONCLUSIVE. '
              'Association only: isolation is not randomised.', '']
    return '\n'.join(lines)


def run_part(ck, name, episodes, device, n_envs, in_process):
    """Per-episode statistics of one (checkpoint, set) pair."""
    import torch
    from dycon.env.scenario import load_set
    from dycon.env.vec_env import VecEnv
    from dycon.evaluate import evaluate_scenarios, load_checkpoint_config
    from dycon.methods import build, dims_from_obs
    cfg = load_checkpoint_config(ck)
    cfg.device = device
    venv = VecEnv(cfg, n_envs, cfg.seed, in_process=in_process)   # before CUDA is initialised
    torch.manual_seed(cfg.seed)
    method = build(cfg, dims_from_obs(venv.reset(), cfg), train=False)
    method.load_for_eval(ck)
    keep = []
    with torch.no_grad():
        evaluate_scenarios(method, venv, load_set(name)[:episodes], cfg, keep=keep)
    venv.close()
    return [episode_stats(sc, tr, ev) for sc, tr, ev in keep]


def run_parallel(args):
    """One worker process per (checkpoint, set), at most ``args.jobs`` at once, MPS on."""
    import subprocess
    import sys
    import tempfile
    import time
    from dycon.jobs import MPS, child_env
    pairs = [(ck, name) for ck in args.checkpoint for name in args.sets]
    mps = MPS() if args.device == 'cuda' else None
    if mps is not None:
        print(mps.start(), flush=True)
    per_set = defaultdict(list)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            waiting = list(enumerate(pairs))
            running = {}
            while waiting or running:
                while waiting and len(running) < args.jobs:
                    k, (ck, name) = waiting.pop(0)
                    out = Path(tmp) / ('part%02d.json' % k)
                    cmd = [sys.executable, '-B', '-m', 'dycon.diagnose_isolation', '--checkpoint', str(ck),
                           '--part', name, str(out), '--episodes', str(args.episodes), '--device', args.device,
                           '--n_envs', str(args.n_envs)]
                    running[k] = (subprocess.Popen(cmd, env=child_env('0' if args.device == 'cuda' else None, mps)),
                                  ck, name, out)
                for k, (proc, ck, name, out) in list(running.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    del running[k]
                    if code != 0:
                        for p, *_ in running.values():
                            p.terminate()
                        raise SystemExit('worker %s %s failed (exit %d)' % (ck, name, code))
                    per_set[name] += json.loads(out.read_text())
                    print('%s %s: done (%d/%d)' % (ck, name, len(pairs) - len(waiting) - len(running), len(pairs)),
                          flush=True)
                time.sleep(1.0)
    finally:
        if mps is not None:
            mps.stop()
    return {name: per_set[name] for name in args.sets}


def main(argv=None):
    """CLI entry point (see module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, nargs='+', required=True)
    parser.add_argument('--sets', nargs='+', default=['S3', 'S4', 'S5', 'D3to5', 'Dvar'])
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--output', type=Path, default=Path('docs/diagnosis_isolation.md'))
    parser.add_argument('--n_envs', type=int, default=20, help='environments batched per worker')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--jobs', type=int, default=0, help='parallel workers (0 = sequential, in this process)')
    parser.add_argument('--part', nargs=2, metavar=('SET', 'OUT'), help=argparse.SUPPRESS)   # worker mode
    args = parser.parse_args(argv)
    paths.setup()
    if args.part:
        name, out = args.part
        Path(out).write_text(json.dumps(run_part(args.checkpoint[0], name, args.episodes, args.device,
                                                 args.n_envs, in_process=True)))
        return 0
    if args.jobs > 0:
        per_set = run_parallel(args)
    else:
        per_set = defaultdict(list)
        for ck in args.checkpoint:
            for name in args.sets:
                per_set[name] += run_part(ck, name, args.episodes, args.device, args.n_envs,
                                          in_process=args.device == 'cuda')
                print('%s %s: done' % (ck, name), flush=True)
    results = {name: summarize_set(stats) for name, stats in per_set.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report(results, [str(c) for c in args.checkpoint], args.episodes))
    args.output.with_suffix('.json').write_text(json.dumps(results, indent=2) + '\n')
    print(args.output.read_text(), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
