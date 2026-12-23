"""Train several seeds (and methods) of DyCon in parallel on the GPU.

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon.run_seeds --tag TAG                       # DyCon, seeds of the config (1001 1003 1005 1007 1009)
    python3 -B -m dycon.run_seeds --tag TAG --methods dycon aqmix copa
    python3 -B -m dycon.run_seeds --tag modeB_test --obs_mode B --max_parallel 3 --gpus 0

``--tag TAG`` is required: everything of the launch is stored in ``<results root>/<TAG>/``
(:func:`dycon.paths.results_root`: ``$DYCON_RESULTS_ROOT``, e.g. ``ablations/v4.2/noGRU/data``, else
``results/<YYYY-MM-DD>_dycon/data``) and an existing ``<TAG>`` folder is refused (choose a new tag for every launch)::

    <results root>/<TAG>/
        launch.json                 commands, PIDs, states (read by the dashboard)
        logs/<method>-seed<N>.log   full output of each run
        <method>/seed<N>/           run outputs (checkpoints, metrics, progress.json, live/ ...)
        dashboard/                  GIFs rendered by the dashboard

Every (method, seed) pair is one ``python -m dycon.train`` process; all of them
share the GPU at the same time, under NVIDIA MPS unless ``--no_mps`` (see
:mod:`dycon.jobs`). Any other flag (``--K``, ``--r_c``, ``--obs_mode``,
``--lambda_*``, ``--no_acc/--no_mi/--no_coh``, ``--total_steps``, ``--config``
...) is forwarded unchanged to every run and validated before anything starts.

The terminal shows one loading bar per run (steps done / total steps) plus a
TOTAL bar, refreshed every ``--refresh`` seconds. Watch the runs live with
``bash scripts/dycon_dashboard.sh`` (http://localhost:8088).
"""
import argparse
import sys

from dycon import paths
from dycon.config import METHODS, check_tag, from_cli, results_dir
from dycon.jobs import Job, run_jobs


def build_jobs(methods, seeds, tag, forward):
    """One :class:`~dycon.jobs.Job` per (method, seed); validates the forwarded flags.

    Args:
        methods: Method names.
        seeds: Training seeds.
        tag: Results tag (folder ``<results root>/<TAG>``).
        forward: Extra ``dycon.train`` flags (list of strings).

    Returns:
        ``(jobs, root)`` with ``root = <results root>/<TAG>``.
    """
    from dycon.train import default_output
    root = results_dir(tag)
    jobs = []
    for method in methods:
        for seed in seeds:
            argv = list(forward) + ['--method', method, '--seed', str(seed), '--tag', tag]
            cfg, _ = from_cli(argv)            # fails early on an invalid flag / combination
            out = default_output(cfg)
            cmd = [sys.executable, '-B', '-u', '-m', 'dycon.train'] + argv + ['--output', str(out)]
            jobs.append(Job(name='%s/seed%d' % (method, seed), cmd=cmd, out=out,
                            log=root / 'logs' / ('%s-seed%d.log' % (method, seed)),
                            total_steps=cfg.training.total_steps))
    return jobs, root


def main(argv=None):
    """CLI entry point; returns the exit code of :func:`dycon.jobs.run_jobs`."""
    from dycon.commands import epilog
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog='Any dycon.train flag is forwarded (python3 -B -m dycon.train --help).\n' + epilog())
    parser.add_argument('--tag', required=True, help='results folder name: <results root>/<TAG>/ (must not exist yet)')
    parser.add_argument('--methods', nargs='+', default=['dycon'], choices=METHODS)
    parser.add_argument('--seeds', nargs='+', type=int, help='default: seeds of the config')
    parser.add_argument('--max_parallel', type=int,
                        help='runs at the same time (default: assumptions.max_parallel_runs of the config, 5)')
    parser.add_argument('--gpus', nargs='+', default=['0'], help='GPU ids, assigned round-robin')
    parser.add_argument('--refresh', type=float, default=2.0, help='seconds between redraws of the progress bars')
    parser.add_argument('--dry_run', action='store_true', help='print the commands only')
    parser.add_argument('--no_mps', action='store_true',
                        help='do not use NVIDIA MPS (default: MPS on; ~2.5x vs ~1.8x throughput for 3 runs)')
    args, forward = parser.parse_known_args(argv)
    tag = check_tag(args.tag)
    base, _ = from_cli(list(forward))
    seeds = args.seeds or list(base.seeds)
    max_parallel = args.max_parallel or int(base.assumptions.get('max_parallel_runs', 0) or 0) or None
    jobs, root = build_jobs(args.methods, seeds, tag, forward)
    print('%d run(s): methods %s, seeds %s, at most %d at a time -> %s'
          % (len(jobs), ' '.join(args.methods), ' '.join(map(str, seeds)), max_parallel or len(jobs), root), flush=True)
    if args.dry_run:
        for job in jobs:
            print(' '.join(job.cmd))
        return 0
    if root.exists():
        print('ERROR: %s already exists. Every launch needs a NEW --tag.' % root, file=sys.stderr)
        return 2
    root.mkdir(parents=True)
    if base.training.get('train_only', False):
        print('Train-only launch: reward curves of every train-only run: bash scripts/dashboard.sh --train-only '
              '->  http://localhost:8088/train_only', flush=True)
    else:
        print('Live dashboard: bash scripts/dycon_dashboard.sh  ->  http://localhost:8088', flush=True)
    use_mps = not args.no_mps and base.device == 'cuda'
    # Launch-level start / end time and status (dycon/runmeta.py; shown in the dashboard header).
    from dycon.runmeta import write_end, write_start
    write_start(root, base)
    # --train-only launches (no Val, no GIFs): marked in launch.json (own dashboard page) and the CPU is shown.
    train_only = bool(base.training.get('train_only', False))
    try:
        code = run_jobs(jobs, max_parallel, args.gpus, args.refresh, root / 'launch.json', cwd=str(paths.ROOT),
                        mps=use_mps, tag=tag, cpu=train_only, launch_extra=dict(train_only=True) if train_only else None)
    except BaseException as error:
        write_end(root, 'stopped' if isinstance(error, KeyboardInterrupt) else 'crashed', repr(error))
        raise
    write_end(root, 'finished' if code == 0 else 'stopped' if code == 130 else 'crashed',
              None if code in (0, 130) else 'some runs failed (exit %d)' % code)
    print('ALL_RUNS_FINISHED' if code == 0 else 'SOME_RUNS_FAILED_OR_STOPPED (exit %d)' % code, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
