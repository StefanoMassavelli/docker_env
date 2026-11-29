"""Render stored scenarios with a checkpoint to GIF or MP4 (same drawing as the dashboard).

Usage (inside the container, from the project root)::

    python3 -B -m dycon.render --checkpoint results/TAG/dycon/seed1001/best_val \\
        --scenario_set S5 [--index 0] [--count 3] [--format gif|mp4] [--fps 12] [--output DIR]

    bash scripts/dycon_render.sh --checkpoint results/TAG/dycon/seed1001/best_val --scenario_set val35

Policy GIF of a run, also while it is still training (``--run`` instead of ``--checkpoint``)::

    bash scripts/policy_gif.sh --run TAG                       # every seed of results/TAG, best policy
    bash scripts/policy_gif.sh --run TAG/dycon/seed1003 [--ckpt best|last|STEP] [--set S5 --index 0 --count 1]

* ``--ckpt best`` (default): the checkpoint chosen on Val so far (``best_val.json`` -> its never-rewritten
  ``checkpoints/step_<N>/`` copy, safe while training replaces ``best_val/``). A run without one
  (``--train-only``: no Val; or no Val result yet) uses its latest checkpoint and says so;
* ``last`` = the latest complete checkpoint; a number = that checkpoint;
* default episode = the final-eval GIF scenario (``assumptions.final_eval_gif_set`` #
  ``final_eval_gif_index`` = S5 #0), comparable with ``final_eval``'s ``best_policy.gif``;
* output: ``results/<TAG>/dashboard/<method>_seed<N>/policy_<best|last|stepN>_step<N>_<set>_<id>.gif``
  (+ ``render.json``), or ``--output DIR``; runs at low CPU priority (nice 10) so running trainings
  are not slowed down. Visual only: it never selects anything.

Each video is one greedy episode (epsilon 0, T_r = T_r_end), exactly as in
:mod:`dycon.evaluate`, of scenario ``index``, ``index + 1``, ... of a stored set
(``val35`` = the training range: fixed team of 3-5; ``S3`` / ``S4`` / ``S5``;
``D3to5`` / ``D5to3`` / ``Dvar`` with joins and leaves). The drawing is
:func:`dycon.dashboard.render_frame`:

* agents = orange dots (white dot = carrying);
* ring = colour the agent goes for: the learned target head, dashed when it
  disagrees with the behavioural readout (behavioural readout only for the
  baselines and older checkpoints without a head);
* thin line to the resource of the behavioural readout;
* tag = latent role, named collect / defend / deliver by matching it to
  behaviour (``role_names.json`` of the checkpoint; ``role k`` otherwise);
* invader = black rhombus; legend at the bottom of every frame.

Readouts explain the behaviour, they do not cause it (see :mod:`dycon.readout`).

Outputs in ``--output`` (default ``<checkpoint>/render-<set>``):
``<set>_<scenario id>.gif|mp4`` and ``render.json`` (return, team, events per video).
MP4 is written with OpenCV (``mp4v`` codec), which the container provides.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from dycon import paths


def write_video(frames, path, fps, fmt):
    """Write PIL frames as an animated GIF (loops) or an MP4 file.

    Raises:
        SystemExit: MP4 requested but OpenCV is not installed.
    """
    path = Path(path)
    if fmt == 'gif':
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0,
                       optimize=False)
        return
    try:
        import cv2
    except ImportError:
        raise SystemExit('MP4 needs OpenCV (python3 -m pip install opencv-python-headless); use --format gif')
    w, h = frames[0].size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w, h))
    try:
        for f in frames:
            writer.write(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def render_checkpoint(checkpoint, set_name, index, count, fmt, fps, out, prefix=''):
    """Render ``count`` stored scenarios (from ``index``) of ``set_name`` with the weights in ``checkpoint``.

    Writes ``<out>/<prefix><set>_<scenario id>.<fmt>`` and ``<out>/render.json``; returns the report list.
    """
    from dycon.dashboard import rollout_frames
    from dycon.env.scenario import load_set
    from dycon.evaluate import load_checkpoint_config
    from dycon.final_eval import SET_ALIASES
    set_name = SET_ALIASES.get(set_name, set_name)          # D3->5 / D5->3 -> D3to5 / D5to3
    cfg = load_checkpoint_config(checkpoint)
    cfg.device = 'cpu'
    scenarios = load_set(set_name)
    pick = scenarios[index:index + count]
    if not pick:
        raise SystemExit('No scenario %d in %s (size %d)' % (index, set_name, len(scenarios)))
    need = max(len(sc['chars']) for sc in pick)            # one characteristic row per agent slot
    cfg.env.n_slots = max(int(cfg.env.n_slots), int(need))
    fps = fps or cfg.dashboard.fps
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for sc in pick:
        frames, total = rollout_frames(cfg, checkpoint, sc)
        path = out / ('%s%s_%s.%s' % (prefix, set_name, sc['id'], fmt))
        write_video(frames, path, fps, fmt)
        report.append(dict(file=path.name, scenario_id=sc['id'], start_n=sc['start_n'],
                           n_events=len(sc['events']), ret=float(total), frames=len(frames)))
        print('wrote %s  (agents %d, %d team changes, return %.2f)' % (path, sc['start_n'], len(sc['events']), total),
              flush=True)
    (out / 'render.json').write_text(json.dumps(dict(checkpoint=str(checkpoint), set=set_name,
                                                     format=fmt, fps=fps, videos=report), indent=2) + '\n')
    return report


def is_train_only(run):
    """True if the run was trained with ``--train-only`` (no Val, hence no best checkpoint)."""
    import yaml
    try:
        cfg = yaml.safe_load((Path(run) / 'effective_config.yaml').read_text()) or {}
    except (OSError, ValueError):
        return False
    return bool((cfg.get('training') or {}).get('train_only'))


def pick_checkpoint(run, ckpt):
    """``(path, step, label, note)`` of the weights to render for ``--run`` (see module docstring).

    ``note`` explains a fallback (None otherwise). Raises SystemExit when the run has no checkpoint yet.
    """
    from dycon.final_eval import best_checkpoint, checkpoint_dir, finished_checkpoints
    run = Path(run)
    if ckpt not in ('best', 'last'):
        path, step, label = checkpoint_dir(run, ckpt)
        return path, step, label, None
    if ckpt == 'best':
        best = best_checkpoint(run)
        if best is not None:
            return best[0], best[1], 'best', None
    steps = finished_checkpoints(run)
    if not steps:
        raise SystemExit('%s has no checkpoint yet (the first one is saved after training.checkpoint_every steps)'
                         % run)
    note = None
    if ckpt == 'best':
        note = 'no best checkpoint (%s): using the latest checkpoint, step %s' % (
            'train-only run, no Val' if is_train_only(run) else 'no Val result yet', '{:,}'.format(steps[-1]))
    return run / 'checkpoints' / ('step_%09d' % steps[-1]), steps[-1], 'last', note


def render_run(spec, ckpt, set_name, index, count, fmt, fps, output=None, results=None):
    """``--run`` mode: render every seed run of ``spec`` (``TAG`` or ``TAG/method/seedN``); returns the files."""
    from dycon.config import load
    from dycon.final_eval import RESULTS, policy_gif_path, seed_runs
    try:
        os.nice(10)                       # a visual aid must not slow down running trainings
    except OSError:
        pass
    a = load().assumptions
    set_name = set_name or str(a.final_eval_gif_set)
    index = int(a.final_eval_gif_index) if index is None else index
    files = []
    for run_id, path in seed_runs(spec, results or RESULTS):
        weights, step, label, note = pick_checkpoint(path, ckpt)
        if note:
            print('[%s] %s' % (run_id, note), flush=True)
        else:
            print('[%s] %s checkpoint, step %s' % (run_id, label, '-' if step is None else '{:,}'.format(step)),
                  flush=True)
        import yaml
        cfg = yaml.safe_load((Path(weights) / 'effective_config.yaml').read_text()) or {}
        out = Path(output) / run_id.replace('/', '_') if output else \
            policy_gif_path(path, label, cfg.get('method', 'dycon'), cfg.get('seed', 0)).parent
        prefix = 'policy_%s_step%s_' % (label, '-' if step is None else '%09d' % step)
        report = render_checkpoint(weights, set_name, index, count, fmt, fps, out, prefix)
        files += [out / r['file'] for r in report]
    return files


def main(argv=None):
    """CLI entry point (see module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, help='directory with agent.th / mac.th + config')
    parser.add_argument('--run', help='instead of --checkpoint: TAG (every seed) or TAG/method/seedN, also mid-training')
    parser.add_argument('--ckpt', default='best', help='with --run: best (default; latest if none yet) | last | step number')
    parser.add_argument('--scenario_set', '--set', dest='scenario_set',
                        help='stored set, e.g. val35, S5, Dvar (required with --checkpoint; --run default: '
                             'assumptions.final_eval_gif_set)')
    parser.add_argument('--index', type=int, help='first scenario index in the set (default 0; --run: '
                                                  'assumptions.final_eval_gif_index)')
    parser.add_argument('--count', type=int, default=1, help='number of consecutive scenarios')
    parser.add_argument('--format', choices=['gif', 'mp4'], default='gif')
    parser.add_argument('--fps', type=int, help='frames per second (default: dashboard.fps)')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if (args.checkpoint is None) == (args.run is None):
        parser.error('give exactly one of --checkpoint DIR or --run TAG[/method/seedN]')
    paths.setup()
    if args.run:
        render_run(args.run, args.ckpt, args.scenario_set, args.index, args.count, args.format, args.fps, args.output)
        return 0
    if not args.scenario_set:
        parser.error('--checkpoint needs --scenario_set')
    render_checkpoint(args.checkpoint, args.scenario_set, args.index or 0, args.count, args.format, args.fps,
                      args.output or args.checkpoint / ('render-' + args.scenario_set))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
