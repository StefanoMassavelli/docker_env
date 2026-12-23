"""Train DyCon or a COPA-family baseline on the dynamic-team environment.

Usage (inside the container, from the project root)::

    python3 -B -m dycon.train --tag TAG --method dycon --seed 1001 [--K 3] [--r_c 0.4] \\
        [--obs_mode A|B] [--lambda_a 0.01 --lambda_m 0.001 --lambda_c 0.01] \\
        [--no_acc] [--no_mi] [--no_coh] [--total_steps N] [--output DIR]

(Several seeds in parallel: ``bash scripts/dycon_train.sh --tag TAG``.)

Protocol (brief, "Training protocol"): 7.5M steps by default (user, 2026-11-21; brief: 5M), 8 parallel envs, eps-greedy
1.0 -> 0.05 (exponential, as in COPA), RMSprop, batch 256, buffer 1e5,
gamma 0.99, grad clip 10, target update every 200 updates; episodes are
sampled online from the training distribution (user choice: a fixed team per
episode, n drawn from {3, 4, 5}, no joins/leaves), with message loss
p ~ U(0, 0.3) and delay d in {0, 1, 2} per episode. Every 100k steps a checkpoint is saved and
evaluated on the Val set in a background process (:mod:`dycon.val_worker`; training
does not wait and is not influenced by it); the best one on Val is copied to
``best_val/`` (that is the checkpoint used for testing).

Output directory (default ``results/<TAG>/<method>/seed<seed>``; ``--tag`` is required):
``effective_config.yaml``, ``assumptions.txt``, ``metrics.csv`` (step, tag,
value), ``tensorboard/``, ``val_history.csv``, ``checkpoints/step_XXXXXXXXX/``,
``best_val/`` (+ ``best_val.json``), ``completed.json``; with ``--eval-every N`` also
``periodic_eval/step_XXXXXXXXX/`` (execution weights + ``eval.json``) and ``periodic_eval.csv``
(:mod:`dycon.periodic_eval`). Every DyCon checkpoint
also gets ``role_names.json``: the latent roles matched to behaviour on Val
(collect / defend / deliver, :func:`dycon.readout.name_roles`). Plus two live files for
the launcher and the dashboard: ``progress.json`` (rewritten every iteration, see
:mod:`dycon.progress`) and ``live/`` (current execution weights, saved every
``dashboard.live_snapshot_every_s`` seconds, used to render episode GIFs).

``--train-only`` (user option, ``training.train_only``): no Val worker (unless ``--eval-every`` needs it for the
periodic jobs), no ``val_history.csv`` / ``best_val/``, no ``live/`` snapshots (hence no dashboard GIFs);
checkpoints are still saved and ``completed.json`` has ``best_val: null``. The training itself is unchanged.
"""
import collections
import csv
import json
import random
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import torch

from dycon import paths
from dycon.config import (anneal_T_r, assumption_report, derived, dump, epsilon_at, from_cli, results_dir,
                          schedule_horizon, sensing_label)

paths.setup()


class Logger:
    """Scalar logger writing TensorBoard events and a CSV file (``add_scalar`` like SummaryWriter)."""
    def __init__(self, directory):
        """Open ``metrics.csv`` and a tensorboardX writer in ``directory``."""
        from tensorboardX import SummaryWriter
        self.tb = SummaryWriter(str(Path(directory) / 'tensorboard'))
        self.file = open(Path(directory) / 'metrics.csv', 'w', newline='')
        self.csv = csv.writer(self.file)
        self.csv.writerow(['env_steps', 'tag', 'value'])

    def add_scalar(self, tag, value, step):
        """Log one scalar."""
        value = float(value)
        self.tb.add_scalar(tag, value, step)
        self.csv.writerow([int(step), tag, value])

    def close(self):
        """Flush and close both outputs."""
        self.tb.close()
        self.file.close()


def default_output(cfg):
    """``results/<TAG>/<method>/seed<seed>`` under the project root (``--tag`` is required)."""
    return results_dir(cfg.tag) / cfg.method / ('seed%d' % cfg.seed)


LOG_TERMS = (('q_loss', 'td'), ('acc_loss', 'acc'), ('mi_loss', 'mi'), ('coh_loss', 'coh'), ('div_loss', 'div'),
             ('cap_loss', 'cap'), ('ent_loss', 'ent'), ('plan_entropy_frac', 'H/lnm'), ('M3_conflict_rate', 'M3'), ('same_role_frac', 'same'), ('role_overlap', 'overlap'),
             ('inv_report_frac', 'inv'))


DRIFT_STEP = 1000000                                # calibration-drift table printed once here and at the end


def loss_terms(stats):
    """Per-term losses and role statistics of the latest update, for the training log line ('' if none)."""
    parts = ['%s %.4f' % (short, stats[key]) for key, short in LOG_TERMS if key in stats]
    mass = [stats[k] for k in sorted(stats) if k.startswith('role_mass_r')]
    if mass:
        parts.append('s_r ' + '/'.join('%.2f' % v for v in mass))
    return ('  | ' + '  '.join(parts)) if parts else ''


def seed_everything(seed):
    """Seed python, numpy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(argv=None):
    """Run one training job; returns 0 on success."""
    cfg, args = from_cli(argv, extra=lambda p: p.add_argument('--output', type=Path))
    if cfg.tag is None:
        raise SystemExit('ERROR: --tag TAG is required (results go to <results root>/<TAG>/)')
    out = Path(args.output) if args.output else default_output(cfg)
    out.mkdir(parents=True, exist_ok=False)
    # Start / end time and final status for the dashboard (dycon/runmeta.py).
    from dycon.runmeta import write_end, write_start
    write_start(out, cfg)
    try:
        code = _train(cfg, out)
    except KeyboardInterrupt:              # Ctrl+C, or SIGTERM from run_seeds (converted below)
        write_end(out, 'stopped')
        raise
    except BaseException as error:
        write_end(out, 'crashed', repr(error))
        raise
    write_end(out, 'finished')
    return code


def _train(cfg, out):
    """Training body of :func:`main` (``out`` exists and holds nothing yet but run_meta.json)."""
    # Assumptions are logged at the start of every run (and saved next to the results).
    print(assumption_report(cfg), flush=True)
    print('[sensing] %s   [schedules] epsilon / T_r end at step %s%s' % (
        sensing_label(cfg), '{:,}'.format(schedule_horizon(cfg)),
        ' (frozen afterwards, total %s)' % '{:,}'.format(cfg.training.total_steps)
        if cfg.training.get('freeze_schedules_at') else ''), flush=True)
    if cfg.method == 'dycon' and cfg.model.get('invader_psi'):
        print('[invader-psi] invader report (seen, position, age) in psi: own sighting, else the freshest one received '
              'this step (relayed round by round); read by the Q-head', flush=True)
    if cfg.method == 'dycon' and cfg.training.get('legacy'):
        print('[legacy] old training (scripts/dycon_train_old.sh): no plan losses, no gradient ratios, no role '
              'statistics, no psi read, no coherence reset', flush=True)
    elif cfg.method == 'dycon':
        from dycon.config import div_tau, loss_weights
        lam_div, lam_cap, lam_ent = loss_weights(cfg)
        print('[plan losses] form %s (tau %g, div_temp %s), lambda_div %g, lambda_cap %g, lambda_ent %g (null = calibrated '
              'default of the mode), gate %s, warm-up ends at step %s, coherence reset %s' % (
            cfg.loss.get('div_form', 'sharp'), div_tau(cfg), cfg.loss.get('div_temp'), lam_div, lam_cap, lam_ent,
            cfg.loss.get('div_gate', 'invader'),
            '{:,}'.format(int(float(cfg.loss.get('div_warmup_frac', 0.0)) * cfg.training.total_steps)),
            'on' if cfg.loss.get('coh_reset_on_events') else 'off'), flush=True)
    dump(cfg, out)
    seed_everything(cfg.seed)
    torch.set_num_threads(1)

    def terminate(signum, frame):
        """SIGTERM (e.g. from run_seeds on Ctrl+C) -> KeyboardInterrupt, so envs and logs are closed."""
        raise KeyboardInterrupt('terminated by signal %d' % signum)
    signal.signal(signal.SIGTERM, terminate)
    from dycon.env.vec_env import VecEnv
    from dycon.methods import build, dims_from_obs
    from dycon.progress import ProgressWriter
    from dycon.readout import name_roles, readout_batch, target_label
    from dycon.rollout import WindowRecorder
    tr = cfg.training
    n_envs = tr.n_envs
    # Environments first: workers are forked and CUDA must not be initialised yet.
    venv = VecEnv(cfg, n_envs, cfg.seed)
    obs = venv.reset()
    method = build(cfg, dims_from_obs(obs, cfg), train=True)
    from dycon.fast import enable_fast
    enable_fast(cfg, method)
    logger = Logger(out)
    window = derived(cfg).window
    rho_o, cos_min = derived(cfg).rho_o, cfg.readout.cos_min
    # Target-head labels are built from each window's own steps (training-time information only).
    label_fn = (lambda steps: target_label(steps, rho_o, cos_min)) if method.dycon and cfg.loss.use_target else None
    recorder = WindowRecorder(n_envs, window, method.dycon, cfg.obs.mode, label_fn,
                              hold_events=method.dycon and bool(cfg.loss.get('coh_reset_on_events', False)))
    # Latent role x behavioural role counts of recent training steps (decayed per iteration),
    # used to name the roles in the live snapshot shown by the dashboard GIFs.
    live_confusion = np.zeros((cfg.model.n_roles, 3))
    update_every = cfg.inherited_from_copa.update_every
    n_iters = max(1, tr.total_steps // cfg.env.max_steps // n_envs)
    # epsilon: COPA's exponential schedule over the schedule horizon (total_steps, or --freeze-schedules-at);
    # epsilon_at() is exactly the former inline formula when the horizon is total_steps.
    returns = collections.deque(maxlen=100)
    per_step = collections.deque(maxlen=100)       # return / episode length (comparable across lengths)
    curriculum = bool(cfg.length_curriculum)
    if curriculum:
        from dycon.config import episode_length
        print('[length curriculum] training episodes grow from %d to %d steps; Val / tests stay %d steps'
              % (cfg.assumptions.length_T0, cfg.assumptions.length_Tmax, cfg.env.max_steps), flush=True)
    step, prev_update, next_ckpt = 0, 0, tr.checkpoint_every
    last_stats = {}                                 # latest learner losses (training log line)
    from dycon.learner import PlanGuard
    # plan-loss warnings and drift table (logging only); none in the old training (--legacy)
    guard = PlanGuard(cfg) if method.dycon and not cfg.training.get('legacy') else None
    drift_1m = False
    eval_every = tr.get('eval_every')
    next_eval = eval_every
    best = dict(score=-float('inf'), step=None)
    # --train-only (user option): no Val process, no val_history.csv, no live/ snapshots (no dashboard GIFs).
    train_only = bool(tr.get('train_only', False))
    val_file = val_csv = None
    if not train_only:
        val_file = open(out / 'val_history.csv', 'w', newline='')
        val_csv = csv.writer(val_file)
        val_csv.writerow(['env_steps', 'val_M1_mean', 'val_M1_std', 'val_M5_disagreement', 'n_scenarios'])
    else:
        print('[train-only] no Val process, no live snapshots, no dashboard GIFs; checkpoints every %s steps '
              '(no best_val: evaluate with final_eval --ckpt last)' % '{:,}'.format(tr.checkpoint_every), flush=True)
    started = time.time()
    # Training runs whole iterations (max_steps x n_envs env steps each), so the real
    # total is total_steps rounded down to a whole iteration: show that one (ends at 100%).
    progress = ProgressWriter(out, tr.total_steps if curriculum else n_iters * cfg.env.max_steps * n_envs)
    progress.update(step=0)
    live_every = cfg.dashboard.live_snapshot_every_s
    last_live = 0.0

    def live_snapshot():
        """Current execution weights -> <run>/live/ for the dashboard GIFs (never fatal)."""
        try:
            live = out / 'live'
            live.mkdir(exist_ok=True)
            if not (live / 'effective_config.yaml').exists():
                shutil.copy2(out / 'effective_config.yaml', live / 'effective_config.yaml')
            method.save_eval(live)
            from dycon.progress import write_json_atomic
            meta = dict(step=step, saved_at=time.time())
            if method.dycon:
                names, purity = name_roles(live_confusion)
                meta['roles'] = dict(role_names=names, role_purity=purity, source='training')
            write_json_atomic(live / 'meta.json', meta)
        except Exception as error:   # the dashboard must never break training
            print('[live] snapshot failed: %r' % error, flush=True)

    def checkpoint():
        """Save and hand the Val evaluation to the background worker (brief: checkpoint every 100k)."""
        path = out / 'checkpoints' / ('step_%09d' % step)
        path.mkdir(parents=True)
        method.save(path)
        shutil.copy2(out / 'effective_config.yaml', path / 'effective_config.yaml')
        if not train_only:
            val_worker.submit(step, path)

    def periodic_submit():
        """Save the execution weights and queue their periodic evaluation (``--eval-every``)."""
        from dycon.periodic_eval import point_dir
        weights = point_dir(out, step) / 'weights'
        weights.mkdir(parents=True, exist_ok=True)
        method.save_eval(weights)
        shutil.copy2(out / 'effective_config.yaml', weights / 'effective_config.yaml')
        val_worker.submit(step, weights, kind='periodic')

    def apply_periodic(r):
        """Record one finished periodic evaluation (CSV, TensorBoard, log line)."""
        from dycon.eval_metrics import METRICS
        from dycon.periodic_eval import summary_line, write_csv
        res = r['result']
        write_csv(out)
        for m in METRICS:
            s = res['metrics'][m]
            if s['mean'] is not None:
                logger.add_scalar('periodic_' + m, s['mean'], res['step'])
                logger.add_scalar('periodic_%s_se' % m, s['se'], res['step'])
        print(summary_line(res), flush=True)

    def apply_result(r):
        """Dispatch a finished background job."""
        (apply_periodic if r.get('kind') == 'periodic' else apply_val)(r)

    def apply_val(r):
        """Record one finished Val evaluation; keep the best checkpoint (test = best on Val)."""
        ck_step, s = r['step'], r['summary']
        path = out / 'checkpoints' / ('step_%09d' % ck_step)
        if r.get('role_names') is not None:
            (path / 'role_names.json').write_text(json.dumps(dict(
                role_names=r['role_names'], role_purity=r['role_purity'], confusion=r['confusion'],
                source='val'), indent=2) + '\n')
            logger.add_scalar('role_purity', r['role_purity'], ck_step)
            for key in ('D_target_acc', 'D_colour_conflict_rate', 'D_colour_switch_rate', 'D_role_spread'):
                if s[key]['mean'] is not None:
                    logger.add_scalar('val_' + key, s[key]['mean'], ck_step)
        if r.get('error'):
            print('[val] %s' % r['error'], flush=True)
        score = s['M1_reward']['mean']
        val_csv.writerow([ck_step, score, s['M1_reward']['std'], s['M5_disagreement']['mean'], r['n']])
        val_file.flush()
        logger.add_scalar('val_M1', score, ck_step)
        (path / 'val_summary.json').write_text(json.dumps(s, indent=2) + '\n')
        if score > best['score']:
            best.update(score=score, step=ck_step)
            if (out / 'best_val').exists():
                shutil.rmtree(out / 'best_val')
            shutil.copytree(path, out / 'best_val')
            (out / 'best_val.json').write_text(json.dumps(best, indent=2) + '\n')
        progress.update(last_val=score, best_val=best['score'], best_val_step=best['step'])
        if not progress.tty:
            print('[checkpoint] step %d  Val M1 %.3f  best %.3f @ %s' % (ck_step, score, best['score'], best['step']),
                  flush=True)

    # Val runs in a separate process (dycon/val_worker.py): training never waits for it and its
    # episodes never touch this process's random streams. Started here, right before the guarded loop.
    # With --train-only it is started only for the periodic evaluation (--eval-every).
    from dycon.val_worker import ValWorker
    val_worker = None if train_only and not eval_every else \
        ValWorker(cfg, out, strategy=cfg.method == 'dycon' and bool(cfg.strategy_matrix) and not train_only)
    try:
        it = 0
        # Without the curriculum: exactly n_iters iterations of 145 steps (unchanged). With it: iterations of
        # T(step) steps until total_steps; epsilon then follows the same schedule in terms of step / total.
        while (it < n_iters) if not curriculum else (step < tr.total_steps):
            epsilon = epsilon_at(cfg, it, n_envs, step if curriculum else None)   # nominal: exact COPA
            T_ep = cfg.env.max_steps
            if curriculum:
                T_ep = episode_length(cfg, step)
                venv.set_max_steps(T_ep)            # all envs of an iteration share one length
            obs = venv.reset()                      # fresh training scenarios
            method.policy.reset(obs)
            recorder.reset()
            episode_return = np.zeros(n_envs)
            flips = [0, 0]                          # mode B: heading flips (> 90 deg) / applicable agent-steps
            for t in range(T_ep):
                step += n_envs
                T_r = anneal_T_r(cfg, step)
                if method.dycon:
                    actions, rec = method.policy.act(obs, epsilon, T_r)
                else:
                    actions, rec = method.policy.act(obs, epsilon)
                nobs, reward, _, _ = venv.step(actions)
                if 'heading_flip' in nobs:
                    hf = np.asarray(nobs['heading_flip'])
                    flips[0] += int((hf == 1).sum())
                    flips[1] += int((hf >= 0).sum())
                if method.dycon and t % 4 == 0:      # role naming statistics (sub-sampled, all envs at once)
                    z_arg = rec['aux']['z'].argmax(-1)
                    beh = readout_batch(obs, rho_o, cos_min)['role']
                    sel = (obs['alive'] > 0) & (beh >= 0) & (beh <= 2)
                    np.add.at(live_confusion, (z_arg[sel], beh[sel]), 1)
                recorder.add(obs, actions, reward, record=rec if method.dycon else None,
                             m_used=None if method.dycon else rec['m_used'])
                for w in recorder.windows(t):
                    method.push(w)
                if step - prev_update >= update_every:
                    prev_update = step
                    new_stats = method.update(T_r, logger, step)
                    if new_stats:
                        last_stats = new_stats
                        if guard is not None:
                            for line in guard.update(step, new_stats, logger):
                                print(line, flush=True)
                            if not drift_1m and step >= DRIFT_STEP:
                                drift_1m = True
                                print('\n'.join(guard.drift_lines(step, 'at 1M steps')), flush=True)
                episode_return += reward
                obs = nobs
            returns.extend(episode_return.tolist())
            per_step.extend((episode_return / T_ep).tolist())
            live_confusion *= cfg.readout.role_names_decay
            logger.add_scalar('reward', float(np.mean(returns)), step)
            logger.add_scalar('epsilon', epsilon, step)
            logger.add_scalar('reward_per_step', float(np.mean(per_step)), step)
            if flips[1]:
                logger.add_scalar('heading_flip_rate', flips[0] / flips[1], step)
            if curriculum:
                logger.add_scalar('episode_length', T_ep, step)
            progress.update(step=step, reward=float(np.mean(returns)), epsilon=epsilon, T_r=T_r,
                            updates=int(getattr(method.learner, 't', 0)))
            for r in (val_worker.ready() if val_worker else ()):    # Val / periodic results that arrived meanwhile
                apply_result(r)
            if not train_only and time.time() - last_live >= live_every:
                live_snapshot()
                last_live = time.time()
            if it % 10 == 0 and not progress.tty:
                print('it %6d  step %9d  eps %.3f  reward(100) %8.3f  %.0fs%s' % (
                    it, step, epsilon, np.mean(returns), time.time() - started, loss_terms(last_stats)), flush=True)
            last = (it == n_iters - 1) if not curriculum else (step >= tr.total_steps)
            if step >= next_ckpt or last:
                checkpoint()
                while next_ckpt <= step:
                    next_ckpt += tr.checkpoint_every
            if eval_every and (step >= next_eval or last):
                periodic_submit()
                while next_eval <= step:
                    next_eval += eval_every
            it += 1
        if val_worker:
            progress.update(phase='validating')     # the last checkpoints' Val (and periodic) results
            for r in val_worker.ready(wait=True):
                apply_result(r)
    finally:
        if val_worker:
            val_worker.close()
        venv.close()
        if val_file:
            val_file.close()
        logger.close()
    if guard is not None and guard.recent:
        print('\n'.join(guard.drift_lines(step, 'end of training')), flush=True)
    if not train_only:
        live_snapshot()
    progress.update(phase='done')
    done = dict(env_steps=step, best_val=None if best['step'] is None else best, seconds=time.time() - started)
    if train_only:
        done['train_only'] = True
    (out / 'completed.json').write_text(json.dumps(done, indent=2) + '\n')
    print('TRAINING_COMPLETE', cfg.method, cfg.seed, step, out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
