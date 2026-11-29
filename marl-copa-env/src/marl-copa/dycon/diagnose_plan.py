"""Plan diagnostic of trained checkpoints (user, 2026-11-21): were the plans near-uniform WITHOUT a complementarity term?

Usage (inside the container, from the project root; or ``bash scripts/diagnose_plan.sh``)::

    python3 -B -m dycon.diagnose_plan --runs tr_A1 tr_Bego1 [--steps 5000000 last] [--episodes 64]
        [--set val] [--device cuda] [--output docs/diagnosis_plan.md]

No training and no change to any run: every selected checkpoint (the one closest to each ``--steps`` value, ``last`` =
the final one) of every DyCon seed is replayed greedily on the first ``--episodes`` scenarios of the stored set, twice:
at the execution temperature ``T_r_end`` and at the training temperature of that step (:func:`dycon.config.anneal_T_r`).

Measured per checkpoint and temperature:

* plan rows: mean ``H(P_i[j]) / ln m`` over the held rows of active copies; the fraction of rows with
  ``H / ln m >= 0.9``; the fraction of env-steps whose mean row entropy is ``>= 0.9`` ("near-uniform steps");
  the same on invader-active steps;
* own roles ``z_i`` on invader-active steps (>= 2 active agents): ``same_dominant`` = fraction of steps in which
  every active agent has the same argmax, and ``sharp_overlap`` = mean ``<onehot(z_i), onehot(z_j)>`` over active
  pairs (i.e. the share of pairs with the same dominant role);
* failed defences (:func:`dycon.eval_metrics.defence_split`), split two ways: "nobody had sensed the invader" vs
  "sensed, but no agent's dominant latent role is named ``defend``" (``role_names.json`` of the checkpoint) vs
  "sensed and a defender assigned"; and the behavioural split of :mod:`dycon.evaluate` (sensed, nobody chased);
* at the training temperature: ``L_MI`` (and its NLL / role entropy), L_TD and the plan terms recomputed on replay
  windows of these episodes with the checkpoint's posterior (:meth:`dycon.learner.DyConLearner.loss_terms`, no
  gradient step), next to the logged medians of ``mi_loss`` / ``mi_nll`` around that step.

The global state (invader alive, ``ms``) is used here for the diagnostic only.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

NEAR_UNIFORM = 0.9


def row_entropy(P, known, alive):
    """Normalised entropy ``H / ln m`` of the held rows of active copies (1-D array) of one env-step."""
    m = P.shape[-1]
    sel = (known > 0) & (alive[:, None] > 0)
    rows = P[sel]
    if rows.size == 0:
        return np.zeros(0)
    rows = rows / np.clip(rows.sum(-1, keepdims=True), 1e-12, None)
    return -(rows * np.log(rows + 1e-12)).sum(-1) / math.log(m)


def own_role_stats(z, alive):
    """``(same_dominant, sharp_overlap)`` of one env-step (None if fewer than 2 active agents)."""
    idx = np.flatnonzero(alive > 0)
    if idx.size < 2:
        return None
    arg = z[idx].argmax(-1)
    pairs = [(a, b) for k, a in enumerate(arg) for b in arg[k + 1:]]
    return float(np.all(arg == arg[0])), float(np.mean([a == b for a, b in pairs]))


def defender_assigned(z, alive, defend_roles):
    """True if some active agent's dominant latent role is named ``defend``."""
    idx = np.flatnonzero(alive > 0)
    return bool(idx.size and np.isin(z[idx].argmax(-1), defend_roles).any())


class Acc:
    """Running sums of the diagnostic statistics."""
    def __init__(self):
        self.s = {}

    def add(self, key, value, n=1):
        """Add ``value`` (a sum over ``n`` items)."""
        a, b = self.s.get(key, (0.0, 0))
        self.s[key] = (a + float(value), b + n)

    def mean(self, key):
        """Mean (NaN if empty)."""
        a, b = self.s.get(key, (0.0, 0))
        return a / b if b else float('nan')

    def total(self, key):
        """Sum."""
        return self.s.get(key, (0.0, 0))[0]


def pick_checkpoints(run_dir, wanted):
    """``[(label, step, path)]``: the checkpoint closest to each wanted step ('last' = the final one)."""
    ck = sorted(p for p in (Path(run_dir) / 'checkpoints').glob('step_*') if (p / 'agent.th').exists())
    if not ck:
        return []
    steps = [int(p.name.split('_')[1]) for p in ck]
    out = []
    for w in wanted:
        k = len(ck) - 1 if w == 'last' else int(np.argmin([abs(s - int(w)) for s in steps]))
        out.append((str(w), steps[k], ck[k]))
    return out


def logged_medians(run_dir, step, tags=('mi_loss', 'mi_nll', 'role_entropy', 'q_loss'), half=100000):
    """Medians of logged training scalars within ``step +- half`` (``metrics.csv``)."""
    vals = {t: [] for t in tags}
    path = Path(run_dir) / 'metrics.csv'
    if not path.exists():
        return {}
    with open(path, newline='') as f:
        rows = csv.reader(f)
        next(rows, None)
        for row in rows:
            if len(row) == 3 and row[1] in vals and abs(int(float(row[0])) - step) <= half:
                vals[row[1]].append(float(row[2]))
    return {t: float(np.median(v)) if v else float('nan') for t, v in vals.items()}


def diagnose_checkpoint(path, step, scenarios, n_envs, device, mi_batches=8):
    """Every statistic of one checkpoint (dict keyed by temperature label 'exec' / 'train', plus 'mi')."""
    import torch
    from dycon.config import anneal_T_r, derived
    from dycon.env.dynamic_env import INVADER_LANDMARK
    from dycon.env.vec_env import VecEnv
    from dycon.eval_metrics import defence_split
    from dycon.evaluate import load_checkpoint_config, sensed_mask, step_readout
    from dycon.methods import build, dims_from_obs
    from dycon.readout import DEFEND
    from dycon.rollout import WindowRecorder
    cfg = load_checkpoint_config(path)
    cfg.device = device
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    names = json.loads((Path(path) / 'role_names.json').read_text()).get('role_names', []) \
        if (Path(path) / 'role_names.json').exists() else []
    defend_roles = [r for r, n in enumerate(names) if n == 'defend']
    venv = VecEnv(cfg, n_envs, cfg.seed, in_process=True)
    method = build(cfg, dims_from_obs(venv.reset(), cfg), train=True)
    method.load_for_eval(path)
    learner = method.learner
    learner.posterior.load_state_dict(torch.load(Path(path) / 'posterior.th', map_location=torch.device(device)))
    learner.posterior.eval()
    T_train = anneal_T_r(cfg, step)
    out = {}
    try:
        for label, T_r in (('exec', cfg.consensus.T_r_end), ('train', T_train)):
            acc = Acc()
            collect = label == 'train'
            for start in range(0, len(scenarios), n_envs):
                chunk = scenarios[start:start + n_envs]
                padded = chunk + [chunk[-1]] * (n_envs - len(chunk))
                obs = venv.reset(padded)
                method.policy.reset(obs)
                rec_w = WindowRecorder(n_envs, derived(cfg).window, True, cfg.obs.mode,
                                       hold_events=bool(cfg.loss.get('coh_reset_on_events', False)))
                rec_w.reset()
                seen = [[] for _ in chunk]
                assigned = [[] for _ in chunk]
                chased = [[] for _ in chunk]
                ret = np.zeros(len(chunk))
                for t in range(cfg.env.max_steps):
                    actions, rec = method.policy.act(obs, 0.0, T_r)
                    nobs, reward, _, _ = venv.step(actions)
                    if collect:
                        rec_w.add(obs, actions, reward, record=rec)
                        for w in rec_w.windows(t):
                            method.push(w)
                    aux = rec['aux']
                    for b in range(len(chunk)):
                        alive = np.asarray(obs['alive'][b])
                        N = alive.shape[0]
                        H = row_entropy(aux['P'][b], aux['known'][b], alive)
                        ms = np.asarray(obs['ms'][b])
                        inv = bool(ms[:, N + INVADER_LANDMARK].max() > 0)
                        sets = ('all', 'inv') if inv else ('all',)
                        for k in sets:
                            if H.size:
                                acc.add(k + '_H', H.sum(), H.size)
                                acc.add(k + '_rows_uniform', (H >= NEAR_UNIFORM).sum(), H.size)
                                acc.add(k + '_steps_uniform', float(H.mean() >= NEAR_UNIFORM))
                            st = own_role_stats(aux['z'][b], alive)
                            if st is not None:
                                acc.add(k + '_same_dominant', st[0])
                                acc.add(k + '_sharp_overlap', st[1])
                        sensed = sensed_mask(obs, rec, b, cfg, True)
                        seen[b].append(bool((sensed[:, sensed.shape[0] + INVADER_LANDMARK] * alive).any()))
                        assigned[b].append(defender_assigned(aux['z'][b], alive, defend_roles))
                        chased[b].append(bool((np.asarray(step_readout(obs, b, cfg)['role']) == DEFEND).any()))
                        ret[b] += reward[b]
                    obs = nobs
                logs = venv.event_logs()
                for b in range(len(chunk)):
                    acc.add('M1', ret[b])
                    for name, flag in (('assigned', assigned[b]), ('chased', chased[b])):
                        for k, v in defence_split(seen[b], flag, logs[b]).items():
                            if not k.startswith('defense_success'):
                                acc.add('%s:%s' % (name, k), v, 0)
            out[label] = dict(T_r=T_r, **{k: acc.mean(k) for k in acc.s if ':' not in k},
                              **{k: acc.total(k) for k in acc.s if ':' in k})
        # L_MI and the other terms on replay windows of the training-temperature episodes (no gradient step).
        mi = Acc()
        with torch.no_grad():
            for _ in range(mi_batches):
                if len(learner.buffer) < cfg.training.batch_size:
                    break
                b = learner._batch_to_torch(learner.buffer.sample(cfg.training.batch_size))
                _, named, _ = learner.loss_terms(b, T_train, step)
                for k in ('mi_loss', 'mi_nll', 'role_entropy', 'q_loss', 'div_loss', 'cap_loss', 'ent_loss',
                          'plan_entropy_frac'):
                    if k in named:                       # old training (--legacy): no plan terms logged
                        mi.add(k, float(named[k]))
        out['mi'] = {k: mi.mean(k) for k in mi.s}
        out['lambda_m'] = float(cfg.loss.lambda_m)
        out['use_mi'] = bool(cfg.loss.use_mi)
        out['role_names'] = names
    finally:
        venv.close()
    return out


def fmt(x, pct=False):
    """Short number text."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return '-'
    return '%.1f %%' % (100 * x) if pct else '%.3f' % x


def markdown(results, episodes, set_name):
    """Report tables (one row per checkpoint)."""
    lines = ['# Plan diagnostic of the losses-off runs (`dycon/diagnose_plan.py`)', '',
             'First %d `%s` scenarios per checkpoint, greedy. H = row entropy / ln m (held rows of active copies). '
             'Near-uniform = H >= %.1f. inv = invader-active steps (global state, diagnostic only).'
             % (episodes, set_name, NEAR_UNIFORM), '']
    for label, title in (('exec', 'execution temperature T_r_end'), ('train', 'training temperature at that step')):
        lines += ['## Plan rows, %s' % title, '',
                  '| run | ckpt step | T_r | H mean | rows H>=0.9 | steps H>=0.9 | H mean (inv) | rows H>=0.9 (inv) | '
                  'steps H>=0.9 (inv) | same dominant (inv) | sharp overlap (inv) | M1 |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for r in results:
            d = r[label]
            lines.append('| %s | %s | %.2f | %s | %s | %s | %s | %s | %s | %s | %s | %.1f |' % (
                r['run'], '{:,}'.format(r['step']), d['T_r'], fmt(d.get('all_H')), fmt(d.get('all_rows_uniform'), True),
                fmt(d.get('all_steps_uniform'), True), fmt(d.get('inv_H')), fmt(d.get('inv_rows_uniform'), True),
                fmt(d.get('inv_steps_uniform'), True), fmt(d.get('inv_same_dominant'), True),
                fmt(d.get('inv_sharp_overlap'), True), d.get('M1', float('nan'))))
        lines.append('')
    lines += ['## Failed defences (execution temperature; counts summed over the episodes)', '',
              '| run | ckpt step | failed: nobody sensed | sensed, no defender assigned (latent) | sensed, assigned | '
              'sensed, nobody chased (behaviour) | sensed, chased |', '|---|---|---|---|---|---|---|']
    for r in results:
        d = r['exec']
        lines.append('| %s | %s | %d | %d | %d | %d | %d |' % (
            r['run'], '{:,}'.format(r['step']), d.get('assigned:def_fail_unseen', 0),
            d.get('assigned:def_fail_seen_unchased', 0), d.get('assigned:def_fail_seen_chased', 0),
            d.get('chased:def_fail_seen_unchased', 0), d.get('chased:def_fail_seen_chased', 0)))
    lines += ['', '## L_MI (training temperature; replay windows of these episodes, no gradient step)', '',
              '| run | ckpt step | use_mi | lambda_m | L_MI | NLL | H(z) | L_TD | lambda_m L_MI / L_TD | '
              'logged L_MI (median +-100k) | logged NLL | logged H(z) |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        m, lg = r['mi'], r['logged']
        ratio = r['lambda_m'] * m.get('mi_loss', float('nan')) / max(abs(m.get('q_loss', float('nan'))), 1e-12)
        lines.append('| %s | %s | %s | %g | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            r['run'], '{:,}'.format(r['step']), r['use_mi'], r['lambda_m'], fmt(m.get('mi_loss')), fmt(m.get('mi_nll')),
            fmt(m.get('role_entropy')), fmt(m.get('q_loss')), '%.3f %%' % (100 * ratio) if math.isfinite(ratio) else '-', fmt(lg.get('mi_loss')),
            fmt(lg.get('mi_nll')), fmt(lg.get('role_entropy'))))
    return '\n'.join(lines) + '\n'


def main(argv=None):
    """CLI entry point (see module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', nargs='+', required=True, help='TAG or TAG/dycon/seedN')
    parser.add_argument('--steps', nargs='+', default=['5000000', 'last'], help='checkpoint steps (closest) or "last"')
    parser.add_argument('--episodes', type=int, default=64)
    parser.add_argument('--set', default='val', help='stored scenario set (default val)')
    parser.add_argument('--n-envs', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path, help='markdown report (default: print only)')
    parser.add_argument('--json', type=Path, help='raw results as JSON')
    args = parser.parse_args(argv)
    from dycon.env.scenario import load_set
    from dycon.final_eval import RESULTS, seed_runs
    scenarios = load_set(args.set)[:args.episodes]
    results = []
    for spec in args.runs:
        for run_id, run_dir in seed_runs(spec, RESULTS):
            if '/dycon/' not in '/%s/' % run_id:
                continue
            for label, step, path in pick_checkpoints(run_dir, args.steps):
                print('[diagnose_plan] %s  %s -> step %s' % (run_id, label, '{:,}'.format(step)), flush=True)
                r = diagnose_checkpoint(path, step, scenarios, args.n_envs, args.device)
                r.update(run=run_id, step=step, logged=logged_medians(run_dir, step))
                results.append(r)
    text = markdown(results, len(scenarios), args.set)
    print(text, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1, default=float))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
