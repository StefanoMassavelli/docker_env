"""Evaluate a checkpoint on stored scenario sets and write M1-M7 + event logs.

Final evaluation of a whole launch (all seeds at once, 1000 stored scenarios each;
see :mod:`dycon.final_eval`)::

    python3 -B -m dycon.evaluate --run TAG [--set S5] [--ckpt best|last|STEP]
    python3 -B -m dycon.evaluate --list-runs

Single checkpoint, several sets, stress tests (inside the container, from the project root)::

    python3 -B -m dycon.evaluate --checkpoint results/TAG/dycon/seed1001/best_val \\
        --scenario_set S5 D3to5 Dvar [--episodes 100] [--p_loss 0.2 --delay 1] [--traces]

Greedy execution (epsilon = 0), T_r fixed at ``consensus.T_r_end`` (brief),
COPA coach mean strategy (as in the project's toolkit evaluator). Every method
and seed replays the same stored scenarios, so results are paired.

Outputs in ``--output`` (default ``<checkpoint>/eval-<sets>``):

* ``episodes.csv``  one row per (set, scenario): M1-M7, the D_* readout
  diagnostics (colour-target accuracy, colour conflicts, colour switches;
  see :mod:`dycon.metrics`) and channel settings;
* ``summary.json``  mean / std / n of every metric per set, plus the names of
  the latent roles matched to behaviour (``role_names``, ``role_purity``);
* ``events.jsonl``  full event log of every episode (offline reward recomputation);
* ``traces.jsonl``  (``--traces``) per-step reward, activity, roles, disagreement.

Stress tests: ``--p_loss`` / ``--delay`` replace the per-episode channel draws
of every scenario by fixed values; ``--K`` / ``--r_c`` change the number of
rounds / the radio range at test time (the weights do not depend on them);
``--eps 0`` keeps the messages (c, psi, plan copies are still received) but removes the averaging
of the plan copies (consensus knockout; ``--K 0`` removes the messages too);
``--reconnect off|rule`` switches the execution-time reconnection rule.
"""
import argparse
import collections
import copy
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from dycon import paths
from dycon.config import derived, load_run_config, validate
from dycon.env.scenario import load_set
from dycon.env.dynamic_env import INVADER_LANDMARK
from dycon.eval_metrics import defence_split
from dycon.metrics import EpisodeTrace, copa_comm, dycon_comm, recompute_reward, write_jsonl
from dycon.readout import DEFEND, colour_conflicts, name_roles, readout


def step_readout(obs, b, cfg, head_logits=None):
    """Behavioural readouts of environment ``b`` at one step, plus the head colour.

    Args:
        obs: Batched observation dict of the vector env.
        b: Environment index.
        head_logits: Optional [B, N, 4] target-head logits (DyCon with a trained head).

    Returns:
        Dict for :meth:`dycon.metrics.EpisodeTrace.add` (``colour``, ``target``,
        ``role``, ``conflicts``, ``head``).
    """
    one = {k: obs[k][b] for k in ('pos', 'vel', 'alive', 'hold', 'e', 'lm_alive')}
    r = readout(one, derived(cfg).rho_o, cfg.readout.cos_min)
    r['conflicts'] = colour_conflicts(r['colour'], r['role'], one['e'], one['lm_alive'])
    r['head'] = None if head_logits is None else np.asarray(head_logits[b]).argmax(-1)
    r['neighbours'] = np.asarray(obs['G'][b]).sum(-1).astype(np.int64)
    return r


def sensed_mask(obs, rec, b, cfg, dycon):
    """What the agents of environment ``b`` sensed at this step, as a [N, N + L] mask.

    Mode B: the tracks ``ob_mask``; mode A: DyCon's own mask ``m``, a baseline's ``m_used``
    (``ms`` for A-QMIX-full, which sees everything).
    """
    if cfg.obs.mode == 'B':
        return np.asarray(obs['ob_mask'][b])
    if not dycon and rec is not None and 'm_used' in rec:
        return np.asarray(rec['m_used'][b])
    return np.asarray(obs['m'][b])


def same_target(target, alive, tol=1e-4):
    """Share of the active robots that aim at the same place as another one (home and "no target" = (0, 0) not counted).

    ``target [N, 2]`` = the decoded targets of a method with a plan (``aux['target']``); counted for every such method alike.
    """
    p = np.asarray(target)[np.asarray(alive) > 0]
    if not len(p):
        return 0.0
    near = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1)) < tol
    shared = (near.sum(-1) > 1) & (np.hypot(p[:, 0], p[:, 1]) > tol)
    return float(shared.mean())


def evaluate_scenarios(method, venv, scenarios, cfg, tag=None, events_path=None, traces_path=None,
                       confusion=None, keep=None, on_chunk=None, extra=None):
    """Run every scenario once (greedy) and return one metrics row per episode.

    Args:
        method: Object from :func:`dycon.methods.build` (weights already loaded).
        venv: :class:`~dycon.env.vec_env.VecEnv` built with the same ``cfg``.
        scenarios: List of scenario dicts.
        cfg: Configuration.
        tag: Dict merged into every row (set name, method, seed, ...).
        events_path / traces_path: Optional JSON-lines outputs.
        confusion: Optional [m, 3] array; the latent-role x behavioural-role
            counts of every episode are added to it (to name the roles).
        keep: Optional list; ``(scenario, trace, event_log)`` of every episode is
            appended to it (offline diagnoses, e.g. ``dycon.diagnose_isolation``).
        on_chunk: Optional callable ``on_chunk(rows)`` after every batch of parallel
            episodes (progress display of :mod:`dycon.final_eval`).
        extra: Optional callable ``extra(event_log) -> dict`` whose items are added
            to each row (task counts of :mod:`dycon.eval_metrics`).

    Returns:
        List of row dicts.
    """
    tag = tag or {}
    B = venv.n
    d_c = derived(cfg).d_c
    T_r = cfg.consensus.T_r_end
    rows = []
    for start in range(0, len(scenarios), B):
        chunk = scenarios[start:start + B]
        padded = chunk + [chunk[-1]] * (B - len(chunk))     # vec env has a fixed size
        obs = venv.reset(padded)
        method.policy.reset(obs)
        traces = [EpisodeTrace() for _ in range(B)]
        steps = [[] for _ in range(B)]
        flips = np.zeros((B, 2))                # mode B: heading flips / applicable agent-steps per episode
        has_flips = False
        stats = [collections.defaultdict(list) for _ in range(B)]      # per-step plan counters (methods with a plan)
        seen = [[] for _ in range(B)]           # invader sensed by some agent (failed-defence split)
        chased = [[] for _ in range(B)]         # some agent behaviourally defending
        for t in range(cfg.env.max_steps):
            if method.dycon:
                actions, rec = method.policy.act(obs, 0.0, T_r)
            else:
                actions, rec = method.policy.act(obs, 0.0, evaluate=True)
            nobs, reward, _, _ = venv.step(actions)
            if 'heading_flip' in nobs:
                has_flips = True
                hf = np.asarray(nobs['heading_flip'])
                flips[:, 0] += (hf == 1).sum(-1)
                flips[:, 1] += (hf >= 0).sum(-1)
            for b in range(len(chunk)):
                if method.dycon:
                    aux = rec['aux']
                    plan = (aux['P'][b], aux['known'][b], obs['G'][b], aux['z'][b])
                    comm = dycon_comm([{k: v[b] for k, v in msg.items()} for msg in rec['msgs']], cfg, d_c)
                    if 'target' in aux:
                        stats[b]['same_target'].append(same_target(aux['target'][b], obs['alive'][b]))
                    for k in aux:
                        if k.startswith('stat_'):           # counters of the agent itself (v4.5: stat_cons_disagree)
                            stats[b][k[5:]].append(float(aux[k][b]))
                    head = aux['target_logits'] if getattr(method, 'has_target_head', False) else None
                else:
                    plan = None
                    comm = copa_comm(method.policy.broadcasts, obs['alive'][b], cfg)
                    head = None
                read = step_readout(obs, b, cfg, head)
                sensed = sensed_mask(obs, rec, b, cfg, method.dycon)
                seen[b].append(bool((sensed[:, sensed.shape[0] + INVADER_LANDMARK] * obs['alive'][b]).any()))
                chased[b].append(bool((np.asarray(read['role']) == DEFEND).any()))
                if method.dycon:
                    read['rally'] = rec['rally'][b]
                traces[b].add(t, reward[b], obs['alive'][b], int(obs['since_event'][b]), plan, comm, read)
                if traces_path is not None:
                    item = dict(t=t, reward=float(reward[b]), alive=obs['alive'][b].astype(int).tolist())
                    item['colour'] = read['colour'].tolist()
                    if read['head'] is not None:
                        item['head_colour'] = read['head'].tolist()
                    if plan is not None:
                        item['role'] = traces[b].role[-1].tolist()
                        item['disagreement'] = traces[b].js[-1]
                    steps[b].append(item)
            obs = nobs
        logs = venv.event_logs()
        for b, sc in enumerate(chunk):
            summary = traces[b].summary(logs[b], cfg.consensus.agreement_js, cfg.assumptions.recovery_window)
            # The event log must reproduce the environment return exactly (offline recomputation).
            if not math.isclose(recompute_reward(logs[b]), summary['M1_reward'], abs_tol=1e-6):
                raise RuntimeError('Event log does not reproduce the episode return')
            row = dict(tag, scenario_id=sc['id'], set=sc['set'], start_n=sc['start_n'],
                       p_loss=sc['channel']['p_loss'], delay=sc['channel']['delay'], **summary)
            if has_flips:
                row['heading_flip_rate'] = float(flips[b, 0] / flips[b, 1]) if flips[b, 1] else math.nan
            if extra is not None:
                row.update(extra(logs[b]))
            row.update({k: float(np.nanmean(v)) if np.isfinite(v).any() else math.nan for k, v in stats[b].items()})
            row.update(defence_split(seen[b], chased[b], logs[b]))
            rows.append(row)
            if keep is not None:
                keep.append((sc, traces[b], logs[b]))
            if confusion is not None and traces[b].confusion is not None:
                confusion += traces[b].confusion
            if events_path is not None:
                write_jsonl(events_path, [dict(tag, set=sc['set'], scenario_id=sc['id'], events=logs[b])])
            if traces_path is not None:
                write_jsonl(traces_path, [dict(tag, set=sc['set'], scenario_id=sc['id'], steps=steps[b])])
        if on_chunk is not None:
            on_chunk(rows)
    return rows


def summarize(rows):
    """Mean, std (ddof 0) and count of every numeric metric, ignoring NaN."""
    keys = [k for k in rows[0] if k.startswith(('M', 'D_')) or k in ('n_composition_events', 'heading_flip_rate')]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        ok = vals[np.isfinite(vals)]
        out[k] = dict(mean=float(ok.mean()) if ok.size else None, std=float(ok.std()) if ok.size else None,
                      n=int(ok.size))
    return out


def load_checkpoint_config(checkpoint):
    """Configuration saved next to a checkpoint (``effective_config.yaml``).

    Merged over the current defaults, so keys added after the checkpoint was
    written (e.g. ``readout``, ``loss.use_target``) get their default values;
    every key saved with the checkpoint keeps its saved value. A checkpoint from
    before the reconnection feature is replayed with ``reconnect.mode = off``
    (:func:`dycon.config.load_run_config`).
    """
    return load_run_config(Path(checkpoint) / 'effective_config.yaml')


def stress(scenarios, p_loss=None, delay=None):
    """Copies of ``scenarios`` with fixed channel settings (stress tests)."""
    out = copy.deepcopy(scenarios)
    for sc in out:
        if p_loss is not None:
            sc['channel']['p_loss'] = float(p_loss)
        if delay is not None:
            sc['channel']['delay'] = int(delay)
    return out


def main(argv=None):
    """CLI entry point (see module docstring).

    Without ``--checkpoint`` the manual final evaluation of :mod:`dycon.final_eval`
    runs instead (``--run TAG``, ``--list-runs``; no flag = the last training).
    """
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    if not any(a == '--checkpoint' or a.startswith('--checkpoint=') for a in argv) and \
            not any(a in ('-h', '--help') for a in argv):
        from dycon import final_eval
        return final_eval.main(argv)
    from dycon.commands import epilog
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog='Final-evaluation flags (--run, --list-runs, --ckpt, --set, --episodes): '
                                            'python3 -B -m dycon.final_eval --help\n' + epilog())
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--scenario_set', nargs='+', required=True)
    parser.add_argument('--episodes', type=int, help='use only the first N scenarios of each set')
    parser.add_argument('--p_loss', type=float, help='stress test: fixed message-loss probability')
    parser.add_argument('--delay', type=int, help='stress test: fixed message delay (steps)')
    parser.add_argument('--K', type=int, help='consensus rounds at test time')
    parser.add_argument('--eps', type=float, help='consensus step size at test time (0 = messages still received, '
                        'no averaging of the plan copies; knockout of the consensus alone)')
    parser.add_argument('--r_c', type=float, help='communication radius (fraction of L) at test time')
    parser.add_argument('--reconnect', choices=['off', 'rule'],
                        help='test-time override of the reconnection rule (obs / shaping change training only)')
    parser.add_argument('--solid', action='store_true', help='agents cannot overlap (env.solid_agents)')
    parser.add_argument('--n_envs', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--traces', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    cfg = load_checkpoint_config(args.checkpoint)
    if args.device:
        cfg.device = args.device
    if args.K is not None:
        cfg.consensus.K = args.K
    if args.eps is not None:
        cfg.consensus.eps = args.eps
    if args.r_c is not None:
        cfg.env.r_c_frac = args.r_c
    if args.reconnect is not None:
        if cfg.reconnect.mode in ('obs', 'shaping') and args.reconnect == 'rule':
            raise SystemExit('this checkpoint was trained with reconnect=%s; only --reconnect off/rule on rule/off runs'
                             % cfg.reconnect.mode)
        cfg.reconnect.mode = args.reconnect
    # Multi-invader sets (S5_inv2 / S5_inv3, dycon/scenarios_multi_invader.py): the environment needs the invader count.
    from dycon.scenarios_multi_invader import n_invaders_of, set_env_for
    counts = {name: n_invaders_of(load_set(name)) for name in args.scenario_set}
    if len(set(counts.values())) > 1:
        raise SystemExit('evaluate the sets with different invader counts separately: %s' % counts)
    if len({'scarce' in name for name in args.scenario_set}) > 1:
        raise SystemExit('evaluate the scarce sets separately')
    set_env_for(cfg, load_set(args.scenario_set[0]))
    cfg.env.solid_agents = bool(args.solid)
    validate(cfg)
    out = args.output or args.checkpoint / ('eval-' + '-'.join(args.scenario_set))
    out.mkdir(parents=True, exist_ok=False)
    paths.setup()
    from dycon.env.vec_env import VecEnv
    from dycon.methods import build, dims_from_obs
    venv = VecEnv(cfg, args.n_envs or cfg.evaluation.n_envs, cfg.seed)   # before CUDA is initialised
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    method = build(cfg, dims_from_obs(venv.reset(), cfg), train=False)
    method.load_for_eval(args.checkpoint)
    all_rows, summary, roles = [], {}, {}
    for name in args.scenario_set:
        scenarios = stress(load_set(name), args.p_loss, args.delay)[:args.episodes]
        tag = dict(method=cfg.method, seed=cfg.seed, checkpoint=str(args.checkpoint), obs_mode=cfg.obs.mode,
                   K=cfg.consensus.K, r_c_frac=cfg.env.r_c_frac, reconnect=cfg.reconnect.mode)
        confusion = np.zeros((cfg.model.n_roles, 3))
        rows = evaluate_scenarios(method, venv, scenarios, cfg, tag, out / 'events.jsonl',
                                  out / 'traces.jsonl' if args.traces else None, confusion)
        summary[name] = summarize(rows)
        if method.dycon:
            names, purity = name_roles(confusion)
            roles[name] = dict(role_names=names, role_purity=purity, confusion=confusion.tolist())
        all_rows += rows
        print(json.dumps({name: {k: v['mean'] for k, v in summary[name].items()}}), flush=True)
    venv.close()
    with (out / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (out / 'summary.json').write_text(json.dumps(dict(
        checkpoint=str(args.checkpoint), method=cfg.method, seed=cfg.seed, obs_mode=cfg.obs.mode,
        K=cfg.consensus.K, eps=cfg.consensus.eps, r_c_frac=cfg.env.r_c_frac, p_loss_override=args.p_loss, delay_override=args.delay,
        T_r=cfg.consensus.T_r_end, epsilon=0.0, sets=summary, roles=roles,
        readout=dict(cfg.readout), has_target_head=bool(getattr(method, 'has_target_head', False))),
        indent=2) + '\n')
    print('EVALUATION_COMPLETE', out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
