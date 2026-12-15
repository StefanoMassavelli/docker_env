"""Strategy matrix across checkpoints (task 3): record every agent's plan copy on one fixed scenario.

With ``--strategy_matrix`` (default OFF), ``dycon.train`` calls
:func:`record_checkpoint` at every checkpoint. It replays ONE fixed val35
scenario (``assumptions.strategy_scenario``, a static team like training;
user choice) greedily (epsilon 0, T_r = T_r_end) and stores, per step:

* ``P_own [T, N, N, m]``: agent i's own plan copy P_i^(K) (rows = agent id j,
  columns = roles), NaN where agent i is absent or does not hold row j;
* ``D [T]``: consensus disagreement (mean JS divergence between connected
  copies on shared rows, as M5; NaN when there is no connected pair);
* ``alive [T, N]``: active agent ids;
* ``events``: join / leave events of the scenario (``[step, slot, +1|-1]``;
  empty for a static team, kept so the format also fits dynamic scenarios);
* ``role_names``: the latent roles matched to behaviour at this checkpoint;
* the scene of every step, for the page's synchronised animation and the GIF export
  (:func:`state_frames`): ``agent_pos [T, N, 2]``, ``hold [T, N]``, ``lm_pos [T, L, 2]``,
  ``lm_alive [T, L]``, ``lm_type [T, L]`` (0 home, 1-3 colours, 4 invader), ``lm_size [L]``,
  ``links [T, N, N]`` (radio links delivered), ``ret [T]`` (team return so far), and in
  mode B ``heading [T, N]`` with ``fov_rad`` / ``fov_range`` (sim units). ``obs_mode`` always.
  Recordings made before these fields existed still load (the page then shows no animation).

Saved as ``<run>/strategy/step_XXXXXXXXX.npz`` (compressed, ~50 kB).

Backfill for runs trained without the flag (reads the saved checkpoints)::

    python3 -B -m dycon.strategy --run results/TAG/dycon/seed1001 [--every 1] [--device cuda] [--rerecord]

``--rerecord`` also replays recordings made before the scene was stored (animation / GIF export).

The replay never touches the training state: it uses its own environment
object and its own policy wrapper around the (read-only) agent, runs under
``torch.no_grad`` and inside :func:`isolated_rng`, which restores the torch
(CPU and CUDA), numpy-global and python ``random`` generators afterwards (the
environment reseeds numpy's global RNG at reset; epsilon-greedy draws torch
random numbers even with epsilon 0).
"""
import contextlib
import random
from pathlib import Path

import numpy as np
import torch

from dycon.metrics import plan_step_stats


@contextlib.contextmanager
def isolated_rng():
    """Run a block without consuming or changing any global random stream."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() and torch.cuda.is_initialized() \
        else []
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def replay(agent, cfg, scenario):
    """Greedy replay of ``scenario`` with ``agent``; returns the arrays of the npz (see module docstring)."""
    from dycon.env.dynamic_env import DynamicResourceEnv
    from dycon.env.vec_env import stack
    from dycon.rollout import DyConPolicy
    env = DynamicResourceEnv(cfg)
    obs1 = env.reset(scenario)
    policy = DyConPolicy(agent, cfg.obs.mode, torch.device(cfg.device), cfg)   # own wrapper: own carried state
    obs = stack([obs1])
    policy.reset(obs)
    N, m, T = env.n, cfg.model.n_roles, cfg.env.max_steps
    P_own = np.full((T, N, N, m), np.nan, dtype=np.float32)
    D = np.full(T, np.nan, dtype=np.float32)
    alive = np.zeros((T, N), dtype=bool)
    L = len(env.world.landmarks)
    scene = dict(agent_pos=np.zeros((T, N, 2), np.float32), hold=np.zeros((T, N), np.int8),
                 lm_pos=np.zeros((T, L, 2), np.float32), lm_alive=np.zeros((T, L), bool),
                 lm_type=np.zeros((T, L), np.int8), links=np.zeros((T, N, N), bool), ret=np.zeros(T, np.float32),
                 lm_size=np.array([lm.size for lm in env.world.landmarks], np.float32))
    mode_b = cfg.obs.mode == 'B'
    if mode_b:
        scene['heading'] = np.zeros((T, N), np.float32)
    total = 0.0
    with torch.no_grad():
        for t in range(T):
            actions, rec = policy.act(obs, 0.0, cfg.consensus.T_r_end)
            P, known = rec['aux']['P'][0], rec['aux']['known'][0]
            act = obs1['alive'] > 0
            alive[t] = act
            hold = (known > 0) & act[:, None]
            P_own[t] = np.where(hold[..., None], P, np.nan)
            D[t] = plan_step_stats(P, known, obs1['G'])[0]
            w = env.world
            scene['agent_pos'][t] = [a.state.p_pos for a in w.agents]
            scene['hold'][t] = [int(a.hold) if a.alive else 0 for a in w.agents]
            scene['lm_pos'][t] = [lm.state.p_pos for lm in w.landmarks]
            scene['lm_alive'][t] = [bool(lm.alive) for lm in w.landmarks]
            scene['lm_type'][t] = [int(lm.type) for lm in w.landmarks]
            lk = np.asarray(obs1['links'])
            scene['links'][t] = lk.max(0) > 0 if lk.size else False
            scene['ret'][t] = total
            if mode_b:
                scene['heading'][t] = env.sensing.heading
            obs1, reward, _, _ = env.step(actions[0])
            total += float(reward)
            obs = stack([obs1])
    events = np.array([[e['step'], e['slot'], 1 if e['kind'] == 'join' else -1] for e in scenario['events']],
                      dtype=np.int64).reshape(-1, 3)
    out = dict(P_own=P_own, D=D, alive=alive, events=events, obs_mode=np.array(cfg.obs.mode), **scene)
    if mode_b:
        out.update(fov_rad=np.float32(env.sensing.fov), fov_range=np.float32(env.sensing.range))
    return out


def record_checkpoint(method, cfg, run_dir, step, role_names=None):
    """Replay the fixed scenario with the current weights and save ``strategy/step_XXXXXXXXX.npz``.

    Returns:
        Path of the file written.
    """
    from dycon.env.scenario import load_set
    scenario = load_set(cfg.evaluation.val_set)[int(cfg.assumptions.strategy_scenario)]
    with isolated_rng():
        data = replay(method.agent, cfg, scenario)
    role_names = job_names(cfg) or role_names
    out = Path(run_dir) / 'strategy'
    out.mkdir(exist_ok=True)
    path = out / ('step_%09d.npz' % int(step))
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, step=np.int64(step), scenario_id=np.int64(scenario['id']),
                        role_names=np.array(role_names or ['role %d' % k for k in range(cfg.model.n_roles)]), **data)
    tmp.replace(path)
    return path


def load_index(run_dir):
    """Steps with a recorded strategy matrix (sorted)."""
    d = Path(run_dir) / 'strategy'
    return sorted(int(p.stem[5:]) for p in d.glob('step_*.npz') if not p.stem.endswith('.tmp')) if d.exists() else []


ROLE_LETTERS = {'collect': 'c', 'defend': 'D', 'deliver': 'r'}   # strategy page letters (r = deliver / retrieve)
# DyCon v4 (2026-12-07): the plan is over 5 named job types; letters and colours fixed by the user.
V4_JOB_NAMES = ('harvest red', 'harvest green', 'harvest blue', 'intercept', 'scout')
V4_LETTERS = dict(zip(V4_JOB_NAMES, 'RGBIS'))


def job_names(cfg):
    """The v4 job names when ``cfg`` is a DyCon v4 run (5 job types), else None (latent roles)."""
    try:
        v4 = cfg.get('v4') or {}
        v5 = cfg.get('v5') or {}                 # DyCon v5 jobs are unnamed (map slots / latent): no v4 names
        on = bool(v4.get('enabled', False)) and not bool(v5.get('enabled', False)) \
            and int(cfg.model.n_roles) == len(V4_JOB_NAMES)
    except (AttributeError, TypeError, KeyError):
        return None
    return list(V4_JOB_NAMES) if on else None


def role_letters(names):
    """One letter per role from its (display) name: v4 jobs R / G / B / I / S; latent roles c / D / r, else the
    latent index as text.

    Names below the purity threshold look like ``role 2 (~deliver)``; they still get
    the letter of the behaviour they were matched to.
    """
    out = []
    for k, name in enumerate(names):
        if str(name) in V4_LETTERS:
            out.append(V4_LETTERS[str(name)])
            continue
        hit = [letter for word, letter in ROLE_LETTERS.items() if word in str(name)]
        out.append(hit[0] if hit else str(k))
    return out


def is_job_plan(letters):
    """Whether a recording's roles are the v4 jobs (the matrix then shows letter, probability and temperature)."""
    return len(letters) == len(V4_JOB_NAMES) and set(letters) == set('RGBIS')


def temperature_rgb(rgb, p, grey=128):
    """Role colour at confidence p: blended toward neutral grey by ``1 - p`` (the user's "role temperature")."""
    p = float(min(max(p, 0.0), 1.0))
    return tuple(int(round(c * p + grey * (1 - p))) for c in rgb)


def ink(rgb):
    """Black or white text, whichever contrasts with the fill ``rgb``."""
    r, g, b = rgb[:3]
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 140 else (255, 255, 255)


def load_json(run_dir, step):
    """One checkpoint's recording as JSON-ready lists (NaN -> None)."""
    with np.load(Path(run_dir) / 'strategy' / ('step_%09d.npz' % int(step))) as z:
        def clean(a):
            a = np.asarray(a, dtype=float)
            return np.where(np.isfinite(a), np.round(a, 4), np.nan).tolist()
        P = clean(z['P_own'])
        D = clean(z['D'])
        nan_to_none = lambda x: [nan_to_none(v) for v in x] if isinstance(x, list) else (None if x != x else x)  # noqa: E731
        names = [str(r) for r in z['role_names']]
        out = dict(step=int(z['step']), scenario_id=int(z['scenario_id']), role_names=names,
                   role_letters=role_letters(names), P_own=nan_to_none(P), D=nan_to_none(D),
                   alive=z['alive'].astype(int).tolist(), events=z['events'].tolist(), anim=None)
        if 'agent_pos' in z.files:
            anim = {k: np.round(z[k].astype(float), 4).tolist() for k in ('agent_pos', 'lm_pos', 'lm_size', 'ret')}
            anim.update({k: z[k].astype(int).tolist() for k in ('hold', 'lm_alive', 'lm_type', 'links')})
            anim['obs_mode'] = str(z['obs_mode'])
            if 'heading' in z.files:
                anim.update(heading=np.round(z['heading'].astype(float), 4).tolist(), fov_rad=float(z['fov_rad']),
                            fov_range=float(z['fov_range']))
            out['anim'] = anim
        if 'B_job' in z.files:                   # DyCon v4.2 claim tables (dycon42/viz.py): one claim per cell
            for k in ('B_job', 'B_src', 'B_slot'):
                out[k] = z[k].astype(int).tolist()
            for k in ('B_cert', 'own_soft', 'rounds'):
                out[k] = np.round(z[k].astype(float), 4).tolist()
        return out


# ----------------------------------------------------------------------------- GIF export
LETTER_RGB = {'c': (56, 189, 248), 'D': (236, 72, 153), 'r': (132, 204, 22),       # same colours as the page
              'R': (220, 38, 38), 'G': (22, 163, 74), 'B': (37, 99, 235), 'I': (0, 0, 0), 'S': (255, 255, 255)}
ROLE_RGB = [(56, 189, 248), (236, 72, 153), (132, 204, 22), (250, 204, 21), (167, 139, 250)]
LM_RGB = {0: (17, 17, 17), 1: (239, 68, 68), 2: (34, 197, 94), 3: (59, 130, 246), 4: (0, 0, 0)}
FX = 8                                           # frames of the join / leave effect


def own_roles(P_own):
    """Own role per step and agent: argmax of the diagonal row (-1 where absent / unknown)."""
    P = np.asarray(P_own, dtype=float)
    T, N = P.shape[:2]
    out = np.full((T, N), -1, dtype=np.int64)
    for j in range(N):
        d = P[:, j, j]
        ok = np.isfinite(d).all(-1)
        out[ok, j] = d[ok].argmax(-1)
    return out


def state_frames(path, size=520):
    """PIL frames of one recording, drawn from its stored per-step scene (same content as the page).

    Agents are coloured by their own current role (matrix colours), white dot = carrying; home,
    resources, invader (rhombus); radio links; mode-B cones; expanding green ring on a join and a
    shrinking red ring on a leave.

    Raises:
        ValueError: The recording has no stored scene (made before the animation existed).
    """
    from PIL import Image, ImageDraw
    with np.load(path) as z:
        if 'agent_pos' not in z.files:
            raise ValueError('this recording has no stored scene; re-record it with '
                             'python3 -B -m dycon.strategy --run results/<TAG>/dycon/seed<N> --rerecord')
        d = {k: z[k] for k in z.files}
    names = [str(r) for r in d['role_names']]
    letters = role_letters(names)
    colour = [LETTER_RGB.get(letters[k], ROLE_RGB[k % len(ROLE_RGB)]) for k in range(len(names))]
    roles = own_roles(d['P_own'])
    T, N = d['alive'].shape
    events = d['events'].reshape(-1, 3)
    bar = 26
    scale = size / 2.0
    px = lambda p: (int((p[0] + 1) / 2 * size), int((1 - p[1]) / 2 * size) + bar)   # noqa: E731
    frames = []
    for t in range(T):
        img = Image.new('RGB', (size, size + bar), (153, 153, 153))
        dr = ImageDraw.Draw(img, 'RGBA')
        dr.rectangle([0, 0, size, bar], fill=(26, 18, 11))
        dr.text((8, 7), 't = %d   agents = %d   return = %.1f   step %s' % (
            t, int(d['alive'][t].sum()), float(d['ret'][t]), '{:,}'.format(int(d['step']))), fill=(255, 247, 237))
        act = d['alive'][t]
        if 'heading' in d:
            r = int(float(d['fov_range']) * scale)
            half = np.degrees(float(d['fov_rad']) / 2)
            for j in np.flatnonzero(act):
                cx, cy = px(d['agent_pos'][t, j])
                th = np.degrees(float(d['heading'][t, j]))
                dr.pieslice([cx - r, cy - r, cx + r, cy + r], -th - half, -th + half, fill=(255, 255, 255, 45),
                            outline=(255, 255, 255, 140))
        for i in range(N):
            for j in range(i + 1, N):
                if d['links'][t, i, j] or d['links'][t, j, i]:
                    dr.line([px(d['agent_pos'][t, i]), px(d['agent_pos'][t, j])], fill=(255, 221, 120, 220),
                            width=3 if (d['links'][t, i, j] and d['links'][t, j, i]) else 1)
        for k in range(d['lm_pos'].shape[1]):
            if not d['lm_alive'][t, k]:
                continue
            cx, cy = px(d['lm_pos'][t, k])
            rr = max(3, int(float(d['lm_size'][k]) * scale))
            typ = int(d['lm_type'][t, k])
            if typ == 4:
                rr = int(rr * 1.6)
                dr.polygon([(cx, cy - rr), (cx + rr, cy), (cx, cy + rr), (cx - rr, cy)], fill=(0, 0, 0, 255))
            else:
                dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=LM_RGB.get(typ, (90, 90, 90)) + (255,),
                           outline=(20, 20, 20, 255), width=2)
        for step, slot, sign in events:
            age = t - int(step)
            if 0 <= age < FX:
                f = age / float(FX)
                p = d['agent_pos'][t if sign > 0 else max(0, int(step) - 1), int(slot)]
                cx, cy = px(p)
                rr = int((10 + 22 * f) if sign > 0 else (32 - 22 * f))
                col = (74, 222, 128) if sign > 0 else (248, 113, 113)
                dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col + (int(255 * (1 - 0.6 * f)),), width=3)
        for j in np.flatnonzero(act):
            cx, cy = px(d['agent_pos'][t, j])
            k = int(roles[t, j])
            col = colour[k] if k >= 0 else (249, 115, 22)
            dr.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=col + (255,), outline=(20, 20, 20, 255), width=2)
            if int(d['hold'][t, j]) > 0:
                dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 255, 255, 255))
            dr.text((cx + 11, cy - 14), '%d %s' % (j, letters[k] if k >= 0 else ''), fill=(20, 20, 20, 255))
        frames.append(img)
    return frames


def export_gif(path, out, fps=10):
    """Write the recording at ``path`` (an npz) as a GIF at ``out``; returns ``out``.

    DyCon v4.2 recordings (claim tables) get the scene next to the agents x agents matrix (:mod:`dycon42.viz`).
    """
    with np.load(path) as z:
        v42 = 'B_job' in z.files
    if v42:
        from dycon42.viz import state_frames as v42_frames
        frames = v42_frames(path)
    else:
        frames = state_frames(path)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=False)
    return out


def has_scene(run_dir, step):
    """Whether the recording of ``step`` stores the per-step scene (animation / GIF export)."""
    with np.load(Path(run_dir) / 'strategy' / ('step_%09d.npz' % int(step))) as z:
        return 'agent_pos' in z.files


def backfill(run_dir, every=1, device='cpu', printer=print, rerecord=False):
    """Record the strategy matrix for the saved checkpoints of a finished (or running) run.

    Uses each checkpoint's own ``effective_config.yaml`` (``config.load_run_config``) and
    ``role_names.json`` when present. Existing recordings are kept, except, with ``rerecord``,
    those made before the scene was stored (they are replayed again: same weights, same scenario).

    Returns:
        Number of recordings written.
    """
    from dycon.config import load_run_config
    from dycon.env.dynamic_env import DynamicResourceEnv
    from dycon.env.vec_env import stack
    from dycon.methods import build, dims_from_obs
    run_dir = Path(run_dir)
    ckpts = sorted((run_dir / 'checkpoints').glob('step_*'))[::max(1, int(every))]
    done = set(load_index(run_dir))
    if rerecord:
        done = {st for st in done if has_scene(run_dir, st)}
    written = 0
    for ck in ckpts:
        step = int(ck.name[5:])
        if step in done or not (ck / 'agent.th').exists():
            continue
        cfg = load_run_config(ck / 'effective_config.yaml')
        cfg.device = device
        if cfg.method != 'dycon':
            raise SystemExit('the strategy matrix needs a DyCon run (this one is %s)' % cfg.method)
        env = DynamicResourceEnv(cfg)
        method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
        method.load_for_eval(ck)
        names = job_names(cfg)
        if names is None:
            try:
                import json
                names = json.loads((ck / 'role_names.json').read_text())['role_names']
            except (OSError, ValueError, KeyError):
                pass
        record_checkpoint(method, cfg, run_dir, step, names)
        written += 1
        printer('strategy matrix: %s step %d' % (run_dir, step))
    return written


def main(argv=None):
    """CLI entry point: backfill recordings of an existing run."""
    import argparse
    from dycon import paths
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='results/<TAG>/dycon/seed<N>')
    parser.add_argument('--every', type=int, default=1, help='use every k-th checkpoint')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--rerecord', action='store_true',
                        help='also replay checkpoints whose recording has no stored scene (older recordings)')
    args = parser.parse_args(argv)
    paths.setup()
    print('wrote %d recordings' % backfill(args.run, args.every, args.device, rerecord=args.rerecord), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
