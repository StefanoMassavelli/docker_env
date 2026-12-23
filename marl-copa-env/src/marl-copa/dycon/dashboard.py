"""DyCon live dashboard of the CURRENT launch: run status, curves and continuous episode GIFs.

Usage (inside the container; the container uses ``--network host``, so the page
is reachable from the host browser at http://localhost:8088)::

    python3 -B -m dycon.dashboard                 # follow the newest launch (results/<TAG> of the last run_seeds)
    python3 -B -m dycon.dashboard --run TAG       # show one specific launch (TAG/<method>/seed<N>: its launch)
    python3 -B -m dycon.dashboard --no_gifs       # curves and table only

Only ONE launch is shown at a time. Without ``--run`` the dashboard follows the
newest DyCon launch: the ``results/*/launch.json`` (marker ``"dycon": true``)
with the latest ``created_epoch``; when a new launch starts, the page switches
to it automatically and the previous runs disappear. Every value on the page is
explained in ``dycon/README-Values.md``.

Modelled on the toolkit's ``support/dashboard.py`` (one stdlib HTTP server, one
HTML page with Chart.js, JSON polling, blob-preloading GIF player), orange theme.

Files read in ``results/<TAG>/`` (written by ``dycon.run_seeds`` / ``dycon.train``):

* ``launch.json``                    run states and PIDs;
* ``<method>/seed<N>/progress.json`` live step / reward / phase (every few seconds);
* ``<method>/seed<N>/metrics.csv``   all scalar curves (read incrementally);
* ``val_history.csv``, ``best_val.json``, ``completed.json``, ``checkpoints/``;
* ``<method>/seed<N>/live/``         current execution weights (every ~15 s).

Episode GIFs (three views from ``dashboard.views``: training-like fixed team
3-5, large team 6-8, dynamic team 3-5). A scheduler thread keeps a pool of
``dashboard.render_workers`` **separate, low-priority (nice 10), single-thread
CPU processes** busy, so rendering never slows the GPU training processes:

* weights: the run's ``live/`` snapshot (else its newest checkpoint);
* every GIF is a NEW random episode drawn from ``dashboard.render_seed`` and a
  per-view counter with the view's spec (never the stored test sets);
* the run selected in the page is re-rendered as soon as a GIF is about to end,
  the other runs about once a minute;
* results go to ``results/<TAG>/dashboard/<run>/scenario_<view>.gif`` and
  ``status.json`` (per-view ``render_id``, step, duration, return, team size).

The page player swaps to the newest GIF as soon as the one on screen ends; if
no new one is ready yet it replays the current one, so a view never freezes.

HTTP routes: ``/`` page; ``/api/runs``; ``/api/metrics?tag=&agg=``; ``/api/val``;
``/api/status?run=`` (render status; ``run`` = run selected in the page);
``/media/<run>/<file>.gif`` (path-traversal guarded); ``/strategy`` strategy-matrix page,
``/api/strategy_index``, ``/api/strategy?run=&step=`` (recordings of ``dycon.strategy``);
``/train_only`` page + ``/api/train_only``: every ``--train-only`` launch of ``results/`` (any tag), one
stacked reward chart per launch (user request 2026-11-20).
Save button (user, 2026-11-22): ``/api/export_options``, ``/api/export?runs=&steps=`` (background, nice 10) and
``/api/export_status?id=`` write ``results/<TAG>/exports/<date_time>/`` (:mod:`dycon.export`). GIFs of the
COPA / A-QMIX baselines draw no radio links (they do not use the radio).

``--train-only`` launches (``launch.json`` ``train_only: true``: no Val, no GIFs) are not followed by the
main page (a normal launch in progress stays shown; ``--run`` still shows one) and never get GIFs; the
main page links to ``/train_only`` when there are any.
"""
import argparse
import csv
import json
import math
import multiprocessing
import os
import threading
import time
import traceback
from datetime import datetime
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import yaml

from dycon import paths

paths.setup()
from support.dashboard import _save_gif, run_directory_name   # noqa: E402 (unmodified toolkit)

from dycon.progress import read_progress, speed_eta   # noqa: E402

RESULTS = paths.results_root('dycon')
# Scalar tags offered in the metric selector (any other tag in metrics.csv also works via ?tag=).
TAGS = ('reward', 'val_M1', 'q_loss', 'acc_loss', 'mi_loss', 'coh_loss', 'mi_nll', 'role_entropy',
        'target_loss', 'target_acc', 'role_purity', 'val_D_target_acc', 'val_D_colour_conflict_rate',
        'val_D_colour_switch_rate', 'team_role_entropy', 'balance_loss', 'val_D_role_spread', 'heading_flip_rate', 'grad_norm', 'total_loss', 'T_r', 'epsilon')
# GIF colours: agents are always orange dots; radio links light amber (distinct from the agents);
# the ring around an agent is the colour it goes for (dycon.readout.COLOUR_RGB).
AGENT_COLOR = (249, 115, 22)
LINK_COLOR = (255, 221, 120)
INVADER_INDEX = 7            # landmark index of the invader in mpe84 (drawn as a black rhombus)
STALE_AFTER_S = 600          # no launch info and no update for this long -> "stale"
IGNORED_DIRS = {'logs', 'dashboard', 'checkpoints', 'best_val', 'live', 'tensorboard', 'evals', 'periodic_eval', 'exports'}
OTHER_RUN_PERIOD_S = 60.0    # re-render period of the runs not selected in the page


# =============================================================================
# Which launch is shown
# =============================================================================

def latest_launch(results=RESULTS, include_train_only=True):
    """``(tag, root)`` of the newest DyCon launch under ``results`` (None, None if there is none).

    ``include_train_only=False`` skips ``--train-only`` launches (the main dashboard page).
    """
    best = (None, None, -1.0)
    for launch in Path(results).glob('*/launch.json'):
        try:
            data = json.loads(launch.read_text())
        except (OSError, ValueError):
            continue
        if not data.get('dycon') or (data.get('train_only') and not include_train_only):
            continue
        created = data.get('created_epoch') or launch.stat().st_mtime
        if created > best[2]:
            best = (data.get('tag') or launch.parent.name, launch.parent, created)
    return best[0], best[1]


def train_only_launches(results=RESULTS):
    """``[(tag, root, launch.json data)]`` of every ``--train-only`` launch, newest first."""
    out = []
    for launch in Path(results).glob('*/launch.json'):
        try:
            data = json.loads(launch.read_text())
        except (OSError, ValueError):
            continue
        if data.get('dycon') and data.get('train_only'):
            out.append((data.get('tag') or launch.parent.name, launch.parent, data))
    return sorted(out, key=lambda t: -(t[2].get('created_epoch') or 0.0))


def launch_is_train_only(root):
    """True if ``root/launch.json`` marks a ``--train-only`` launch."""
    try:
        return bool(json.loads((Path(root) / 'launch.json').read_text()).get('train_only'))
    except (OSError, ValueError, TypeError):
        return False


class Target:
    """The launch shown by the dashboard: a fixed ``--run`` launch or the newest one (re-checked every 3 s).

    Following skips ``--train-only`` launches (they have their own page, ``/train_only``).
    """
    def __init__(self, tag=None, results=RESULTS):
        """Remember the fixed tag (or None = follow the newest launch)."""
        self.fixed = tag
        self.results = Path(results)
        self.cached = (None, None)
        self.checked = 0.0
        self.lock = threading.Lock()

    def current(self):
        """``(tag, root)`` of the launch to show; ``root`` is None while no launch exists."""
        if self.fixed:
            root = self.results / self.fixed
            return self.fixed, (root if root.exists() else paths.find_run(self.fixed))
        with self.lock:
            if time.time() - self.checked > 3.0:
                self.cached = latest_launch(self.results, include_train_only=False)
                self.checked = time.time()
            return self.cached


# =============================================================================
# Reading runs
# =============================================================================

class MetricsCache:
    """Incremental reader of ``metrics.csv`` files (they grow during training).

    For every file it remembers the byte offset already parsed and keeps the
    points per tag, so each poll only parses the newly appended rows.
    """
    def __init__(self):
        """Empty cache."""
        self.files = {}

    def read(self, path):
        """Return ``{tag: [[step, value], ...]}`` for ``path`` (updated incrementally)."""
        path = Path(path)
        entry = self.files.setdefault(str(path), dict(offset=0, tags={}, inode=None))
        try:
            st = path.stat()
        except OSError:
            return entry['tags']
        if entry['inode'] != st.st_ino or st.st_size < entry['offset']:
            entry.update(offset=0, tags={}, inode=st.st_ino)          # new / truncated file
        if st.st_size == entry['offset']:
            return entry['tags']
        with path.open('rb') as f:
            f.seek(entry['offset'])
            data = f.read()
        end = data.rfind(b'\n') + 1                                      # only complete lines
        for line in data[:end].decode(errors='replace').splitlines():
            parts = line.split(',')
            if len(parts) != 3 or parts[0] == 'env_steps':
                continue
            try:
                step, value = int(parts[0]), float(parts[2])
            except ValueError:
                continue
            if math.isfinite(value):
                entry['tags'].setdefault(parts[1], []).append([step, value])
        entry['offset'] += end
        return entry['tags']


def downsample(points, max_points):
    """Keep at most ``max_points`` evenly strided points (always keeping the last one)."""
    if len(points) <= max_points:
        return points
    stride = int(math.ceil(len(points) / max_points))
    out = points[::stride]
    if out[-1] is not points[-1]:
        out = out + [points[-1]]
    return out


def find_runs(root):
    """All run directories of one launch (directories holding ``effective_config.yaml``).

    Returns:
        List of ``(run_id, path)`` sorted by id; ``run_id`` is the path relative to
        ``root`` (e.g. ``dycon/seed1001``). Logs, GIFs, checkpoints, ``best_val`` and
        ``live`` copies are ignored.
    """
    if root is None:
        return []
    root = Path(root)
    runs = []
    for cfg_file in root.glob('**/effective_config.yaml'):
        parts = cfg_file.parent.relative_to(root).parts
        if not parts or any(p in IGNORED_DIRS or p.startswith('_') for p in parts):
            continue
        runs.append(('/'.join(parts), cfg_file.parent))
    return sorted(runs)


def read_launch_jobs(root):
    """Jobs of ``root/launch.json`` keyed by resolved output directory."""
    try:
        data = json.loads((Path(root) / 'launch.json').read_text())
    except (OSError, ValueError, TypeError):
        return {}
    return {str(Path(job['out']).resolve()): job for job in data.get('jobs', [])}


def pid_alive(pid):
    """True if process ``pid`` exists and is not a zombie (Linux /proc)."""
    try:
        return (Path('/proc') / str(pid) / 'stat').read_text().split(') ', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError, TypeError):
        return False


def run_status(run_id, path, metrics, launch_jobs, now=None):
    """Status row of one run for the table (see README-Values.md for each field).

    Live values come from ``progress.json`` (rewritten every iteration); runs
    without it (older layouts) fall back to ``metrics.csv``.

    Returns:
        Dict with id, method, seed, obs_mode, K, state, phase, steps, total_steps,
        progress, reward, best_val, best_val_step, last_val, speed (steps/s),
        eta_s, last_checkpoint, updates.
    """
    now = now or time.time()
    path = Path(path)
    try:
        cfg = yaml.safe_load((path / 'effective_config.yaml').read_text())
    except (OSError, ValueError):
        cfg = {}
    prog = read_progress(path) or {}
    # progress.json holds the real planned total (whole iterations); the config value is a fallback.
    total = prog.get('total_steps') or cfg.get('training', {}).get('total_steps')
    reward_curve = metrics.get('reward', [])
    steps = prog.get('step') or (reward_curve[-1][0] if reward_curve else 0)
    reward = prog.get('reward') if prog.get('reward') is not None else (reward_curve[-1][1] if reward_curve else None)
    job = launch_jobs.get(str(path.resolve()))
    if (path / 'completed.json').exists():
        state = 'completed'
    elif job is not None and job.get('state') == 'running':
        state = 'running' if pid_alive(job.get('pid')) else 'stale'
    elif job is not None and job.get('state') in ('failed', 'stopped'):
        state = job['state']
    else:
        updated = prog.get('updated_at')
        if updated is None:
            try:
                updated = (path / 'metrics.csv').stat().st_mtime
            except OSError:
                updated = 0
        state = 'running' if now - updated < STALE_AFTER_S else 'stale'
    # Start / end / status from run_meta.json (dycon/runmeta.py); heartbeat = progress.json updated_at.
    from dycon import runmeta
    meta = runmeta.read(path)
    status, elapsed = runmeta.effective_status(meta, prog.get('updated_at'), now)
    if status is not None and status != 'running':
        state = status                       # finished / stopped / crashed / crashed (no heartbeat)
    if elapsed is None and prog.get('elapsed') is not None:
        elapsed = prog['elapsed']            # older runs without run_meta.json
    speed, left = speed_eta(prog) if prog else (None, None)
    best = {}
    try:
        best = json.loads((path / 'best_val.json').read_text())
    except (OSError, ValueError):
        pass
    ckpts = sorted(p.name for p in (path / 'checkpoints').glob('step_*')) if (path / 'checkpoints').exists() else []
    from dycon.config import sensing_label
    return dict(id=run_id, method=cfg.get('method'), tag=cfg.get('tag'), seed=cfg.get('seed'),
                obs_mode=cfg.get('obs', {}).get('mode'), sensing=sensing_label(cfg) if cfg else None,
                K=cfg.get('consensus', {}).get('K'),
                reconnect=cfg.get('reconnect', {}).get('mode', 'off'),
                state=state, phase=prog.get('phase') if state == 'running' else state,
                steps=steps, total_steps=total, progress=min(1.0, steps / total) if total else None,
                reward=reward, best_val=best.get('score', prog.get('best_val')),
                best_val_step=best.get('step', prog.get('best_val_step')), last_val=prog.get('last_val'),
                speed=speed if state == 'running' else None, eta_s=left if state == 'running' else None,
                last_checkpoint=int(ckpts[-1][5:]) if ckpts else None, updates=prog.get('updates'),
                start_local=(meta or {}).get('start_local'), end_local=(meta or {}).get('end_local'),
                timezone=(meta or {}).get('timezone'), elapsed_s=elapsed)


def group_key(status):
    """Runs are aggregated over seeds of the same method."""
    return str(status.get('method'))


def aggregate(curves, grid_points=200):
    """Mean and mean +- std of several curves on a common step grid.

    The curves are linearly interpolated on ``grid_points`` steps spanning the
    range covered by *all* of them (so every point averages the same runs).

    Returns:
        ``(mean, lo, hi)`` point lists (empty if the curves do not overlap).
    """
    curves = [np.asarray(c, dtype=float) for c in curves if len(c) >= 2]
    if not curves:
        return [], [], []
    lo_x = max(c[0, 0] for c in curves)
    hi_x = min(c[-1, 0] for c in curves)
    if hi_x <= lo_x:
        return [], [], []
    xs = np.linspace(lo_x, hi_x, grid_points)
    ys = np.stack([np.interp(xs, c[:, 0], c[:, 1]) for c in curves])
    mean, std = ys.mean(0), ys.std(0)
    pack = lambda y: [[float(x), float(v)] for x, v in zip(xs, y)]   # noqa: E731
    return pack(mean), pack(mean - std), pack(mean + std)


def read_val_history(path):
    """Val M1 per checkpoint of one run as ``[[step, mean], ...]``."""
    out = []
    try:
        with open(Path(path) / 'val_history.csv') as f:
            for row in csv.DictReader(f):
                try:
                    out.append([int(row['env_steps']), float(row['val_M1_mean'])])
                except (KeyError, ValueError):
                    continue
    except OSError:
        pass
    return out


# =============================================================================
# GIF rendering (runs inside the worker processes)
# =============================================================================

def role_names_for(weights_dir):
    """``(names, purity)`` of the latent roles saved with a set of weights, or ``(None, nan)``.

    Checkpoints carry ``role_names.json`` (matched on Val); the live snapshot
    carries them in ``meta.json`` (matched on recent training steps).
    """
    d = Path(weights_dir)
    for f, key in ((d / 'role_names.json', None), (d / 'meta.json', 'roles')):
        try:
            data = json.loads(f.read_text())
            data = data[key] if key else data
            return list(data['role_names']), float(data['role_purity'])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None, float('nan')


def display_role_names(names, purity, m, min_purity=0.5):
    """Labels drawn under the agents: the matched name, ``role k (~name)`` if the match is weak."""
    if names is None:
        return ['role %d' % k for k in range(m)]
    if not (purity >= min_purity):          # also catches NaN
        return ['role %d (~%s)' % (k, n) if not n.startswith('role') else n for k, n in enumerate(names)]
    return list(names)


def _ring(draw, cx, cy, r, color, dashed, width=4):
    """Circle outline around (cx, cy); dashed = 12 arcs of 15 degrees."""
    box = [cx - r, cy - r, cx + r, cy + r]
    if not dashed:
        draw.ellipse(box, outline=color, width=width)
        return
    for k in range(12):
        draw.arc(box, start=30 * k, end=30 * k + 15, fill=color, width=width)


def _rhombus(draw, cx, cy, r, fill, outline=None):
    """Diamond (square rotated by 45 degrees) of half-diagonal r."""
    draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=fill, outline=outline)


LEGEND_H = 40                # legend strip below the arena (the arena itself stays width x width)
TIMELINE_H = 26              # optional event-timeline strip under the legend (joins / leaves + playhead)
FX_FRAMES = 8                # frames of the join / leave animation
JOIN_COLOR, LEAVE_COLOR = (132, 204, 22), (248, 113, 113)


def render_frame(env, obs, roles=None, step=0, ret=0.0, width=700, height=700, head=None, role_labels=None,
                 read=None, cos_min=0.5, effects=None, timeline=None, links=True):
    """Draw one DyCon environment state as a PIL RGB image.

    Adapted from ``support.dashboard.render_mpe_pil_frame`` (same world-to-pixel
    mapping, walls and observation ranges). What is drawn:

    * **agents**: orange dots with their id, a white dot when carrying;
    * **ring** around each agent = the colour it is going for: the learned
      target head's colour if available (red / green / blue, grey = none),
      **dashed** when it disagrees with the behavioural readout; without a head
      (baselines, old checkpoints) the behavioural readout, solid;
    * **thin line** from the agent to the resource of its behavioural readout;
    * **role tag** under the agent (``collect`` / ``defend`` / ``deliver``: the
      latent role, named by matching to behaviour, :func:`dycon.readout.name_roles`);
    * home = black circle, resources = coloured circles, **invader = black rhombus**;
    * radio links delivered this step (light amber lines, thick = both ways); DyCon only:
      ``links=False`` for COPA / A-QMIX / A-QMIX-full, which do not use the radio (user, 2026-11-22);
    * top bar: step, team size, return; bottom bar: the legend.

    Args:
        env: :class:`~dycon.env.dynamic_env.DynamicResourceEnv`.
        obs: Its current observation dict (one environment).
        roles: Optional [N] latent role index per agent (-1 = none).
        head: Optional [N] target-head colour per agent (0-3).
        role_labels: Text per latent role (default ``role k``).
        read: Behavioural readout of this step (computed if None).
        effects: Optional join / leave animations: list of ``(kind, pos, age)``
            (``age`` = frames since the event, < FX_FRAMES). A join shows an
            expanding green ring and the joiner fading in; a leave shows the
            agent fading out at its last position inside a shrinking red ring.
        timeline: Optional ``(events, max_steps)`` (``events`` = scenario events):
            adds a strip with a tick per join (green) / leave (red) and a playhead.
        links: Draw the radio links and their legend entry (False for the baselines).

    Returns:
        RGB image of ``width x (height + LEGEND_H [+ TIMELINE_H])``.
    """
    from PIL import Image, ImageDraw
    from dycon.readout import COLOUR_RGB, NONE, readout
    world = env.world
    extra = TIMELINE_H if timeline is not None else 0
    img = Image.new('RGB', (width, height + LEGEND_H + extra), (153, 153, 153))   # RGB canvas: alpha shapes blend
    draw = ImageDraw.Draw(img, 'RGBA')
    scale = width / 2.0

    def to_px(x, y):
        """World coordinates in [-1, 1]^2 -> pixel coordinates (origin top-left)."""
        return int((x + 1.0) / 2.0 * width), int((1.0 - y) / 2.0 * height)

    if read is None:
        read = readout({k: obs[k] for k in ('pos', 'vel', 'alive', 'hold', 'e', 'lm_alive')},
                       world.observable_range, cos_min)
    for wall in getattr(world, 'walls', []):
        corners = ((wall.axis_pos - 0.5 * wall.width, wall.endpoints[0]),
                   (wall.axis_pos - 0.5 * wall.width, wall.endpoints[1]),
                   (wall.axis_pos + 0.5 * wall.width, wall.endpoints[1]),
                   (wall.axis_pos + 0.5 * wall.width, wall.endpoints[0]))
        if wall.orient == 'H':
            corners = tuple(c[::-1] for c in corners)
        draw.polygon([to_px(cx, cy) for cx, cy in corners], fill=tuple(int(c * 255) for c in wall.color[:3]) + (255,))
    agents = [a for a in world.agents if a.alive]
    if getattr(env, 'mode', 'A') == 'B':
        # Mode B: each agent's sensing cone (aperture fov, length = cone range, current heading).
        r_cone = int(env.sensing.range * scale)
        half = np.degrees(env.sensing.fov / 2)
        for a in agents:
            px, py = to_px(*a.state.p_pos)
            th = np.degrees(float(env.sensing.heading[a.i]))
            # PIL angles are clockwise from +x in image coordinates (y down): negate the world angle.
            draw.pieslice([px - r_cone, py - r_cone, px + r_cone, py + r_cone], -th - half, -th + half,
                          fill=(255, 255, 255, 45), outline=(255, 255, 255, 140))
    elif np.isfinite(world.observable_range):           # --obs-radius inf: no circle (everything is visible)
        r_obs = int(world.observable_range * scale)
        for a in agents:
            px, py = to_px(*a.state.p_pos)
            draw.ellipse([px - r_obs, py - r_obs, px + r_obs, py + r_obs], fill=(255, 255, 255, 50),
                         outline=(255, 255, 255, 120))
    # Radio links delivered in at least one round of this step (DyCon only).
    lk = np.asarray(obs['links']).max(0) if links and np.asarray(obs['links']).size else np.zeros((env.n, env.n))
    for i in range(env.n):
        for j in range(i + 1, env.n):
            if lk[i, j] or lk[j, i]:
                width_px = 3 if (lk[i, j] and lk[j, i]) else 1
                draw.line([to_px(*world.agents[i].state.p_pos), to_px(*world.agents[j].state.p_pos)],
                          fill=LINK_COLOR + (220,), width=width_px)
    if getattr(env, 'mode', 'A') == 'B' and 'ob_mask' in obs:
        # Mode B: what each agent currently perceives (its tracks) - thin white lines to those entities.
        seen = np.asarray(obs['ob_mask'])
        ents = [w.state.p_pos for w in world.agents] + [lm.state.p_pos for lm in world.landmarks]
        for a in agents:
            for j in np.flatnonzero(seen[a.i] > 0):
                draw.line([to_px(*a.state.p_pos), to_px(*ents[j])], fill=(255, 255, 255, 150), width=1)
    # Behavioural target lines (under the entities).
    for a in agents:
        j = int(read['target'][a.i])
        if j >= 0:
            draw.line([to_px(*a.state.p_pos), to_px(*world.landmarks[j].state.p_pos)],
                      fill=COLOUR_RGB[int(read['colour'][a.i])] + (230,), width=2)
    for k, lm in enumerate(world.landmarks):
        if not lm.alive:
            continue
        px, py = to_px(*lm.state.p_pos)
        r = max(3, int(lm.size * scale))
        if k == INVADER_INDEX:
            _rhombus(draw, px, py, int(r * 1.6), fill=(0, 0, 0, 255), outline=(20, 20, 20, 255))
        else:
            draw.ellipse([px - r, py - r, px + r, py + r], fill=tuple(int(c * 255) for c in lm.color[:3]) + (255,),
                         outline=(20, 20, 20, 255), width=2)
    joining = {}
    for kind, pos, age in effects or []:
        f = age / float(FX_FRAMES)                                   # 0 -> 1 over the animation
        px, py = to_px(*pos)
        r = max(3, int(0.04 * scale))
        if kind == 'join':
            rr = int(r + 8 + 30 * f)
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], outline=JOIN_COLOR + (int(255 * (1 - f)),), width=3)
            joining[tuple(np.round(pos, 4))] = f
        else:
            rr = int(r + 38 - 30 * f)
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], outline=LEAVE_COLOR + (int(255 * (1 - f)),), width=3)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=AGENT_COLOR + (int(200 * (1 - f)),),
                         outline=(30, 30, 30, int(200 * (1 - f))))
            draw.text((px + r + 4, py - r - 12), 'left', fill=LEAVE_COLOR + (int(255 * (1 - f)),))
    for a in agents:
        px, py = to_px(*a.state.p_pos)
        r = max(3, int(a.size * scale))
        beh = int(read['colour'][a.i])
        fade = joining.get(tuple(np.round(a.state.p_pos, 4)))
        if fade is not None:                                         # joiner fading in
            draw.ellipse([px - r, py - r, px + r, py + r], fill=AGENT_COLOR + (int(80 + 175 * fade),))
            draw.text((px + r + 7, py - r - 12), '%d joined' % a.i, fill=JOIN_COLOR + (255,))
            continue
        colour = beh if head is None else int(head[a.i])
        _ring(draw, px, py, r + 6, COLOUR_RGB[colour] + (255,), dashed=head is not None and colour != beh)
        draw.ellipse([px - r, py - r, px + r, py + r], fill=AGENT_COLOR + (255,), outline=(30, 30, 30, 255), width=2)
        if a.hold > 0:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255, 255))
        draw.text((px + r + 7, py - r - 12), str(a.i), fill=(20, 20, 20, 255))
        if roles is not None and roles[a.i] >= 0:
            labels = role_labels or ['role %d' % k for k in range(int(max(roles)) + 1)]
            text = labels[int(roles[a.i])]
            tw = 6 * len(text)
            draw.rectangle([px - tw // 2 - 2, py + r + 8, px + tw // 2 + 2, py + r + 20], fill=(26, 18, 11, 170))
            draw.text((px - tw // 2, py + r + 8), text, fill=(253, 186, 116, 255))
    draw.rectangle([0, 0, width, 22], fill=(26, 18, 11, 200))
    draw.text((8, 5), 't=%3d   agents=%d   return=%.2f' % (step, len(agents), ret), fill=(253, 186, 116, 255))
    cfg = getattr(env, 'cfg', None)
    if cfg is not None:                                 # what the agents sense (radius / cone)
        from dycon.config import sensing_label
        label = sensing_label(cfg)
        draw.text((width - 8 - 6 * len(label), 5), label, fill=(214, 184, 154, 255))
    _legend(draw, width, height + LEGEND_H, head is not None, roles is not None, links)
    if timeline is not None:
        _timeline(draw, width, height + LEGEND_H, timeline[0], timeline[1], step)
    return img.convert('RGB')


def _timeline(draw, width, y0, events, max_steps, step):
    """Event timeline strip: a tick per join (green, up) / leave (red, down), and the playhead."""
    draw.rectangle([0, y0, width, y0 + TIMELINE_H], fill=(20, 14, 8))
    x0, x1, ym = 40, width - 12, y0 + TIMELINE_H // 2
    draw.text((6, ym - 6), 'events', fill=(214, 184, 154))
    draw.line([x0, ym, x1, ym], fill=(90, 70, 50), width=2)
    sx = lambda t: x0 + (x1 - x0) * t / float(max_steps)            # noqa: E731
    for ev in events:
        x = sx(ev['step'])
        if ev['kind'] == 'join':
            draw.polygon([(x, ym - 10), (x - 5, ym - 2), (x + 5, ym - 2)], fill=JOIN_COLOR)
        else:
            draw.polygon([(x, ym + 10), (x - 5, ym + 2), (x + 5, ym + 2)], fill=LEAVE_COLOR)
    x = sx(step)
    draw.line([x, y0 + 2, x, y0 + TIMELINE_H - 2], fill=(249, 115, 22), width=3)


def _legend(draw, width, height, has_head, has_roles, has_links=True):
    """Bottom bar: what the symbols mean."""
    from dycon.readout import COLOUR_RGB
    text = (253, 186, 116, 255)
    y0 = height - LEGEND_H
    draw.rectangle([0, y0, width, height], fill=(26, 18, 11, 255))
    y = y0 + 6
    x = 8
    draw.ellipse([x, y, x + 10, y + 10], fill=AGENT_COLOR + (255,), outline=(30, 30, 30, 255))
    draw.text((x + 14, y), 'agent', fill=text)
    x += 60
    _rhombus(draw, x + 5, y + 5, 6, fill=(0, 0, 0, 255))
    draw.text((x + 14, y), 'invader', fill=text)
    x += 70
    draw.ellipse([x, y, x + 10, y + 10], fill=(0, 0, 0, 255))
    draw.text((x + 14, y), 'home', fill=text)
    x += 56
    if has_links:
        draw.line([x, y + 5, x + 16, y + 5], fill=LINK_COLOR + (255,), width=3)
        draw.text((x + 20, y), 'radio link', fill=text)
        x += 90
    draw.text((x, y), 'white dot = carrying', fill=text)
    y = y0 + 23
    x = 8
    draw.text((x, y), 'ring = target colour:' if has_head else 'ring = colour it heads to:', fill=text)
    x += 140 if has_head else 160
    for c, name in zip(COLOUR_RGB, ('red', 'green', 'blue', 'none')):
        draw.ellipse([x, y, x + 10, y + 10], outline=c + (255,), width=3)
        draw.text((x + 14, y), name, fill=text)
        x += 22 + 6 * len(name)
    if has_head:
        _ring(draw, x + 5, y + 5, 6, (230, 230, 230, 255), dashed=True, width=2)
        draw.text((x + 14, y), 'head != behaviour', fill=text)
        x += 125
    draw.text((x, y), '| line = target', fill=text)
    x += 100
    if has_roles:
        draw.text((x, y), '| tag = role', fill=text)


def rollout_frames(run_cfg, weights_dir, scenario):
    """Greedy episode of the policy in ``weights_dir`` on ``scenario``, rendered frame by frame.

    Runs on the CPU exactly like ``dycon.evaluate`` (epsilon 0, T_r = T_r_end,
    COPA coach mean). ``run_cfg.env.n_slots`` may exceed the training value: the
    networks do not depend on the number of agents. DyCon frames show the
    latent role (named with the weights' ``role_names``) and the target head.

    Returns:
        ``(frames, total_return)``.
    """
    import torch
    from dycon.env.dynamic_env import DynamicResourceEnv
    from dycon.env.vec_env import stack
    from dycon.methods import build, dims_from_obs
    env = DynamicResourceEnv(run_cfg)
    obs1 = env.reset(scenario)
    obs = stack([obs1])
    method = build(run_cfg, dims_from_obs(obs, run_cfg), train=False)
    method.load_for_eval(weights_dir)
    method.policy.reset(obs)
    cos_min = run_cfg.readout.cos_min
    labels = None
    if method.dycon:
        from dycon.strategy import job_names
        labels = job_names(run_cfg)                             # v4: the 5 named jobs (role_names.json is a rough
        if labels is None:                                      # 3-label match for v4); else the latent role names
            names, purity = role_names_for(weights_dir)
            labels = display_role_names(names, purity, run_cfg.model.n_roles, run_cfg.readout.min_purity)
    T = run_cfg.env.max_steps
    timeline = (scenario['events'], T)
    links = bool(method.dycon)                                  # baselines do not use the radio: no link lines
    frames = [render_frame(env, obs1, None, 0, 0.0, cos_min=cos_min, timeline=timeline, links=links)]
    total = 0.0
    fx = []                                                     # active join / leave animations
    with torch.no_grad():
        for t in range(T):
            before = [a.state.p_pos.copy() for a in env.world.agents]
            head = None
            if method.dycon:
                actions, rec = method.policy.act(obs, 0.0, run_cfg.consensus.T_r_end)
                roles = np.where(obs['alive'][0] > 0, rec['aux']['z'][0].argmax(-1), -1)
                if getattr(method, 'has_target_head', False):
                    head = rec['aux']['target_logits'][0].argmax(-1)
            else:
                actions, rec = method.policy.act(obs, 0.0, evaluate=True)
                roles = None
            obs1, reward, _, info = env.step(actions[0])
            total += reward
            obs = stack([obs1])
            fx = [(k, p, age + 1) for k, p, age in fx if age + 1 < FX_FRAMES]
            for ev in info['events']:                         # composition records: event = join / leave
                if ev.get('event') == 'join':
                    fx.append(('join', env.world.agents[ev['agent_id']].state.p_pos.copy(), 0))
                elif ev.get('event') == 'leave':
                    fx.append(('leave', before[ev['agent_id']], 0))
            frames.append(render_frame(env, obs1, roles, t + 1, total, head=head, role_labels=labels,
                                       cos_min=cos_min, effects=fx, timeline=timeline, links=links))
    return frames, total


def _worker_init():
    """Render worker: lowest CPU priority, one thread, COPA paths - never competes with training."""
    try:
        os.nice(10)
    except OSError:
        pass
    import torch
    torch.set_num_threads(1)
    paths.setup()


def render_task(weights_dir, view_name, view_spec, render_seed, view_index, counter, out_path, fps,
                weights_step=None, length_schedule=False):
    """Render one GIF (runs in a worker process).

    Args:
        weights_dir: ``live/`` or a checkpoint directory (with ``effective_config.yaml``).
        view_name / view_spec: The view (``dashboard.views`` entry, as a dict).
        render_seed, view_index, counter: Seed of this NEW random episode.
        out_path: GIF destination (replaced atomically).
        fps: GIF frame rate.
        weights_step, length_schedule: if ``length_schedule``, the episode lasts
            ``T(weights_step)`` (:func:`dycon.config.episode_length`): short early
            in training, longer later. Visual only; Val / tests stay 145 steps.

    Returns:
        Dict with the GIF duration, return, team sizes, events and length, or ``error``.
    """
    from dycon.config import Cfg, episode_length, load_run_config, validate
    from dycon.env.scenario import sample_scenario
    try:
        # Merged over the current defaults: older runs get the new readout keys.
        run_cfg = load_run_config(Path(weights_dir) / 'effective_config.yaml')
        run_cfg.device = 'cpu'
        run_cfg.env.n_slots = int(view_spec['n_slots'])
        if length_schedule and weights_step is not None:
            run_cfg.env.max_steps = episode_length(run_cfg, weights_step)   # before sampling: events end at T
        validate(run_cfg)
        rng = np.random.default_rng([int(render_seed), int(view_index), int(counter)])
        scenario = sample_scenario(rng, run_cfg, Cfg(view_spec), counter, 'dashboard_' + view_name)
        frames, total = rollout_frames(run_cfg, weights_dir, scenario)
        duration = _save_gif(frames, out_path, fps=fps, loop=False)
        return dict(duration_ms=duration, ret=float(total), n_start=scenario['start_n'],
                    n_events=len(scenario['events']), n_slots=int(view_spec['n_slots']),
                    length=int(run_cfg.env.max_steps))
    except Exception as error:
        return dict(error='%s\n%s' % (repr(error), traceback.format_exc(limit=3)))


class RenderScheduler(threading.Thread):
    """Keeps the render pool busy with (run, view) GIF jobs of the current launch.

    Priority: the run selected in the page is re-rendered as soon as its GIF is
    about to finish playing; the other runs every ``OTHER_RUN_PERIOD_S``.
    """
    def __init__(self, target, cfg):
        """Start the worker pool (spawned processes, nice 10, one thread each)."""
        super().__init__(daemon=True)
        self.target, self.cfg = target, cfg
        self.views = list(cfg.dashboard.views.items())
        ctx = multiprocessing.get_context('spawn')
        self.pool = ctx.Pool(cfg.dashboard.render_workers, initializer=_worker_init)
        self.inflight = {}          # (root, run_id, view) -> AsyncResult
        self.last_submit = {}       # (root, run_id, view) -> epoch
        self.durations = {}         # (root, run_id, view) -> last GIF duration (s)
        self.counter = 0
        self.selected = None
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def select(self, run_id):
        """The page shows ``run_id``: render it first."""
        self.selected = run_id

    @staticmethod
    def weights(path):
        """``(directory, step, source)`` of the newest weights of a run, or None."""
        live = path / 'live'
        try:
            meta = json.loads((live / 'meta.json').read_text())
            if (live / 'effective_config.yaml').exists():
                return live, int(meta['step']), 'live'
        except (OSError, ValueError, KeyError):
            pass
        ckpts = sorted(c for c in (path / 'checkpoints').glob('step_*') if (c / 'effective_config.yaml').exists()) \
            if (path / 'checkpoints').exists() else []
        return (ckpts[-1], int(ckpts[-1].name[5:]), 'checkpoint') if ckpts else None

    def run(self):
        """Scheduling loop (every 0.5 s); errors are printed, never fatal."""
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception:
                traceback.print_exc()
            self.stop.wait(0.5)
        self.pool.terminate()

    def tick(self):
        """Collect finished jobs, then submit new ones while workers are free."""
        tag, root = self.target.current()
        for key, res in list(self.inflight.items()):
            if res.ready():
                del self.inflight[key]
                self.record(key, res.get(), res.meta)
        if root is None or launch_is_train_only(root):        # --train-only: no GIFs
            return
        runs = dict(find_runs(root))
        now = time.time()
        candidates = []
        for run_id, path in runs.items():
            w = self.weights(path)
            if w is None:
                continue
            for index, (view, spec) in enumerate(self.views):
                key = (str(root), run_id, view)
                if key in self.inflight:
                    continue
                if run_id == self.selected or (self.selected not in runs and run_id == sorted(runs)[0]):
                    # Ready for the moment the current GIF ends (render takes ~2 s).
                    due = self.last_submit.get(key, 0) + max(0.0, self.durations.get(key, 12.0) - 4.0)
                    prio = 0
                else:
                    due = self.last_submit.get(key, 0) + OTHER_RUN_PERIOD_S
                    prio = 1
                if now >= due:
                    candidates.append((prio, self.last_submit.get(key, 0), key, index, spec, w))
        free = self.cfg.dashboard.render_workers - len(self.inflight)
        for prio, _, key, index, spec, w in sorted(candidates, key=lambda c: (c[0], c[1]))[:max(0, free)]:
            root_s, run_id, view = key
            out = Path(root_s) / 'dashboard' / run_directory_name(run_id) / ('scenario_%s.gif' % view)
            out.parent.mkdir(parents=True, exist_ok=True)
            self.counter += 1
            self.last_submit[key] = now
            res = self.pool.apply_async(render_task, (str(w[0]), view, spec.to_dict(), self.cfg.dashboard.render_seed,
                                                      index, self.counter, str(out), self.cfg.dashboard.fps,
                                                      w[1], bool(self.cfg.dashboard.length_schedule)))
            res.meta = dict(step=w[1], source=w[2])
            self.inflight[key] = res

    def record(self, key, result, meta):
        """Write a finished render into the run's ``status.json`` (per-view render id).

        ``meta`` = step and source (``live`` / ``checkpoint``) of the weights used.
        """
        root_s, run_id, view = key
        status_file = Path(root_s) / 'dashboard' / run_directory_name(run_id) / 'status.json'
        try:
            status = json.loads(status_file.read_text())
        except (OSError, ValueError):
            status = dict(run=run_id, views={})
        entry = status['views'].get(view, dict(render_id=0))
        if 'error' in result:
            entry['error'] = result['error']
        else:
            self.durations[key] = result['duration_ms'] / 1000.0
            entry.update(render_id=entry.get('render_id', 0) + 1, error=None,
                         rendered_at=datetime.now().isoformat(timespec='seconds'), **meta, **result)
        status['views'][view] = entry
        status.update(updated_epoch=time.time())
        tmp = status_file.with_name('status.json.tmp')
        tmp.write_text(json.dumps(status, indent=2))
        os.replace(tmp, status_file)

    def close(self):
        """Stop scheduling and the workers."""
        self.stop.set()


def read_render_status(root, views):
    """Render status of every run of the launch for the page player."""
    out = []
    for run_id, _ in find_runs(root):
        name = run_directory_name(run_id)
        try:
            status = json.loads((Path(root) / 'dashboard' / name / 'status.json').read_text())
        except (OSError, ValueError):
            status = dict(views={})
        out.append(dict(id=run_id, name=name, views={v: status['views'].get(v) for v in views}))
    return out


# =============================================================================
# HTTP server
# =============================================================================

class Handler(SimpleHTTPRequestHandler):
    """Routes listed in the module docstring. Class attributes are set by :func:`serve`."""
    target = None
    cfg = None
    cache = None
    scheduler = None

    def log_message(self, fmt, *args):
        """Silence the per-request log lines (the page polls every second)."""

    def send_json(self, value):
        """Reply with a JSON body."""
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """Dispatch GET requests."""
        url = urlparse(self.path)
        query = parse_qs(url.query)
        tag, root = self.target.current()
        try:
            if url.path in ('/', '/index.html'):
                body = page_html(self.cfg).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == '/api/runs':
                data = api_runs(tag, root, self.cache, follow=self.target.fixed is None)
                data['train_only_launches'] = len(train_only_launches(self.target.results))
                self.send_json(data)
            elif url.path == '/train_only':
                body = TRAIN_ONLY_PAGE.encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == '/api/train_only':
                self.send_json(api_train_only(self.target.results, self.cache, self.cfg.dashboard.max_points))
            elif url.path == '/api/metrics':
                self.send_json(api_metrics(root, self.cache, query.get('tag', ['reward'])[0],
                                           query.get('agg', ['0'])[0] == '1', self.cfg.dashboard.max_points))
            elif url.path == '/api/val':
                self.send_json(api_val(root))
            elif url.path == '/api/periodic_index':
                self.send_json(api_periodic_index(root))
            elif url.path == '/api/periodic':
                data = api_periodic(root, query.get('run', [''])[0])
                if data is None:
                    self.send_error(404, 'No such run in this launch')
                else:
                    self.send_json(data)
            elif url.path == '/api/status':
                selected = query.get('run', [None])[0]
                if self.scheduler is not None and selected:
                    self.scheduler.select(selected)
                self.send_json(dict(tag=tag, runs=read_render_status(root, list(self.cfg.dashboard.views))
                                    if root is not None else []))
            elif url.path == '/strategy':
                body = STRATEGY_PAGE.encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == '/api/strategy_index':
                self.send_json(api_strategy_index(tag, root))
            elif url.path == '/api/strategy':
                data = api_strategy(root, query.get('run', [''])[0], query.get('step', ['-1'])[0])
                if data is None:
                    self.send_error(404, 'No strategy recording for this run / step')
                else:
                    self.send_json(data)
            elif url.path == '/api/strategy_gif':
                try:
                    gif = api_strategy_gif(root, query.get('run', [''])[0], query.get('step', ['-1'])[0])
                except ValueError as error:
                    self.send_error(409, str(error))
                    return
                if gif is None:
                    self.send_error(404, 'No strategy recording for this run / step')
                else:
                    body = gif.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/gif')
                    self.send_header('Content-Length', str(len(body)))
                    self.send_header('Content-Disposition', 'attachment; filename="%s"' % gif.name)
                    self.end_headers()
                    self.wfile.write(body)
            elif url.path == '/api/export_options':
                from dycon.export import export_options
                self.send_json(dict(tag=tag, **(export_options(root) if root is not None else dict(runs=[]))))
            elif url.path == '/api/export':
                # Save button (user, 2026-11-22): files go to results/<TAG>/exports/<time>/ (separate nice-10 process).
                from dycon.export import start_training_export
                if root is None:
                    self.send_error(404, 'No launch shown')
                    return
                runs = [r for r in query.get('runs', [''])[0].split(',') if r]
                try:
                    steps = [int(x) for x in query.get('steps', [''])[0].split(',') if x]
                except ValueError:
                    self.send_error(400, 'steps must be integers')
                    return
                if not runs:
                    self.send_error(400, 'Select at least one seed')
                    return
                self.send_json(dict(id=start_training_export(root, runs, steps), folder=str(Path(root) / 'exports')))
            elif url.path == '/api/export_status':
                from dycon.export import export_status
                data = export_status(root, query.get('id', [''])[0]) if root is not None else None
                if data is None:
                    self.send_error(404, 'Unknown export')
                else:
                    self.send_json(data)
            elif url.path.startswith('/media/'):
                self.send_media(root, url.path)
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_media(self, root, path):
        """Serve ``/media/<run>/<file>.gif`` from ``<root>/dashboard/<run>/`` only."""
        target = media_target(root, path) if root is not None else None
        if target is None:
            self.send_error(404, 'Scenario media not yet rendered')
            return
        data = target.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', 'image/gif')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)


def media_target(root, path):
    """Resolve a ``/media/...`` path to a GIF directly inside ``<root>/dashboard/<run>/`` (else None)."""
    parts = [unquote(p) for p in path[len('/media/'):].split('/')]
    if len(parts) != 2 or not all(parts) or not parts[1].endswith('.gif'):
        return None
    base = (Path(root) / 'dashboard').resolve()
    candidate = (base / os.path.basename(parts[0]) / os.path.basename(parts[1])).resolve()
    return candidate if candidate.parent.parent == base and candidate.is_file() else None


def api_runs(tag, root, cache, now=None, follow=True):
    """Payload of ``/api/runs``: the launch shown and one status row per run."""
    launch = read_launch_jobs(root) if root is not None else {}
    runs = [run_status(rid, path, cache.read(path / 'metrics.csv'), launch, now) for rid, path in find_runs(root)]
    from dycon import runmeta
    meta = runmeta.read(root) if root is not None else None
    lstatus, lelapsed = runmeta.effective_status(meta, None, now) if meta else (None, None)
    if lstatus == 'crashed (no heartbeat)' and any(r['state'] in ('running', 'training', 'validating') for r in runs):
        lstatus = 'running'                  # the launcher has no heartbeat of its own: trust the runs
    launch_info = dict(status=lstatus, elapsed_s=lelapsed, start_local=meta.get('start_local'),
                       end_local=meta.get('end_local'), timezone=meta.get('timezone')) if meta else None
    return dict(tag=tag, root=str(root) if root else None, follow=follow, now=now or time.time(), runs=runs,
                launch=launch_info)


def api_metrics(root, cache, tag, agg, max_points):
    """Payload of ``/api/metrics``: per-run curves of ``tag`` or their per-method mean +- std."""
    launch = read_launch_jobs(root) if root is not None else {}
    available, series, groups = set(), [], {}
    for rid, path in find_runs(root):
        metrics = cache.read(path / 'metrics.csv')
        available.update(metrics)
        points = metrics.get(tag, [])
        if not points:
            continue
        if agg:
            groups.setdefault(group_key(run_status(rid, path, metrics, launch)), []).append(points)
        else:
            series.append(dict(label=rid, points=downsample(points, max_points)))
    if agg:
        for label, curves in sorted(groups.items()):
            mean, lo, hi = aggregate(curves)
            series.append(dict(label='%s (n=%d)' % (label, len(curves)), mean=mean, lo=lo, hi=hi, n=len(curves)))
    return dict(tag=tag, agg=agg, tags=sorted(available | set(TAGS)), series=series)


ACTIVE_STATES = ('running', 'training', 'validating', 'starting')


def api_train_only(results, cache, max_points, now=None):
    """Payload of ``/api/train_only``: every ``--train-only`` launch with its runs and reward curves.

    Launches with a running run come first, then the others; newest first inside each group.
    """
    from dycon import runmeta
    now = now or time.time()
    launches = []
    for tag, root, data in train_only_launches(results):
        jobs = read_launch_jobs(root)
        runs, series = [], []
        for rid, path in find_runs(root):
            metrics = cache.read(path / 'metrics.csv')
            st = run_status(rid, path, metrics, jobs, now)
            runs.append({k: st.get(k) for k in ('id', 'method', 'seed', 'sensing', 'state', 'phase', 'steps',
                                                'total_steps', 'progress', 'reward', 'speed', 'eta_s', 'elapsed_s')})
            points = metrics.get('reward', [])
            if points:
                series.append(dict(label=rid, points=downsample(points, max_points)))
        meta = runmeta.read(root)
        status, elapsed = runmeta.effective_status(meta, None, now) if meta else (None, None)
        active = any(r['state'] in ACTIVE_STATES for r in runs)
        if active:
            status = 'running'               # the launcher has no heartbeat of its own: trust the runs
        launches.append(dict(tag=tag, root=str(root), created=data.get('created_at'),
                             created_epoch=data.get('created_epoch') or 0.0, status=status, active=active,
                             elapsed_s=elapsed, methods=sorted({r['method'] for r in runs if r['method']}),
                             sensing=sorted({r['sensing'] for r in runs if r['sensing']}), runs=runs, series=series))
    launches.sort(key=lambda L: (not L['active'], -L['created_epoch']))
    return dict(now=now, launches=launches)


def api_val(root):
    """Payload of ``/api/val``: Val M1 per checkpoint for every run."""
    return dict(series=[dict(label=rid, points=read_val_history(path)) for rid, path in find_runs(root)
                        if read_val_history(path)])


def api_periodic_index(root):
    """Runs of the launch that have periodic evaluations (``--eval-every`` / ``dycon.periodic_eval``)."""
    from dycon.periodic_eval import PERIODIC
    out = []
    for rid, path in find_runs(root):
        steps = sorted(f.parent.name for f in (path / PERIODIC).glob('step_*/eval.json'))
        if steps:
            out.append(dict(id=rid, n=len(steps), last=int(steps[-1][5:])))
    return dict(runs=out)


def api_periodic(root, run_id):
    """Per-scenario values of every periodic evaluation of one run of the launch (None if unknown)."""
    from dycon.eval_metrics import METRICS, SHORT
    from dycon.periodic_eval import read_points
    runs = dict(find_runs(root))
    if run_id not in runs:
        return None
    points = read_points(runs[run_id])
    try:
        saved = yaml.safe_load((runs[run_id] / 'effective_config.yaml').read_text()) or {}
    except (OSError, ValueError):
        saved = {}
    freeze = (saved.get('training') or {}).get('freeze_schedules_at')
    values = {m: [p['episode_rewards'] if m == 'reward' else (p.get('per_episode') or {}).get(m, []) for p in points]
              for m in METRICS}
    return dict(run=run_id, steps=[p['step'] for p in points], metrics=list(METRICS), labels=dict(SHORT),
                values=values, mean={m: [p['metrics'][m]['mean'] for p in points] for m in METRICS},
                se={m: [p['metrics'][m].get('se') for p in points] for m in METRICS},
                set=points[-1]['set'] if points else None, episodes=points[-1]['episodes'] if points else None,
                freeze_at=freeze, total_steps=(saved.get('training') or {}).get('total_steps'))


def api_strategy_index(tag, root):
    """Runs of the launch with their recorded strategy-matrix checkpoints (``dycon.strategy``)."""
    from dycon.strategy import load_index
    return dict(tag=tag, runs=[dict(id=run_id, steps=load_index(path)) for run_id, path in find_runs(root)])


def api_strategy(root, run_id, step):
    """One recorded checkpoint of one run (None if unknown). Only runs of the current launch are served."""
    from dycon.strategy import load_index, load_json
    runs = dict(find_runs(root))
    if run_id not in runs:
        return None
    try:
        step = int(step)
    except ValueError:
        return None
    if step not in load_index(runs[run_id]):
        return None
    return load_json(runs[run_id], step)


def api_strategy_gif(root, run_id, step):
    """Export the recording of (run, step) as a real GIF, drawn from its stored scene.

    Written to ``<launch>/dashboard/strategy_<run>_<step>.gif`` and returned (None if unknown).

    Raises:
        ValueError: The recording predates the stored scene (re-record it).
    """
    from dycon.strategy import export_gif, load_index
    runs = dict(find_runs(root))
    if run_id not in runs:
        return None
    try:
        step = int(step)
    except ValueError:
        return None
    if step not in load_index(runs[run_id]):
        return None
    src = Path(runs[run_id]) / 'strategy' / ('step_%09d.npz' % step)
    out = Path(root) / 'dashboard' / ('strategy_%s_%09d.gif' % (run_id.replace('/', '_'), step))
    return export_gif(src, out)


def serve(port, cfg, tag=None, gifs=True, results=RESULTS):
    """Start the GIF scheduler (optional) and serve the dashboard until Ctrl+C."""
    target = Target(tag, results)
    Handler.target, Handler.cfg, Handler.cache = target, cfg, MetricsCache()
    scheduler = None
    if gifs:
        scheduler = RenderScheduler(target, cfg)
        scheduler.start()
    Handler.scheduler = scheduler
    httpd = HTTPServer(('', int(port)), Handler)
    print('=' * 70)
    print('DyCon live dashboard - %s' % ('launch ' + tag if tag else 'following the newest launch in ' + str(results)))
    print('Open in your browser:  http://localhost:%d' % port)
    print('=' * 70, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\nShutting down the dashboard.')
    finally:
        if scheduler is not None:
            scheduler.close()
            scheduler.pool.terminate()
        httpd.server_close()


def launch_of(run):
    """Launch tag of a ``--run`` value: ``TAG`` or ``TAG/<method>/seed<N>``.

    The dashboard always shows a whole launch, so a single run selects its launch (with a notice).
    Raises SystemExit for a value that is not a ``results/<TAG>`` name.
    """
    from dycon.config import check_tag
    parts = [p for p in str(run).strip('/').split('/') if p]
    try:
        tag = check_tag(parts[0] if parts else '')
        if tag in ('.', '..'):
            raise ValueError(tag)
    except ValueError:
        raise SystemExit('--run must be TAG or TAG/<method>/seed<N> of a results/<TAG> folder (got %r)' % (run,))
    if len(parts) > 1:
        print('[notice] --run %s: the dashboard shows the whole launch %s (all its runs)' % (run, tag), flush=True)
    return tag


def main(argv=None):
    """CLI entry point."""
    from dycon.config import load
    from dycon.commands import epilog
    cfg = load()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=epilog())
    parser.add_argument('--run', help='show this launch: TAG (results/<TAG>) or TAG/<method>/seed<N> (its launch); '
                                      'default: follow the newest launch')
    parser.add_argument('--port', type=int, default=cfg.dashboard.port)
    parser.add_argument('--no_gifs', action='store_true', help='do not render episode GIFs')
    parser.add_argument('--fixed_length', action='store_true',
                        help='GIF episodes always 145 steps (default: length grows with the training step)')
    parser.add_argument('--fps', type=float, help='GIF playback speed (default dashboard.fps = %s; lower = slower)'
                        % cfg.dashboard.fps)
    args = parser.parse_args(argv)
    if args.fps:
        cfg.dashboard.fps = args.fps
    if args.fixed_length:
        cfg.dashboard.length_schedule = False
    serve(args.port, cfg, launch_of(args.run) if args.run else None, gifs=not args.no_gifs)
    return 0


# =============================================================================
# Page (HTML + CSS + JS). Same structure and GIF player as support/dashboard.py,
# orange theme. __VIEWS__ is replaced by the JSON list of {name, title} views.
# =============================================================================

def page_html(cfg):
    """The single page, with the GIF views filled in."""
    from dycon.eval_dashboard import BOX_JS
    views = [dict(name=k, title=v.title) for k, v in cfg.dashboard.views.items()]
    return PAGE.replace('__VIEWS__', json.dumps(views)).replace('/*__BOX_JS__*/', BOX_JS)


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DyCon Live Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #1a120b; --card-bg: #2a1d12; --card-border: #4a3220;
      --text: #fff7ed; --text-muted: #d6b89a;
      --accent: #f97316; --accent-hover: #ea580c; --accent-soft: rgba(249,115,22,0.18);
      --success: #84cc16; --warn: #facc15; --danger: #f87171;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
           background: var(--bg); color: var(--text); line-height: 1.5; padding: 24px; }
    .header { display: flex; justify-content: space-between; align-items: center; padding-bottom: 20px;
              border-bottom: 2px solid var(--accent); margin-bottom: 24px; flex-wrap: wrap; gap: 16px; }
    .header-title h1 { font-size: 24px; font-weight: 700; color: var(--accent); }
    .header-title p { color: var(--text-muted); font-size: 14px; }
    .badge { display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 9999px; font-size: 12px;
             font-weight: 600; background: var(--accent-soft); color: var(--accent); border: 1px solid rgba(249,115,22,0.5); }
    .state { padding: 2px 8px; border-radius: 9999px; font-size: 11px; font-weight: 700; text-transform: uppercase; }
    .state.running, .state.training, .state.validating { background: var(--accent-soft); color: var(--accent); }
    .state.completed { background: rgba(132,204,22,0.18); color: var(--success); }
    .state.completed, .state.finished { background: rgba(132,204,22,0.18); color: var(--success); }
    .state.failed, .state.stopped, .state.crashed { background: rgba(248,113,113,0.18); color: var(--danger); }
    .state.stale { background: rgba(250,204,21,0.15); color: var(--warn); }
    .grid-2 { display: grid; grid-template-columns: 3fr 2fr; gap: 24px; margin-bottom: 24px; }
    @media (max-width: 1000px) { .grid-2 { grid-template-columns: 1fr; } }
    .card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; padding: 20px;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3); margin-bottom: 24px; }
    .card-title { font-size: 16px; font-weight: 600; margin-bottom: 16px; display: flex;
                  justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
    .table-wrap { overflow-x: auto; }
    .metrics-table { width: 100%; border-collapse: collapse; font-size: 13px; }
    .metrics-table th, .metrics-table td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--card-border); white-space: nowrap; }
    .metrics-table th { color: var(--text-muted); font-weight: 500; }
    .bar { width: 140px; height: 8px; background: #3b2a1b; border-radius: 4px; overflow: hidden; display: inline-block; vertical-align: middle; }
    .bar > div { height: 100%; background: linear-gradient(90deg, #fb923c, #f97316); }
    .chart-container { position: relative; height: 340px; width: 100%; }
    .controls { display: flex; gap: 12px; align-items: center; font-size: 13px; color: var(--text-muted); flex-wrap: wrap; }
    select { background: var(--card-bg); color: var(--text); border: 1px solid var(--card-border); border-radius: 6px; padding: 4px 8px; font-size: 13px; }
    .btn { background: var(--accent); color: #1a120b; border: none; padding: 6px 14px; border-radius: 6px; font-size: 13px;
           font-weight: 700; cursor: pointer; transition: background 0.2s; }
    .btn:hover { background: var(--accent-hover); }
    .scenarios-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; }
    .scenario-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }
    .scenario-header { padding: 12px 16px; border-bottom: 1px solid var(--card-border); background: rgba(249,115,22,0.08);
                       display: flex; justify-content: space-between; align-items: center; }
    .scenario-header h3 { font-size: 15px; font-weight: 600; }
    .scenario-preview { aspect-ratio: 700 / 766; width: 100%; background: #000; display: flex; align-items: center; justify-content: center; overflow: hidden; }
    .scenario-preview img { width: 100%; height: 100%; object-fit: contain; }
    .scenario-placeholder { color: var(--text-muted); font-size: 13px; text-align: center; padding: 24px; }
    .scenario-footer { padding: 10px 16px; font-size: 12px; color: var(--text-muted); border-top: 1px solid var(--card-border);
                       display: flex; justify-content: space-between; gap: 8px; }
    .scenario-error { padding: 10px 16px; font-size: 11px; color: #fecaca; background: rgba(248,113,113,0.12);
                      border-top: 1px solid rgba(248,113,113,0.4); white-space: pre-wrap; word-break: break-word; max-height: 120px; overflow: auto; }
    .legend { font-size: 12px; color: var(--text-muted); }
    .legend b { display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 3px solid; margin: 0 4px 0 10px; vertical-align: middle; }
    .empty { padding: 40px; text-align: center; color: var(--text-muted); }
    .periodic-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 18px; }
    .periodic-grid canvas { width: 100%; height: 240px; display: block; }
    .periodic-note { font-size: 12px; color: var(--text-muted); margin-top: 2px; }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <div class="header">
    <div class="header-title">
      <h1>DyCon Live Dashboard <span id="tag-name" style="color:var(--text)"></span></h1>
      <p id="root-name">Waiting for a launch: bash scripts/dycon_train.sh --tag TAG</p>
      <p id="launch-times"></p>
    </div>
    <div style="display:flex; align-items:center; gap:12px;">
      <span class="badge" id="follow-badge"></span>
      <span class="badge" id="conn-badge">CONNECTING</span>
      <a class="btn" href="/train_only" id="train-only-link" style="text-decoration:none" hidden>Train-only runs (<span id="train-only-n">0</span>)</a>
      <a class="btn" href="/strategy" style="text-decoration:none">Strategy matrix</a>
      <button class="btn" onclick="openSave()" id="save-open">Save&hellip;</button>
      <button class="btn" onclick="refreshAll()">Refresh now</button>
    </div>
  </div>
  <div id="save-panel" hidden style="margin:12px 0; padding:14px 16px; border:1px solid var(--border, #444); border-radius:10px;">
    <div style="display:flex; justify-content:space-between; align-items:center">
      <b>Save the data of this launch</b><button class="btn" onclick="closeSave()">Close</button>
    </div>
    <p style="color:var(--text-muted); margin:6px 0 10px">Always: training reward, mean &plusmn; std over all seeds (CSV + PNG).
      Per selected seed: a GIF of the first policy and one of the best policy at the end of training (dashboard style, on the
      strategy test scene). Per selected seed and step: the strategy matrix (PNG + CSV). Files are written to
      results/&lt;TAG&gt;/exports/&lt;date_time&gt;/ (nothing is downloaded); the GIFs take a few seconds each.</p>
    <div style="display:flex; gap:28px; flex-wrap:wrap; align-items:flex-start">
      <div><b>Seeds</b> <button class="btn" onclick="saveAll('save-seeds', true)">All</button>
        <button class="btn" onclick="saveAll('save-seeds', false)">None</button><div id="save-seeds" style="margin-top:6px"></div></div>
      <div><b>Strategy-matrix steps</b> <button class="btn" onclick="saveAll('save-steps', true)">All</button>
        <button class="btn" onclick="saveAll('save-steps', false)">None</button><br>
        <select id="save-steps" multiple size="10" style="min-width:200px; margin-top:6px"></select>
        <div style="color:var(--text-muted); font-size:12px">Ctrl / Shift + click: several steps</div></div>
    </div>
    <div style="margin-top:10px"><button class="btn" onclick="doSave()">Save</button> <span id="save-status"></span></div>
  </div>

  <div class="card">
    <div class="card-title"><span>Runs of this launch</span><span class="legend" id="runs-summary"></span></div>
    <div class="table-wrap">
      <table class="metrics-table">
        <thead><tr><th>Run</th><th>State</th><th>Started</th><th>Elapsed</th><th>Ended</th><th>Steps (done / total)</th><th>Reward (100 ep)</th>
          <th>Best Val M1</th><th>Last Val M1</th><th>Speed</th><th>ETA</th><th>Last checkpoint</th><th>Updates</th><th>Obs / K / Reconnect</th></tr></thead>
        <tbody id="runs-rows"><tr><td colspan="14" class="empty">No runs yet.</td></tr></tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="card-title">
        <span>Training curves</span>
        <span class="controls">
          <label>Metric <select id="tag-select"></select></label>
          <label><input type="checkbox" id="agg-toggle"> mean &plusmn; std over seeds</label>
        </span>
      </div>
      <div class="chart-container"><canvas id="mainChart"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title"><span>Validation (Val M1 at each checkpoint)</span></div>
      <div class="chart-container"><canvas id="valChart"></canvas></div>
    </div>
  </div>

  <div class="card" id="periodic-card" hidden>
    <div class="card-title">
      <span>Periodic evaluation <span class="legend" id="periodic-sub"></span></span>
      <label class="controls">Run <select id="periodic-run"></select></label>
    </div>
    <div class="periodic-grid" id="periodic-grid"></div>
    <div class="periodic-note">One box per evaluation point over its scenarios (the same scenarios every time, greedy policy,
      final-eval procedure): box Q1&ndash;Q3, white line median, &#9670; mean, whiskers 1.5 IQR, dots beyond. Dashed line:
      schedules frozen (--freeze-schedules-at). Slope: least-squares slope of the means after the freeze (or over the
      last half of the points) per 1M steps &plusmn; its standard error.</div>
  </div>

  <div class="card-title" style="margin-top: 8px;">
    <span>Live greedy episodes (a new random episode every time one ends)
      <span class="legend">&nbsp; agent <b style="background:#f97316;border-color:#1e1e1e;border-width:1px"></b>
      invader <b style="background:#000;border-color:#000;border-radius:0;transform:rotate(45deg);width:8px;height:8px;border-width:1px"></b>
      link <b style="border-color:#ffdd78;border-radius:0;height:3px;width:14px;border-width:2px"></b>
      &nbsp;ring = target colour <b style="border-color:#e62828"></b>red <b style="border-color:#28be3c"></b>green
      <b style="border-color:#325aeb"></b>blue <b style="border-color:#969696"></b>none
      <b style="border-color:#e6e6e6;border-style:dashed"></b>head &ne; behaviour
      &nbsp;tag = role (collect / defend / deliver)</span></span>
    <label class="controls">Run <select id="run-select"><option value="">No runs yet</option></select></label>
  </div>
  <div class="scenarios-grid" id="scenarios-grid"></div>

  <script>
    const VIEWS = __VIEWS__;
    const PALETTE = ['#f97316', '#fb923c', '#fdba74', '#f59e0b', '#ea580c', '#fed7aa', '#c2410c', '#fcd34d'];
    let mainChart = null, valChart = null;
    let currentTag = null, selectedRun = null, userPicked = false;
    const PLAYER = {};

    function fmtNum(v, d) { return (v === null || v === undefined) ? '-' : Number(v).toFixed(d); }
    function fmtInt(v) { return (v === null || v === undefined) ? '-' : Number(v).toLocaleString(); }
    function fmtTime(iso) {   // '2026-11-17T10:55:55+09:00' -> '11-17 10:55:55' (local time of the run's zone)
      return iso ? iso.slice(5, 19).replace('T', ' ') : '-';
    }
    function fmtDur(s) {
      if (s === null || s === undefined) return '-';
      s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
      return h ? `${h}h${String(m).padStart(2, '0')}m` : `${m}m${String(s % 60).padStart(2, '0')}s`;
    }

    function buildViewCards() {
      const grid = document.getElementById('scenarios-grid');
      VIEWS.forEach(v => {
        const s = v.name;
        PLAYER[s] = { run: null, shownId: -1, requested: -1, pending: null, url: null, timer: null, durationMs: 12000 };
        grid.insertAdjacentHTML('beforeend', `
          <div class="scenario-card">
            <div class="scenario-header"><h3>${v.title}</h3><span class="badge" style="font-size:11px">${s}</span></div>
            <div class="scenario-preview">
              <img id="img-${s}" alt="${s}" hidden>
              <div class="scenario-placeholder" id="ph-${s}">Waiting for the first policy snapshot...</div>
            </div>
            <pre class="scenario-error" id="err-${s}" hidden></pre>
            <div class="scenario-footer"><span id="info-${s}">&nbsp;</span><span id="ts-${s}">&nbsp;</span></div>
          </div>`);
      });
    }

    // ---- GIF player: new GIF as soon as the current one ends, else replay ---
    function showPlaceholder(s, text) { const ph = document.getElementById('ph-' + s); ph.textContent = text; ph.hidden = false; }
    function resetPlayer(s, runName) {
      const p = PLAYER[s]; clearTimeout(p.timer);
      if (p.url) URL.revokeObjectURL(p.url);
      if (p.pending) URL.revokeObjectURL(p.pending.url);
      Object.assign(p, { run: runName, shownId: -1, requested: -1, pending: null, url: null, timer: null });
      const img = document.getElementById('img-' + s); img.hidden = true; img.removeAttribute('src');
    }
    function startGif(s, url, durationMs) {
      // (Re)start a GIF from its first frame and schedule onEnded() for its end.
      const p = PLAYER[s]; const img = document.getElementById('img-' + s);
      clearTimeout(p.timer);
      img.onload = () => { p.timer = setTimeout(() => onEnded(s), Math.max(1000, durationMs || 12000)); };
      img.src = ''; img.src = url; img.hidden = false;
      document.getElementById('ph-' + s).hidden = true;
    }
    function show(s, item) {
      const p = PLAYER[s];
      if (p.url && p.url !== item.url) URL.revokeObjectURL(p.url);
      p.url = item.url; p.shownId = item.id; p.durationMs = item.durationMs;
      startGif(s, item.url, item.durationMs);
      document.getElementById('ts-' + s).textContent = 'policy @ ' + Number(item.step).toLocaleString() + ' steps (' + item.source + ')';
      document.getElementById('info-' + s).textContent =
        'agents ' + item.nStart + (item.nEvents ? ` (+${item.nEvents} changes)` : '') + ' · ' + (item.length || 145) + ' steps · return ' + Number(item.ret).toFixed(2);
    }
    function onEnded(s) {
      const p = PLAYER[s];
      if (p.pending) { const next = p.pending; p.pending = null; show(s, next); }
      else if (p.url) startGif(s, p.url, p.durationMs);      // nothing new yet: replay
    }
    async function loadRender(s, run, v) {
      const p = PLAYER[s]; p.requested = v.render_id;
      try {
        const res = await fetch('/media/' + encodeURIComponent(run.name) + '/scenario_' + s + '.gif?v=' + v.render_id);
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const blob = await res.blob();
        if (p.run !== run.name) return;
        if (p.pending) URL.revokeObjectURL(p.pending.url);
        const item = { url: URL.createObjectURL(blob), id: v.render_id, durationMs: v.duration_ms, step: v.step,
                       source: v.source, ret: v.ret, nStart: v.n_start, nEvents: v.n_events, length: v.length };
        if (p.shownId < 0) show(s, item); else p.pending = item;   // first GIF: show at once
      } catch (err) { p.requested = -1; }
    }
    function updateRunSelect(runs) {
      const sel = document.getElementById('run-select');
      const ids = runs.map(r => r.id), signature = ids.join('|');
      if (sel.dataset.ids !== signature) {
        sel.innerHTML = '';
        if (!ids.length) sel.add(new Option('No runs yet', ''));
        ids.forEach(n => sel.add(new Option(n, n)));
        sel.dataset.ids = signature;
      }
      if (!userPicked || !ids.includes(selectedRun)) { selectedRun = ids[0] || null; userPicked = false; }
      sel.value = selectedRun || '';
    }
    function updateViews(status) {
      const runs = status.runs || [];
      updateRunSelect(runs);
      const run = runs.find(r => r.id === selectedRun);
      VIEWS.forEach(({ name: s }) => {
        const p = PLAYER[s];
        const runName = run ? run.name : null;
        if (p.run !== runName) resetPlayer(s, runName);
        const v = run && run.views ? run.views[s] : null;
        const errBox = document.getElementById('err-' + s);
        errBox.hidden = !(v && v.error); if (v && v.error) errBox.textContent = 'Render failed: ' + v.error;
        if (v && v.render_id) {
          const known = Math.max(p.shownId, p.pending ? p.pending.id : -1, p.requested);
          if (v.render_id > known) loadRender(s, run, v);
        } else if (p.shownId < 0) {
          showPlaceholder(s, run ? 'Rendering the first episode...' : 'Waiting for the first policy snapshot...');
        }
      });
    }

    // ---- charts -------------------------------------------------------------
    function chartOptions(yLabel) {
      return { responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
        interaction: { mode: 'nearest', intersect: false },
        scales: {
          x: { type: 'linear', title: { display: true, text: 'Environment steps', color: '#d6b89a' },
               grid: { color: 'rgba(249,115,22,0.08)' }, ticks: { color: '#d6b89a' } },
          y: { title: { display: true, text: yLabel, color: '#d6b89a' },
               grid: { color: 'rgba(249,115,22,0.08)' }, ticks: { color: '#d6b89a' } } },
        plugins: { legend: { labels: { color: '#fff7ed', filter: item => !item.text.startsWith('_') } } } };
    }
    function initCharts() {
      mainChart = new Chart(document.getElementById('mainChart'), { type: 'line', data: { datasets: [] }, options: chartOptions('reward') });
      valChart = new Chart(document.getElementById('valChart'), { type: 'line', data: { datasets: [] }, options: chartOptions('Val M1 (mean episodic reward)') });
    }
    const xy = pts => pts.map(p => ({ x: p[0], y: p[1] }));
    function line(label, pts, color, extra) {
      return Object.assign({ label: label, data: xy(pts), borderColor: color, backgroundColor: 'transparent',
                             borderWidth: 2, pointRadius: pts.length > 40 ? 0 : 2 }, extra || {});
    }
    async function fetchMetrics() {
      if (!mainChart) return;
      const tag = document.getElementById('tag-select').value || 'reward';
      const agg = document.getElementById('agg-toggle').checked ? 1 : 0;
      const data = await (await fetch(`/api/metrics?tag=${encodeURIComponent(tag)}&agg=${agg}`)).json();
      const sel = document.getElementById('tag-select');
      if (sel.dataset.tags !== data.tags.join('|')) {
        const current = sel.value || 'reward'; sel.innerHTML = '';
        data.tags.forEach(t => sel.add(new Option(t, t))); sel.value = current; sel.dataset.tags = data.tags.join('|');
      }
      const ds = [];
      data.series.forEach((s, k) => {
        const c = PALETTE[k % PALETTE.length];
        if (agg) {
          ds.push(line('_lo' + k, s.lo, 'transparent', { pointRadius: 0, borderWidth: 0 }));
          ds.push(line('_hi' + k, s.hi, 'transparent', { pointRadius: 0, borderWidth: 0, fill: '-1', backgroundColor: c + '33' }));
          ds.push(line(s.label, s.mean, c));
        } else {
          ds.push(line(s.label, s.points, c));
        }
      });
      mainChart.data.datasets = ds;
      mainChart.options.scales.y.title.text = tag;
      mainChart.update();
    }
    async function fetchVal() {
      if (!valChart) return;
      const data = await (await fetch('/api/val')).json();
      valChart.data.datasets = data.series.map((s, k) => line(s.label, s.points, PALETTE[k % PALETTE.length], { pointRadius: 3 }));
      valChart.update();
    }
    // ---- periodic evaluation: box plots against steps ------------------------
/*__BOX_JS__*/
    const PER = { index: '', run: null, data: null };
    function slope(xs, ys) {      // least squares; returns [slope, se] or null
      const n = xs.length; if (n < 3) return null;
      const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
      let sxx = 0, sxy = 0; for (let i = 0; i < n; i++) { sxx += (xs[i] - mx) ** 2; sxy += (xs[i] - mx) * (ys[i] - my); }
      if (!sxx) return null; const b = sxy / sxx; let rss = 0;
      for (let i = 0; i < n; i++) rss += (ys[i] - my - b * (xs[i] - mx)) ** 2;
      return [b, Math.sqrt(rss / (n - 2) / sxx)];
    }
    function drawPeriodic() {
      const D = PER.data; if (!D) return;
      const grid = document.getElementById('periodic-grid');
      if (grid.dataset.metrics !== D.metrics.join('|')) {
        grid.innerHTML = D.metrics.map(m => `<div><canvas id="per-${m}"></canvas><div class="periodic-note" id="per-note-${m}"></div></div>`).join('');
        grid.dataset.metrics = D.metrics.join('|');
      }
      document.getElementById('periodic-sub').textContent = `· ${D.run} · ${D.steps.length} point(s) · first ${D.episodes} scenarios of ${D.set}`
        + (D.freeze_at ? ` · schedules frozen at ${fmtInt(D.freeze_at)}` : '');
      const xmax = Math.max(D.total_steps || 0, ...D.steps, D.freeze_at || 0, 1);
      D.metrics.forEach(m => {
        const cv = document.getElementById('per-' + m), dpr = window.devicePixelRatio || 1;
        const W = cv.clientWidth, H = cv.clientHeight; cv.width = W * dpr; cv.height = H * dpr;
        const x = cv.getContext('2d'); x.scale(dpr, dpr); x.clearRect(0, 0, W, H);
        const boxes = D.values[m].map(v => boxStats(v || []));
        const ok = boxes.filter(b => b);
        x.font = '12px sans-serif'; x.fillStyle = '#fff7ed'; x.textAlign = 'left';
        x.fillText(D.labels[m] || m, 52, 14);
        if (!ok.length) { x.fillStyle = '#d6b89a'; x.fillText('no values', 52, 40); return; }
        let lo = Math.min(...ok.map(b => b.min)), hi = Math.max(...ok.map(b => b.max));
        const span = (hi - lo) || 1; lo -= 0.04 * span; hi += 0.06 * span;
        const pad = { l: 52, r: 12, t: 22, b: 26 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
        const sx = s => pad.l + pw * s / xmax, sy = v => pad.t + ph * (1 - (v - lo) / (hi - lo));
        x.strokeStyle = 'rgba(249,115,22,0.12)'; x.fillStyle = '#d6b89a'; x.font = '11px sans-serif';
        for (let i = 0; i <= 4; i++) { const v = lo + (hi - lo) * i / 4, yy = sy(v);
          x.beginPath(); x.moveTo(pad.l, yy); x.lineTo(W - pad.r, yy); x.stroke(); x.textAlign = 'right';
          x.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2), pad.l - 4, yy + 4); }
        const tick = xmax > 4e6 ? 1e6 * Math.ceil(xmax / 1e6 / 10) : Math.max(1, Math.pow(10, Math.floor(Math.log10(xmax))) / 2);
        x.textAlign = 'center';
        for (let s = 0; s <= xmax + 1; s += tick) x.fillText(s >= 1e6 ? (s / 1e6) + 'M' : s >= 1e3 ? (s / 1e3) + 'k' : String(s), sx(s), H - 8);
        if (D.freeze_at) { x.save(); x.setLineDash([5, 4]); x.strokeStyle = '#facc15'; x.beginPath();
          x.moveTo(sx(D.freeze_at), pad.t); x.lineTo(sx(D.freeze_at), pad.t + ph); x.stroke(); x.restore();
          x.fillStyle = '#facc15'; x.textAlign = 'left'; x.fillText('frozen', sx(D.freeze_at) + 3, pad.t + 10); }
        const gap = D.steps.length > 1 ? Math.min(...D.steps.slice(1).map((s, i) => sx(s) - sx(D.steps[i]))) : 40;
        const w = Math.max(4, Math.min(18, gap * 0.6));
        boxes.forEach((b, i) => { if (b) drawBox(x, b, sx(D.steps[i]), w, (v, a) => [a, sy(v)], '#f97316'); });
        // trend of the means after the freeze (or over the last half of the points)
        const idx = D.steps.map((s, i) => i).filter(i => D.mean[m][i] !== null &&
          (D.freeze_at ? D.steps[i] >= D.freeze_at : i >= Math.floor(D.steps.length / 2)));
        const fit = slope(idx.map(i => D.steps[i] / 1e6), idx.map(i => D.mean[m][i]));
        const last = D.mean[m].length ? D.mean[m][D.mean[m].length - 1] : null, lse = D.se[m].length ? D.se[m][D.se[m].length - 1] : null;
        document.getElementById('per-note-' + m).textContent = `last: ${fmtNum(last, 3)} ± ${fmtNum(lse, 3)} (SE)` +
          (fit ? ` · slope ${D.freeze_at ? 'after freeze' : 'last half'}: ${fit[0] >= 0 ? '+' : ''}${fit[0].toFixed(3)} / 1M steps ± ${fit[1].toFixed(3)}` : '');
      });
    }
    async function fetchPeriodic() {
      const idx = await (await fetch('/api/periodic_index')).json();
      const card = document.getElementById('periodic-card');
      card.hidden = !idx.runs.length;
      if (!idx.runs.length) { PER.data = null; return; }
      const sel = document.getElementById('periodic-run'), ids = idx.runs.map(r => r.id);
      if (sel.dataset.ids !== ids.join('|')) { const cur = sel.value; sel.innerHTML = ''; ids.forEach(i => sel.add(new Option(i, i)));
        sel.dataset.ids = ids.join('|'); if (ids.includes(cur)) sel.value = cur; }
      const run = sel.value || ids[0], sig = JSON.stringify(idx.runs.find(r => r.id === run));
      if (PER.run === run && PER.index === sig) return;
      PER.data = await (await fetch('/api/periodic?run=' + encodeURIComponent(run))).json();
      PER.run = run; PER.index = sig; drawPeriodic();
    }
    async function fetchRuns() {
      const data = await (await fetch('/api/runs')).json();
      if (data.tag !== currentTag) {          // a new launch: forget everything of the previous one
        currentTag = data.tag; selectedRun = null; userPicked = false;
        VIEWS.forEach(({ name }) => resetPlayer(name, null));
      }
      document.getElementById('tag-name').textContent = data.tag ? '· ' + data.tag : '';
      document.getElementById('root-name').textContent = data.root ? 'Results: ' + data.root
        : 'Waiting for a launch: bash scripts/dycon_train.sh --tag TAG';
      document.getElementById('follow-badge').textContent = data.follow ? 'FOLLOWING NEWEST LAUNCH' : 'FIXED TAG';
      document.getElementById('train-only-link').hidden = !data.train_only_launches;
      document.getElementById('train-only-n').textContent = data.train_only_launches || 0;
      const L = data.launch;
      document.getElementById('launch-times').textContent = L ? `Launch ${L.status} · started ${L.start_local.replace('T', ' ')} (${L.timezone})`
        + ` · elapsed ${fmtDur(L.elapsed_s)}` + (L.end_local ? ` · ended ${L.end_local.replace('T', ' ')}` : '') : '';
      const rows = document.getElementById('runs-rows');
      if (!data.runs.length) { rows.innerHTML = '<tr><td colspan="14" class="empty">No runs yet.</td></tr>'; document.getElementById('runs-summary').textContent = ''; return; }
      rows.innerHTML = data.runs.map(r => {
        const pct = Math.round(1000 * (r.progress || 0)) / 10;
        const st = r.state === 'running' ? (r.phase || 'running') : r.state;
        return `<tr><td><strong>${r.id}</strong></td>
          <td><span class="state ${st}">${st}</span></td>
          <td>${fmtTime(r.start_local)}</td>
          <td>${fmtDur(r.elapsed_s)}</td>
          <td>${fmtTime(r.end_local)}</td>
          <td><span class="bar"><div style="width:${pct}%"></div></span> ${fmtInt(r.steps)} / ${fmtInt(r.total_steps)} (${pct.toFixed(1)}%)</td>
          <td>${fmtNum(r.reward, 2)}</td>
          <td>${fmtNum(r.best_val, 2)}${r.best_val_step ? ' <span class="legend">@ ' + fmtInt(r.best_val_step) + '</span>' : ''}</td>
          <td>${fmtNum(r.last_val, 2)}</td>
          <td>${r.speed ? r.speed.toFixed(0) + ' steps/s' : '-'}</td>
          <td>${fmtDur(r.eta_s)}</td>
          <td>${fmtInt(r.last_checkpoint)}</td>
          <td>${fmtInt(r.updates)}</td>
          <td>${r.sensing || r.obs_mode || '-'} / ${r.K === null || r.K === undefined ? '-' : r.K} / ${r.reconnect || 'off'}</td></tr>`; }).join('');
      const counts = {}; data.runs.forEach(r => counts[r.state] = (counts[r.state] || 0) + 1);
      document.getElementById('runs-summary').textContent = Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(' · ');
    }
    async function fetchViews() {
      try {
        const q = selectedRun ? '?run=' + encodeURIComponent(selectedRun) : '';
        updateViews(await (await fetch('/api/status' + q)).json());
      } catch (err) { console.error(err); }
    }
    async function refreshAll() {
      const badge = document.getElementById('conn-badge');
      try {
        await fetchRuns();
        await fetchViews();
        await Promise.all([fetchMetrics(), fetchVal(), fetchPeriodic()]);
        badge.textContent = 'LIVE'; badge.style.opacity = 1;
      } catch (err) { console.error(err); badge.textContent = 'DISCONNECTED'; badge.style.opacity = 0.6; }
    }

    window.onload = () => {
      buildViewCards();
      document.getElementById('run-select').addEventListener('change', ev => { selectedRun = ev.target.value || null; userPicked = true; fetchViews(); });
      document.getElementById('tag-select').addEventListener('change', fetchMetrics);
      document.getElementById('agg-toggle').addEventListener('change', fetchMetrics);
      document.getElementById('periodic-run').addEventListener('change', () => { PER.index = ''; fetchPeriodic(); });
      window.addEventListener('resize', drawPeriodic);
      try { initCharts(); } catch (err) { console.error('Chart.js unavailable (offline?):', err); }
      refreshAll();
      // ---- Save button (user, 2026-11-22): export to results/<TAG>/exports/<time>/ ----
      const stepText = s => s === null || s === undefined ? '-' : Number(s).toLocaleString();
      async function openSave() {
        document.getElementById('save-panel').hidden = false;
        const r = await fetch('/api/export_options'); const d = await r.json();
        document.getElementById('save-seeds').innerHTML = d.runs.length ? d.runs.map(x =>
          '<label style="display:block"><input type="checkbox" value="' + x.id + '" checked> ' + x.id +
          ' <span style="color:var(--text-muted)">(first ckpt ' + stepText(x.first_step) + ', ' + (x.end_label || '-') + ' ' +
          stepText(x.end_step) + ', ' + x.strategy_steps.length + ' matrices)</span></label>').join('') : 'No runs in this launch.';
        const steps = [...new Set(d.runs.flatMap(x => x.strategy_steps))].sort((a, b) => a - b);
        const sel = document.getElementById('save-steps');
        sel.innerHTML = steps.map(s => '<option value="' + s + '">' + stepText(s) + '</option>').join('');
        if (steps.length) sel.options[steps.length - 1].selected = true;
        document.getElementById('save-status').textContent = steps.length ? '' :
          'No strategy recordings in this launch (train with --strategy_matrix): reward and GIFs only.';
      }
      function closeSave() { document.getElementById('save-panel').hidden = true; }
      function saveAll(id, on) {
        const el = document.getElementById(id);
        if (el.tagName === 'SELECT') [...el.options].forEach(o => o.selected = on);
        else el.querySelectorAll('input').forEach(i => i.checked = on);
      }
      async function doSave() {
        const runs = [...document.querySelectorAll('#save-seeds input:checked')].map(i => i.value);
        const steps = [...document.getElementById('save-steps').selectedOptions].map(o => o.value);
        const st = document.getElementById('save-status');
        if (!runs.length) { st.textContent = 'Select at least one seed.'; return; }
        const r = await fetch('/api/export?runs=' + encodeURIComponent(runs.join(',')) + '&steps=' + steps.join(','));
        if (!r.ok) { st.textContent = 'Error ' + r.status; return; }
        const d = await r.json();
        const poll = async () => {
          const q = await fetch('/api/export_status?id=' + encodeURIComponent(d.id));
          if (!q.ok) { st.textContent = 'Unknown export'; return; }
          const s = await q.json(), where = 'results/' + String(s.folder).split('/results/').pop();
          if (s.state === 'done') { st.textContent = 'Saved to ' + where + (s.skipped && s.skipped.length ?
            ' (' + s.skipped.length + ' item(s) skipped: see manifest.json)' : ''); return; }
          if (s.state === 'failed') { st.textContent = 'Failed: ' + s.message; return; }
          st.textContent = 'Saving to ' + where + ' ... ' + s.done + ' / ' + s.total + ' (' + s.message + ')';
          setTimeout(poll, 1500);
        };
        poll();
      }
      setInterval(refreshAll, 3000);
      setInterval(fetchViews, 1000);
    };
  </script>
</body>
</html>
"""



# =============================================================================
# Strategy-matrix page (/strategy): plan copies recorded by dycon.strategy at
# every checkpoint on one fixed val35 scenario (train with --strategy_matrix).
# =============================================================================

STRATEGY_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DyCon Strategy Matrix</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    :root { --bg: #1a120b; --card-bg: #2a1d12; --card-border: #4a3220; --text: #fff7ed; --text-muted: #d6b89a;
            --accent: #f97316; }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
           background: var(--bg); color: var(--text); line-height: 1.5; padding: 24px; }
    h1 { font-size: 22px; color: var(--accent); }
    .muted { color: var(--text-muted); font-size: 13px; }
    .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
              padding-bottom: 16px; border-bottom: 2px solid var(--accent); margin-bottom: 18px; }
    .card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    .card-title { font-weight: 700; margin-bottom: 10px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
    .controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; align-items: end; }
    label { font-size: 13px; color: var(--text-muted); display: flex; flex-direction: column; gap: 4px; }
    select, input[type=range] { width: 100%; }
    select { background: #1f150c; color: var(--text); border: 1px solid var(--card-border); border-radius: 6px; padding: 4px 6px; }
    .btn { background: var(--accent); color: #1a120b; border: 0; border-radius: 6px; padding: 7px 14px; font-weight: 700; cursor: pointer; text-decoration: none; }
    .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
    canvas { max-width: 100%; }
    .stat { font-size: 15px; } .stat b { color: var(--accent); }
    .empty { padding: 40px; text-align: center; color: var(--text-muted); }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Strategy matrix <span id="tag" style="color:var(--text)"></span></h1>
      <p class="muted">Every agent's own plan copy P<sub>i</sub><sup>(K)</sup> on one fixed val35 scenario, replayed greedily
        at every checkpoint: the most probable role it gives to every agent. Record it with <code>--strategy_matrix</code>.</p>
    </div>
    <a class="btn" href="/">&larr; Dashboard</a>
  </div>
  <div id="empty" class="card empty" hidden>No strategy recordings in this launch yet. Train with
    <code>bash scripts/dycon_train.sh --tag TAG --strategy_matrix</code>; a recording appears at every checkpoint (every 100k steps).</div>
  <div id="main" hidden>
    <div class="card">
      <div class="controls">
        <label>Run <select id="run"></select></label>
        <label>Checkpoint: <span id="ck-label"></span><input type="range" id="ck" min="0" max="0" value="0"></label>
        <label>Step
          <select id="tmode"><option value="auto" selected>Auto (matrix follows the animation)</option>
            <option value="manual">Manual (slider)</option></select></label>
        <label>Step t: <span id="t-label"></span><input type="range" id="t" min="0" max="144" value="0"></label>
        <label id="v42round-lab" hidden>Matrix (DyCon v4.2)
          <select id="v42round"><option value="1" selected>After the rounds</option>
            <option value="0">Round 0 (own proposals)</option><option value="both">Both, side by side</option></select></label>
        <label>Animation
          <span style="display:flex; gap:8px"><button class="btn" id="play">&#9654; Play</button>
          <select id="speed"><option value="250">4 steps/s</option><option value="100" selected>10 steps/s</option><option value="40">25 steps/s</option></select>
          <button class="btn" id="export" title="Write a real GIF of this checkpoint and scenario">Export GIF</button></span>
          <span id="export-info" class="muted"></span></label>
      </div>
    </div>
    <div class="grid2">
      <div class="card">
        <div class="card-title"><span>Who does what, according to whom: row i = agent i's plan copy, column j = agent j;
          the letter is the role i believes j plays (most probable). Diagonal (outlined) = each agent's own role.
          Hover a cell for the probability.</span><span id="letter-legend" class="muted"></span></div>
        <canvas id="letters" width="560" height="360" style="cursor:crosshair"></canvas>
        <div id="cell-info" class="muted" style="min-height:20px"></div>
      </div>
      <div class="card">
        <div class="card-title"><span>Scenario replay at this checkpoint (same episode as the matrix, same step t): agents
          coloured by their own current role; white dot = carrying; amber lines = radio links; cones in mode B;
          green ring = join, red ring = leave.</span></div>
        <canvas id="anim" width="520" height="546"></canvas>
      </div>
    </div>
    <div class="card">
      <div class="card-title"><span>Consensus disagreement D<sub>t</sub> (JS between connected copies; 0 = full agreement)</span>
        <span class="stat">t = <b id="t-now">0</b> &middot; D<sub>t</sub> = <b id="d-now">-</b> &middot; active: <b id="active-now">-</b></span></div>
      <div style="height:200px"><canvas id="d-chart"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title"><span>Role over time per agent (own row argmax; opacity = probability; dark = absent;
        white line = current step; ▲ join / ▼ leave). Bottom row "team": share of active agents in each role.</span><span id="role-legend" class="muted"></span></div>
      <canvas id="strip" width="1100" height="200"></canvas>
    </div>
  </div>
<script>
const ROLE_COL = ['#38bdf8', '#ec4899', '#84cc16', '#facc15', '#a78bfa'];
const LETTER_COL = { c: '#38bdf8', D: '#ec4899', r: '#84cc16',   // collect / defend / deliver (retrieve)
  R: '#dc2626', G: '#16a34a', B: '#2563eb', I: '#000000', S: '#ffffff' };   // v4 jobs (user 2026-12-07)
function jobPlan() { const L = DATA.role_letters || []; return L.length === 5 && 'RGBIS'.split('').every(x => L.includes(x)); }
function hexRgb(h) { return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)); }
function temperature(k, p, base) {   // v4: role colour blended toward neutral grey by 1 - p ("role temperature")
  const c = hexRgb(base || colOf(k)), q = Math.max(0, Math.min(1, p));
  return c.map(v => Math.round(v * q + 128 * (1 - q)));
}
function inkOf(rgb) { return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 140 ? '#000000' : '#ffffff'; }
function letterOf(k) { return DATA.role_letters ? DATA.role_letters[k] : String(k); }
function colOf(k) { return LETTER_COL[letterOf(k)] || ROLE_COL[k % ROLE_COL.length]; }
function argmax(row) { let k = 0; row.forEach((v, q) => { if (v > row[k]) k = q; }); return k; }
let INDEX = null, DATA = null, chart = null, timer = null;
const $ = id => document.getElementById(id);
function hexA(hex, a) { const n = parseInt(hex.slice(1), 16); return `rgba(${n>>16&255},${n>>8&255},${n&255},${a})`; }

async function loadIndex() {
  const r = await fetch('/api/strategy_index'); INDEX = await r.json();
  $('tag').textContent = INDEX.tag ? '· ' + INDEX.tag : '';
  const runs = INDEX.runs.filter(x => x.steps.length);
  $('empty').hidden = runs.length > 0; $('main').hidden = runs.length === 0;
  const sel = $('run'), prev = sel.value;
  sel.innerHTML = runs.map(x => `<option value="${x.id}">${x.id} (${x.steps.length} checkpoints)</option>`).join('');
  if (runs.some(x => x.id === prev)) sel.value = prev;
  const sig = JSON.stringify(runs.map(x => [x.id, x.steps.length]));
  if (runs.length && sig !== LAST_SIG) { LAST_SIG = sig; setRun(false); }   // reload only when something new arrived
}
let LAST_SIG = null;
function steps() { const r = INDEX.runs.find(x => x.id === $('run').value); return r ? r.steps : []; }
function setRun(resetCk) {
  const s = steps(), ck = $('ck'); const atEnd = +ck.value >= +ck.max;
  ck.max = Math.max(0, s.length - 1);
  if (resetCk || atEnd) ck.value = ck.max;
  loadCheckpoint();
}
async function loadCheckpoint() {
  const s = steps(); if (!s.length) return;
  const step = s[+$('ck').value];
  $('ck-label').textContent = step.toLocaleString() + ' env steps';
  const r = await fetch(`/api/strategy?run=${encodeURIComponent($('run').value)}&step=${step}`);
  if (!r.ok) return;
  DATA = await r.json();
  const N = DATA.alive[0].length, T = DATA.D.length;
  $('t').max = T - 1; if (+$('t').value > T - 1) $('t').value = T - 1;
  const legend = jobPlan()      // v4: outlined swatches (black I / white S stay visible on the dark page)
    ? DATA.role_names.map((n, k) => `<span style="display:inline-block;width:11px;height:11px;background:${colOf(k)};` +
        `border:1px solid #9ca3af;vertical-align:-1px"></span> <b>${letterOf(k)}</b> ${n}`).join(' &nbsp; ') +
      ' &nbsp; <span>· cell = most probable job, its probability underneath; colour fades to grey as p falls</span>'
    : DATA.role_names.map((n, k) => `<span style="color:${colOf(k)}">■ <b>${letterOf(k)}</b></span> ${n}`).join(' &nbsp; ');
  $('role-legend').innerHTML = legend;
  $('letter-legend').innerHTML = legend + ' &nbsp; <span>· blank = row not held / agent absent</span>';
  $('v42round-lab').hidden = !DATA.B_job;
  if (DATA.B_job) $('letter-legend').innerHTML = Array.from({ length: DATA.P_own[0][0][0].length }, (_, k) =>
      `<span style="color:${v42Col(k)}">■ <b>${k}</b></span>`).join(' ') + ' &nbsp; <span>· latent job (number), certainty underneath, ' +
    'colour fades to grey as p falls; small square = map entry the job points to; diagonal = the job the agent will do (100 %), ' +
    '"←l" = decided by agent l\'s claim; grey = no claim held</span>';
  drawChart(); drawStrip(); drawStep();
  if ($('tmode').value === 'auto' && !timer) startPlay();     // Auto (default): play and follow
}
const LM = { left: 80, top: 40, pad: 10 };
function letterGeom(N) { const cv = $('letters'); const c = Math.min((cv.width - LM.left - LM.pad) / N, (cv.height - LM.top - LM.pad) / N); return c; }
// DyCon v4.2 (dycon42/viz.py): one claim per cell = latent job, certainty (softmax p), claimant, decoded map entry.
// Diagonal always 100 % (the agent knows what it will do); after the rounds a "<-l" badge when teammate l decided it.
const V42_COL = ['#38bdf8', '#ec4899', '#84cc16', '#facc15', '#a78bfa', '#fb923c', '#2dd4bf', '#f472b6'];
const SLOT_TXT = ['home', 'red', 'green', 'blue', 'red', 'green', 'blue', 'invader'];
const SLOT_COL = ['#111111', '#ef4444', '#22c55e', '#3b82f6', '#ef4444', '#22c55e', '#3b82f6', '#000000'];
function v42Col(k) { return V42_COL[k % V42_COL.length]; }
function v42Panels() { const v = $('v42round').value; return v === 'both' ? [0, 1] : [+v]; }
function v42Geom(N, nP) { const cv = $('letters'); return Math.min((cv.width - LM.left - LM.pad - (nP - 1) * 30) / (N * nP), (cv.height - LM.top - LM.pad) / N); }
function drawLettersV42() {
  const cv = $('letters'), ctx = cv.getContext('2d'), t = +$('t').value, N = DATA.alive[t].length, alive = DATA.alive[t];
  const P = v42Panels(), c = v42Geom(N, P.length);
  ctx.clearRect(0, 0, cv.width, cv.height); ctx.textBaseline = 'middle';
  P.forEach((r, q) => {
    const x0 = LM.left + q * (c * N + 30);
    ctx.textAlign = 'center'; ctx.font = '12px sans-serif'; ctx.fillStyle = '#d6b89a';
    ctx.fillText(r === 0 ? 'round 0 (own proposals)' : `after the rounds (${DATA.rounds[t]} used)`, x0 + c * N / 2, 10);
    for (let j = 0; j < N; j++) { ctx.fillStyle = alive[j] ? '#fff7ed' : '#6b5a4a'; ctx.fillText(String(j), x0 + c * (j + 0.5), LM.top - 12); }
    for (let i = 0; i < N; i++) {
      if (q === 0) { ctx.textAlign = 'right'; ctx.fillStyle = alive[i] ? '#fff7ed' : '#6b5a4a'; ctx.fillText('row of ' + i, LM.left - 8, LM.top + c * (i + 0.5)); ctx.textAlign = 'center'; }
      for (let j = 0; j < N; j++) {
        const x = x0 + c * j, y = LM.top + c * i, k = DATA.B_job[t][r][i][j];
        ctx.fillStyle = '#3c322a'; ctx.fillRect(x + 1, y + 1, c - 2, c - 2);
        if (k < 0 || !alive[i] || !alive[j]) continue;
        const p = i === j ? 1 : DATA.B_cert[t][r][i][j], rgb = temperature(0, p, v42Col(k)), ink = inkOf(rgb);
        ctx.fillStyle = `rgb(${rgb.join(',')})`; ctx.fillRect(x + 1, y + 1, c - 2, c - 2);
        ctx.fillStyle = ink; ctx.font = `bold ${Math.round(c * 0.4)}px sans-serif`; ctx.fillText(String(k), x + c / 2, y + c * 0.42);
        ctx.font = `${Math.max(9, Math.round(c * 0.19))}px sans-serif`;
        ctx.fillText(i === j ? '100%' : p.toFixed(2), x + c / 2, y + c * 0.78);
        const sl = DATA.B_slot[t][r][i][j];
        if (sl >= 0) { ctx.fillStyle = SLOT_COL[sl]; ctx.fillRect(x + c - 11, y + 4, 7, 7); ctx.strokeStyle = '#9ca3af'; ctx.lineWidth = 1; ctx.strokeRect(x + c - 11, y + 4, 7, 7); }
        if (i === j) {
          ctx.strokeStyle = '#f97316'; ctx.lineWidth = 2; ctx.strokeRect(x + 2, y + 2, c - 4, c - 4);
          const src = DATA.B_src[t][r][i][j];
          if (r === 1 && src >= 0 && src !== i) { ctx.fillStyle = ink; ctx.font = `bold ${Math.max(9, Math.round(c * 0.2))}px sans-serif`; ctx.fillText('←' + src, x + c * 0.25, y + c * 0.2); }
        }
        ctx.font = '12px sans-serif';
      }
    }
  });
}
function cellInfoV42(e) {
  const cv = $('letters'), r0 = cv.getBoundingClientRect(), sx = cv.width / r0.width, sy = cv.height / r0.height;
  const t = +$('t').value, N = DATA.alive[t].length, P = v42Panels(), c = v42Geom(N, P.length);
  const px = (e.clientX - r0.left) * sx - LM.left, q = Math.floor(px / (c * N + 30)), j = Math.floor((px - q * (c * N + 30)) / c);
  const i = Math.floor(((e.clientY - r0.top) * sy - LM.top) / c), r = P[q];
  if (r === undefined || i < 0 || j < 0 || i >= N || j >= N) { $('cell-info').textContent = ''; return; }
  const k = DATA.B_job[t][r][i][j];
  if (k < 0 || !DATA.alive[t][i] || !DATA.alive[t][j]) { $('cell-info').textContent = `agent ${i} holds no claim about agent ${j} (not heard, or absent)`; return; }
  const sl = DATA.B_slot[t][r][i][j], src = DATA.B_src[t][r][i][j], ent = sl >= 0 ? ` (→ ${SLOT_TXT[sl]}, entry ${sl})` : '';
  const who = src === i ? 'its own claim' : `agent ${src}'s claim`;
  $('cell-info').innerHTML = i === j
    ? `agent ${i} will do job <b style="color:${v42Col(k)}">${k}</b>${ent} — decided by ${who}; weight of that claim p = ${DATA.own_soft[t][r][i].toFixed(2)} (shown as 100 %: the agent knows what it will do)`
    : `agent ${i}: agent ${j} does job <b style="color:${v42Col(k)}">${k}</b>${ent} with p = ${DATA.B_cert[t][r][i][j].toFixed(2)}, from ${who}`;
}
function drawLetters() {
  if (DATA.B_job) { drawLettersV42(); return; }
  const cv = $('letters'), ctx = cv.getContext('2d'), t = +$('t').value, P = DATA.P_own[t], N = P.length, alive = DATA.alive[t];
  const c = letterGeom(N);
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.font = '12px sans-serif';
  ctx.fillStyle = '#d6b89a'; ctx.fillText('agent j →', LM.left + c * N / 2, 10);
  for (let j = 0; j < N; j++) { ctx.fillStyle = alive[j] ? '#fff7ed' : '#6b5a4a'; ctx.fillText(String(j), LM.left + c * (j + 0.5), LM.top - 12); }
  for (let i = 0; i < N; i++) {
    ctx.textAlign = 'right'; ctx.fillStyle = alive[i] ? '#fff7ed' : '#6b5a4a';
    ctx.fillText('copy of ' + i, LM.left - 8, LM.top + c * (i + 0.5)); ctx.textAlign = 'center';
    for (let j = 0; j < N; j++) {
      const x = LM.left + c * j, y = LM.top + c * i, row = alive[i] && alive[j] && P[i] && P[i][j] && P[i][j][0] !== null ? P[i][j] : null;
      ctx.fillStyle = '#241810'; ctx.fillRect(x + 1, y + 1, c - 2, c - 2);
      if (row && jobPlan()) {          // v4: letter, its probability underneath, colour = role temperature
        const k = argmax(row), rgb = temperature(k, row[k]), ink = inkOf(rgb);
        ctx.fillStyle = `rgb(${rgb.join(',')})`; ctx.fillRect(x + 1, y + 1, c - 2, c - 2);
        if (letterOf(k) === 'S') { ctx.strokeStyle = '#9ca3af'; ctx.lineWidth = 1; ctx.strokeRect(x + 1.5, y + 1.5, c - 3, c - 3); }
        ctx.fillStyle = ink; ctx.font = `bold ${Math.round(c * 0.42)}px sans-serif`;
        ctx.fillText(letterOf(k), x + c / 2, y + c * 0.42);
        ctx.font = `${Math.max(9, Math.round(c * 0.2))}px sans-serif`;
        ctx.fillText(row[k].toFixed(2), x + c / 2, y + c * 0.76); ctx.font = '12px sans-serif';
      } else if (row) {
        const k = argmax(row);
        ctx.fillStyle = hexA(colOf(k), 0.15 + 0.35 * row[k]); ctx.fillRect(x + 1, y + 1, c - 2, c - 2);
        ctx.fillStyle = colOf(k); ctx.font = `bold ${Math.round(c * 0.5)}px sans-serif`;
        ctx.fillText(letterOf(k), x + c / 2, y + c / 2 + 1); ctx.font = '12px sans-serif';
      }
      if (i === j) { ctx.strokeStyle = '#f97316'; ctx.lineWidth = 2; ctx.strokeRect(x + 2, y + 2, c - 4, c - 4); }
    }
  }
}
function cellInfo(e) {
  if (!DATA) return;
  if (DATA.B_job) { cellInfoV42(e); return; }
  const cv = $('letters'), r = cv.getBoundingClientRect(), sx = cv.width / r.width, sy = cv.height / r.height;
  const t = +$('t').value, P = DATA.P_own[t], N = P.length, c = letterGeom(N), alive = DATA.alive[t];
  const j = Math.floor(((e.clientX - r.left) * sx - LM.left) / c), i = Math.floor(((e.clientY - r.top) * sy - LM.top) / c);
  if (i < 0 || j < 0 || i >= N || j >= N) { $('cell-info').textContent = ''; return; }
  const row = alive[i] && alive[j] && P[i] && P[i][j] && P[i][j][0] !== null ? P[i][j] : null;
  $('cell-info').innerHTML = row ? `agent ${i} believes agent ${j} plays: ` +
    row.map((v, k) => `<span style="color:${colOf(k)}">${letterOf(k)}</span> ${(100 * v).toFixed(0)}%`).join(' · ')
    : `agent ${i}'s copy has no row for agent ${j} (not heard, or absent)`;
}
const LM_COL = { 0: '#111111', 1: '#ef4444', 2: '#22c55e', 3: '#3b82f6', 4: '#000000' };
function ownRole(t, j) { if (DATA.B_job) { const k = DATA.B_job[t][1][j][j]; return DATA.alive[t][j] && k >= 0 ? k : -1; }
  const row = DATA.P_own[t][j] ? DATA.P_own[t][j][j] : null;
  return DATA.alive[t][j] && row && row[0] !== null ? argmax(row) : -1; }
function drawAnim() {
  const cv = $('anim'), ctx = cv.getContext('2d'), A = DATA.anim, W = cv.width, bar = 26, S = W;
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!A) { ctx.fillStyle = '#d6b89a'; ctx.font = '13px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText('No scene stored in this recording (made before the animation existed).', 10, 40);
    ctx.fillText('Re-record it: python3 -B -m dycon.strategy --run results/<TAG>/dycon/seed<N> --rerecord', 10, 62); return; }
  const t = +$('t').value, N = DATA.alive[0].length, sc = S / 2;
  const px = p => [(p[0] + 1) / 2 * S, (1 - p[1]) / 2 * S + bar];
  ctx.fillStyle = '#1a120b'; ctx.fillRect(0, 0, W, bar);
  ctx.fillStyle = '#999999'; ctx.fillRect(0, bar, S, S);
  ctx.fillStyle = '#fff7ed'; ctx.font = '13px sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  ctx.fillText(`t = ${t}   agents = ${DATA.alive[t].reduce((a, b) => a + b, 0)}   return = ${A.ret[t].toFixed(1)}`, 8, bar / 2);
  if (A.heading) { const r = A.fov_range * sc, half = A.fov_rad / 2;
    for (let j = 0; j < N; j++) { if (!DATA.alive[t][j]) continue; const [x, y] = px(A.agent_pos[t][j]), th = A.heading[t][j];
      ctx.beginPath(); ctx.moveTo(x, y); ctx.arc(x, y, r, -th - half, -th + half); ctx.closePath();
      ctx.fillStyle = 'rgba(255,255,255,0.18)'; ctx.fill(); ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.lineWidth = 1; ctx.stroke(); } }
  for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { const a = A.links[t][i][j], b = A.links[t][j][i];
    if (a || b) { const [x1, y1] = px(A.agent_pos[t][i]), [x2, y2] = px(A.agent_pos[t][j]);
      ctx.strokeStyle = 'rgba(255,221,120,0.85)'; ctx.lineWidth = a && b ? 3 : 1; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); } }
  A.lm_pos[t].forEach((p, k) => { if (!A.lm_alive[t][k]) return; const [x, y] = px(p), typ = A.lm_type[t][k];
    let r = Math.max(3, A.lm_size[k] * sc); ctx.fillStyle = LM_COL[typ] || '#555';
    if (typ === 4) { r *= 1.6; ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); ctx.fill(); }
    else { ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill(); ctx.strokeStyle = '#141414'; ctx.lineWidth = 2; ctx.stroke(); } });
  DATA.events.forEach(([step, slot, sign]) => { const age = t - step; if (age < 0 || age >= 8) return; const f = age / 8;
    const p = A.agent_pos[sign > 0 ? t : Math.max(0, step - 1)][slot], [x, y] = px(p);
    ctx.strokeStyle = sign > 0 ? `rgba(74,222,128,${1 - 0.6 * f})` : `rgba(248,113,113,${1 - 0.6 * f})`; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(x, y, sign > 0 ? 10 + 22 * f : 32 - 22 * f, 0, 2 * Math.PI); ctx.stroke(); });
  for (let j = 0; j < N; j++) { if (!DATA.alive[t][j]) continue; const [x, y] = px(A.agent_pos[t][j]), k = ownRole(t, j);
    ctx.fillStyle = k >= 0 ? colOf(k) : '#f97316'; ctx.beginPath(); ctx.arc(x, y, 9, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = '#141414'; ctx.lineWidth = 2; ctx.stroke();
    if (A.hold[t][j] > 0) { ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(x, y, 3, 0, 2 * Math.PI); ctx.fill(); }
    ctx.fillStyle = '#141414'; ctx.font = 'bold 12px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText(j + (k >= 0 ? ' ' + letterOf(k) : ''), x + 11, y - 11); }
}
function drawStep() {
  if (!DATA) return;
  const t = +$('t').value, alive = DATA.alive[t];
  drawAnim();
  $('t-label').textContent = t; $('t-now').textContent = t;
  $('d-now').textContent = DATA.D[t] === null ? 'n/a' : DATA.D[t].toFixed(4);
  $('active-now').textContent = alive.map((a, k) => a ? k : null).filter(x => x !== null).join(', ');
  drawLetters();
  if (chart) { chart.options.plugins.cursor.t = t; chart.update('none'); }
  drawStrip();
}
const cursorPlugin = { id: 'cursor', afterDraw(c, args, opts) {
  const x = c.scales.x.getPixelForValue(opts.t || 0), ctx = c.ctx;
  ctx.save(); ctx.strokeStyle = '#fff7ed'; ctx.lineWidth = 1.5; ctx.beginPath();
  ctx.moveTo(x, c.chartArea.top); ctx.lineTo(x, c.chartArea.bottom); ctx.stroke();
  (DATA ? DATA.events : []).forEach(e => { const ex = c.scales.x.getPixelForValue(e[0]);
    ctx.strokeStyle = e[2] > 0 ? '#84cc16' : '#f87171'; ctx.setLineDash([4, 3]); ctx.beginPath();
    ctx.moveTo(ex, c.chartArea.top); ctx.lineTo(ex, c.chartArea.bottom); ctx.stroke(); ctx.setLineDash([]); });
  ctx.restore(); } };
function drawChart() {
  const pts = DATA.D.map((v, t) => ({x: t, y: v}));
  if (chart) chart.destroy();
  chart = new Chart($('d-chart'), { type: 'line', data: { datasets: [{ data: pts, borderColor: '#f97316', pointRadius: 0, borderWidth: 2, spanGaps: false }] },
    options: { animation: false, maintainAspectRatio: false, parsing: false,
      scales: { x: { type: 'linear', min: 0, max: DATA.D.length - 1, ticks: { color: '#d6b89a' }, grid: { color: '#3a2818' }, title: { display: true, text: 'step', color: '#d6b89a' } },
                y: { beginAtZero: true, ticks: { color: '#d6b89a' }, grid: { color: '#3a2818' } } },
      plugins: { legend: { display: false }, cursor: { t: +$('t').value } },
      onClick: (e, els, c) => { const x = c.scales.x.getValueForPixel(e.x); if (x >= 0) { $('t').value = Math.round(x); $('tmode').value = 'manual'; stopPlay(); drawStep(); } } },
    plugins: [cursorPlugin] });
}
function drawStrip() {
  if (!DATA) return;
  const cv = $('strip'), ctx = cv.getContext('2d'), T = DATA.D.length, N = DATA.alive[0].length;
  cv.height = 24 * (N + 1) + 30;
  const left = 70, w = (cv.width - left - 10) / T, h = 22;
  ctx.clearRect(0, 0, cv.width, cv.height); ctx.font = '12px sans-serif'; ctx.textBaseline = 'middle';
  for (let j = 0; j < N; j++) {
    ctx.fillStyle = '#fff7ed'; ctx.textAlign = 'right'; ctx.fillText('agent ' + j, left - 8, 10 + j * 24 + h / 2);
    for (let t = 0; t < T; t++) {
      const row = DATA.P_own[t][j] ? DATA.P_own[t][j][j] : null;
      if (!DATA.alive[t][j] || !row || row[0] === null) { ctx.fillStyle = '#120c07'; }
      else if (jobPlan()) { const k = argmax(row); ctx.fillStyle = `rgb(${temperature(k, row[k]).join(',')})`; }   // v4
      else { const k = argmax(row); ctx.fillStyle = hexA(colOf(k), 0.25 + 0.75 * row[k]); }
      ctx.fillRect(left + t * w, 10 + j * 24, Math.ceil(w), h);
    }
  }
  // Team role mix: stacked shares of the active agents' own roles.
  ctx.fillStyle = '#fff7ed'; ctx.textAlign = 'right'; ctx.fillText('team', left - 8, 10 + N * 24 + h / 2);
  const m = DATA.role_names.length;
  for (let t = 0; t < T; t++) {
    const cnt = new Array(m).fill(0); let n = 0;
    for (let j = 0; j < N; j++) { const row = DATA.P_own[t][j] ? DATA.P_own[t][j][j] : null;
      if (DATA.alive[t][j] && row && row[0] !== null) { cnt[argmax(row)]++; n++; } }
    let y = 10 + N * 24;
    if (!n) { ctx.fillStyle = '#120c07'; ctx.fillRect(left + t * w, y, Math.ceil(w), h); continue; }
    cnt.forEach((c, k) => { const hh = h * c / n; ctx.fillStyle = colOf(k); ctx.fillRect(left + t * w, y, Math.ceil(w), hh); y += hh; });
  }
  DATA.events.forEach(e => { const x = left + e[0] * w; ctx.fillStyle = e[2] > 0 ? '#84cc16' : '#f87171'; ctx.textAlign = 'center';
    ctx.fillText(e[2] > 0 ? '▲' : '▼', x, 10 + e[1] * 24 + h / 2); });
  const x = left + (+$('t').value + 0.5) * w; ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, 10 + (N + 1) * 24); ctx.stroke();
  ctx.fillStyle = '#d6b89a'; ctx.textAlign = 'left'; ctx.fillText('t = 0', left, 18 + (N + 1) * 24);
  ctx.textAlign = 'right'; ctx.fillText('t = ' + (T - 1), cv.width - 10, 18 + (N + 1) * 24);
}
function stopPlay() { if (timer) { clearInterval(timer); timer = null; } $('play').innerHTML = '&#9654; Play'; }
function startPlay() {
  stopPlay(); $('play').innerHTML = '&#10074;&#10074; Pause';
  timer = setInterval(() => { const t = $('t'); t.value = (+t.value + 1) % (+t.max + 1); drawStep(); }, +$('speed').value);
}
function togglePlay() {
  if (timer) { stopPlay(); return; }
  $('tmode').value = 'auto'; startPlay();          // playing = Auto: the matrix follows the animation
}
$('run').onchange = () => setRun(true);
$('ck').oninput = loadCheckpoint;
$('t').oninput = () => { $('tmode').value = 'manual'; stopPlay(); drawStep(); };   // manual step pauses Auto
$('tmode').onchange = () => { if ($('tmode').value === 'auto') startPlay(); else stopPlay(); };
$('export').onclick = () => {
  const s = steps(); if (!s.length) return; const step = s[+$('ck').value];
  $('export-info').textContent = 'writing GIF of step ' + step.toLocaleString() + ' ...';
  fetch(`/api/strategy_gif?run=${encodeURIComponent($('run').value)}&step=${step}`).then(async r => {
    if (!r.ok) { $('export-info').textContent = 'export failed: ' + (await r.text()).replace(/<[^>]+>/g, ' ').trim().slice(0, 160); return; }
    const blob = await r.blob(), a = document.createElement('a');
    const name = (r.headers.get('Content-Disposition') || '').split('filename=')[1] || 'strategy.gif';
    a.href = URL.createObjectURL(blob); a.download = name.replace(/"/g, ''); a.click();
    $('export-info').textContent = 'saved ' + name.replace(/"/g, '') + ' (also in results/<TAG>/dashboard/)'; });
};
$('letters').onmousemove = cellInfo;
$('v42round').onchange = () => drawStep();
$('letters').onmouseleave = () => { $('cell-info').textContent = ''; };
$('play').onclick = togglePlay;
$('speed').onchange = () => { if (timer) { togglePlay(); togglePlay(); } };
$('strip').onclick = e => { const r = $('strip').getBoundingClientRect(), sx = $('strip').width / r.width;
  const T = DATA.D.length, t = Math.floor(((e.clientX - r.left) * sx - 70) / ((($('strip').width - 80)) / T));
  if (t >= 0 && t < T) { $('t').value = t; $('tmode').value = 'manual'; stopPlay(); drawStep(); } };
loadIndex(); setInterval(loadIndex, 15000);
</script>
</body>
</html>
"""



# -----------------------------------------------------------------------------
# /train_only: every --train-only launch, one stacked reward chart each (same orange theme)
# -----------------------------------------------------------------------------
TRAIN_ONLY_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DyCon Train-only Runs</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    :root { --bg: #1a120b; --card-bg: #2a1d12; --card-border: #4a3220; --text: #fff7ed; --text-muted: #d6b89a;
            --accent: #f97316; --accent-hover: #ea580c; --accent-soft: rgba(249,115,22,0.18);
            --success: #84cc16; --warn: #facc15; --danger: #f87171; }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
           background: var(--bg); color: var(--text); line-height: 1.5; padding: 24px; }
    .header { display: flex; justify-content: space-between; align-items: center; padding-bottom: 16px;
              border-bottom: 2px solid var(--accent); margin-bottom: 20px; flex-wrap: wrap; gap: 12px; }
    h1 { font-size: 24px; font-weight: 700; color: var(--accent); }
    .muted { color: var(--text-muted); font-size: 13px; }
    .btn { background: var(--accent); color: #1a120b; border: none; padding: 6px 14px; border-radius: 6px; font-size: 13px;
           font-weight: 700; cursor: pointer; text-decoration: none; }
    .btn:hover { background: var(--accent-hover); }
    .card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; padding: 18px 20px;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3); margin-bottom: 20px; }
    .card-title { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }
    .card-title h2 { font-size: 18px; font-weight: 700; }
    .state { padding: 2px 8px; border-radius: 9999px; font-size: 11px; font-weight: 700; text-transform: uppercase; }
    .state.running, .state.training, .state.starting { background: var(--accent-soft); color: var(--accent); }
    .state.completed, .state.finished { background: rgba(132,204,22,0.18); color: var(--success); }
    .state.failed, .state.stopped, .state.crashed { background: rgba(248,113,113,0.18); color: var(--danger); }
    .state.stale { background: rgba(250,204,21,0.15); color: var(--warn); }
    .table-wrap { overflow-x: auto; margin: 6px 0 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 5px 8px; text-align: left; border-bottom: 1px solid var(--card-border); white-space: nowrap; }
    th { color: var(--text-muted); font-weight: 500; }
    .bar { width: 120px; height: 7px; background: #3b2a1b; border-radius: 4px; overflow: hidden; display: inline-block; vertical-align: middle; }
    .bar > div { height: 100%; background: linear-gradient(90deg, #fb923c, #f97316); }
    .chart-container { position: relative; height: 300px; width: 100%; }
    .empty { padding: 40px; text-align: center; color: var(--text-muted); }
    [hidden] { display: none !important; }
    @media (max-width: 600px) { body { padding: 16px; } }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Train-only runs</h1>
      <p class="muted">Every launch trained with <code>--train-only</code> (no Val, no GIFs): reward = mean return of the
        last 100 training episodes. Running launches first, then the newest. Refreshed every 5 s.</p>
    </div>
    <a class="btn" href="/">&larr; Dashboard</a>
  </div>
  <div id="empty" class="card empty" hidden>No train-only launch yet. Start one with
    <code>bash scripts/dycon_train.sh --tag TAG --train-only</code>.</div>
  <div id="cards"></div>
  <script>
    const PALETTE = ['#f97316', '#38bdf8', '#a3e635', '#f472b6', '#facc15', '#c084fc', '#2dd4bf', '#fb7185'];
    const charts = {};
    const esc = s => String(s === null || s === undefined ? '' : s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
    const fmtNum = (v, d) => (v === null || v === undefined) ? '-' : Number(v).toFixed(d);
    const fmtInt = v => (v === null || v === undefined) ? '-' : Number(v).toLocaleString();
    function fmtDur(s) {
      if (s === null || s === undefined) return '-';
      s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
      return h ? `${h}h${String(m).padStart(2, '0')}m` : `${m}m${String(s % 60).padStart(2, '0')}s`;
    }
    const cardId = tag => 'L_' + tag.replace(/[^A-Za-z0-9_-]/g, '_');
    function options() {
      return { responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
        interaction: { mode: 'nearest', intersect: false },
        scales: {
          x: { type: 'linear', title: { display: true, text: 'Environment steps', color: '#d6b89a' },
               grid: { color: 'rgba(249,115,22,0.08)' }, ticks: { color: '#d6b89a' } },
          y: { title: { display: true, text: 'reward (mean of last 100 episodes)', color: '#d6b89a' },
               grid: { color: 'rgba(249,115,22,0.08)' }, ticks: { color: '#d6b89a' } } },
        plugins: { legend: { labels: { color: '#fff7ed' } } } };
    }
    function ensureCard(L) {
      const id = cardId(L.tag);
      let card = document.getElementById(id);
      if (!card) {
        card = document.createElement('div');
        card.className = 'card'; card.id = id;
        card.innerHTML = `<div class="card-title"><h2></h2><span class="meta muted"></span></div>
          <div class="table-wrap"><table><thead><tr><th>Run</th><th>State</th><th>Progress</th><th>Steps</th>
          <th>Reward</th><th>Speed</th><th>ETA</th><th>Elapsed</th></tr></thead><tbody></tbody></table></div>
          <div class="chart-container"><canvas></canvas></div>`;
        if (window.Chart) {
          charts[L.tag] = new Chart(card.querySelector('canvas'), { type: 'line', data: { datasets: [] }, options: options() });
        }
      }
      return card;
    }
    function fill(card, L) {
      card.querySelector('h2').innerHTML = `${esc(L.tag)} <span class="state ${esc(L.status || '')}">${esc(L.status || '?')}</span>`;
      card.querySelector('.meta').textContent = [L.methods.join(', '), L.sensing.join(', '),
        L.created ? 'started ' + L.created.replace('T', ' ') : ''].filter(Boolean).join(' · ');
      card.querySelector('tbody').innerHTML = L.runs.map(r => {
        const pct = Math.round(1000 * (r.progress || 0)) / 10;
        const st = r.state === 'running' ? (r.phase || 'running') : r.state;
        return `<tr><td><strong>${esc(r.id)}</strong></td><td><span class="state ${esc(st)}">${esc(st)}</span></td>
          <td><span class="bar"><div style="width:${pct}%"></div></span> ${pct}%</td>
          <td>${fmtInt(r.steps)} / ${fmtInt(r.total_steps)}</td><td>${fmtNum(r.reward, 2)}</td>
          <td>${r.speed ? Math.round(r.speed) + ' st/s' : '-'}</td><td>${fmtDur(r.eta_s)}</td><td>${fmtDur(r.elapsed_s)}</td></tr>`;
      }).join('') || '<tr><td colspan="8" class="muted">No runs yet.</td></tr>';
      const chart = charts[L.tag];
      if (chart) {
        chart.data.datasets = L.series.map((s, k) => ({ label: s.label, data: s.points.map(p => ({ x: p[0], y: p[1] })),
          borderColor: PALETTE[k % PALETTE.length], backgroundColor: 'transparent', borderWidth: 2,
          pointRadius: s.points.length > 40 ? 0 : 2 }));
        chart.update();
      }
    }
    async function refresh() {
      let data;
      try { data = await (await fetch('/api/train_only')).json(); } catch (err) { return; }
      const box = document.getElementById('cards');
      document.getElementById('empty').hidden = data.launches.length > 0;
      const keep = new Set();
      data.launches.forEach(L => {
        const card = ensureCard(L);
        fill(card, L);
        box.appendChild(card);                 // (re)appended in the server's order: stacked
        keep.add(card.id);
      });
      [...box.children].forEach(c => { if (!keep.has(c.id)) c.remove(); });
    }
    refresh(); setInterval(refresh, 5000);
  </script>
</body>
</html>
"""


if __name__ == '__main__':
    raise SystemExit(main())
