"""Draw what ONE agent perceives at one step: the whole map faded, its sensing area, and only its inputs highlighted.

Usage (inside the container, from the project root)::

    python3 -B -m dycon.render_perception --set val35 --scenario 0 --step 40 --agent 0 [--agent 2] \\
        [--checkpoint results/TAG/dycon/seed1001/best_val] [--obs_mode A|B] [--output out.png]

The stored scenario is replayed up to ``--step`` with greedy actions of
``--checkpoint`` (or, without a checkpoint, seeded random actions), then one
panel per ``--agent`` is drawn:

* everything in the world, faded (what the agent does NOT get);
* mode A: the observation radius rho_o around the agent; mode B: the FOV cone;
* at full strength, ONLY the entities in the agent's input:
  - mode A: the entities whose bit is set in its own mask ``m[i]``
    (``copa/environment/mpe84.py`` ``fill_observability_mask``);
  - mode B: the entities with a live track in ``ob_mask[i]``
    (``dycon/env/sensing.py``), with the track age printed, plus a cross at
    the position stored in the track as seen from the agent's current pose
    (stale tracks point where the entity *was*).

See ``docs/agent_perception.md`` for the full description.
"""
import argparse
from pathlib import Path

import numpy as np

from dycon import paths

PANEL = 520
FADE = (205, 205, 205)        # background
GHOST_ALPHA = 70              # alpha of entities the agent does not perceive
COLOURS = {0: (0, 0, 0), 1: (230, 40, 40), 2: (40, 190, 60), 3: (50, 90, 235), 4: (0, 0, 0)}
AGENT = (249, 115, 22)


def replay(cfg, scenario, step, checkpoint=None, seed=0):
    """Run ``scenario`` for ``step`` steps; return ``(env, obs)`` at that step."""
    import torch
    from dycon.env.dynamic_env import DynamicResourceEnv
    from dycon.env.vec_env import stack
    env = DynamicResourceEnv(cfg)
    obs = env.reset(scenario)
    method = None
    if checkpoint is not None:
        from dycon.methods import build, dims_from_obs
        method = build(cfg, dims_from_obs(stack([obs]), cfg), train=False)
        method.load_for_eval(checkpoint)
        method.policy.reset(stack([obs]))
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for _ in range(step):
            if method is None:
                a = rng.integers(0, 5, env.n) * obs['alive'].astype(np.int64)
            elif method.dycon:
                a = method.policy.act(stack([obs]), 0.0, cfg.consensus.T_r_end)[0][0]
            else:
                a = method.policy.act(stack([obs]), 0.0, evaluate=True)[0][0]
            obs, _, _, _ = env.step(a)
    return env, obs


def perceived(env, obs, i, mode):
    """Entities in agent i's input: ``(agents [N] bool, landmarks [L] bool, age [N+L] or None)``."""
    N = env.n
    if mode == 'A':
        row = np.asarray(obs['m'][i]) > 0
        return row[:N], row[N:], None
    row = np.asarray(obs['ob_mask'][i]) > 0
    age = np.asarray(obs['ob_tok'][i][:, -1])
    return row[:N], row[N:], age


def draw_panel(env, obs, i, mode, title):
    """One PIL panel for agent ``i``."""
    from PIL import Image, ImageDraw
    world = env.world
    img = Image.new('RGB', (PANEL, PANEL + 30), FADE)   # RGB canvas: translucent shapes blend
    draw = ImageDraw.Draw(img, 'RGBA')
    s = PANEL / 2.0

    def px(p):
        return int((p[0] + 1) / 2 * PANEL), int((1 - p[1]) / 2 * PANEL) + 30

    agents_in, lms_in, age = perceived(env, obs, i, mode)
    me = world.agents[i]
    cx, cy = px(me.state.p_pos)
    rho = world.observable_range if mode == 'A' else env.sensing.range     # mode B: cone length
    if mode == 'A' and not np.isfinite(rho):          # --obs-radius inf: the whole arena is visible
        draw.rectangle([0, 30, PANEL, PANEL + 30], fill=(255, 237, 213, 255))
    elif mode == 'A':
        r = int(rho * s)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 237, 213, 255), outline=AGENT + (255,), width=2)
    else:
        th = float(env.sensing.heading[i])
        half = env.sensing.fov / 2
        r = int(rho * s)
        # PIL angles are clockwise from +x in image coordinates (y down): negate the world angle.
        start, end = np.degrees(-(th + half)), np.degrees(-(th - half))
        draw.pieslice([cx - r, cy - r, cx + r, cy + r], start, end, fill=(255, 237, 213, 255),
                      outline=AGENT + (255,), width=2)
    for k, lm in enumerate(world.landmarks):
        if not lm.alive:
            continue
        x, y = px(lm.state.p_pos)
        rr = max(4, int(lm.size * s))
        alpha = 255 if lms_in[k] else GHOST_ALPHA
        col = COLOURS[int(lm.type)] + (alpha,)
        if int(lm.type) == 4:
            rr = int(rr * 1.6)
            draw.polygon([(x, y - rr), (x + rr, y), (x, y + rr), (x - rr, y)], fill=col)
        else:
            draw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col)
        if lms_in[k] and age is not None:
            draw.text((x + rr + 2, y - 6), 'age %d' % age[env.n + k], fill=(20, 20, 20, 255))
    for j, a in enumerate(world.agents):
        if not a.alive:
            continue
        x, y = px(a.state.p_pos)
        rr = max(4, int(a.size * s))
        seen = agents_in[j] or j == i
        draw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=AGENT + (255 if seen else GHOST_ALPHA,),
                     outline=(30, 30, 30, 255 if seen else GHOST_ALPHA), width=3 if j == i else 1)
        draw.text((x + rr + 2, y - rr - 10), ('%d (self)' % j) if j == i else str(j),
                  fill=(20, 20, 20, 255 if seen else 110))
        if j != i and agents_in[j] and age is not None:
            draw.text((x + rr + 2, y + 2), 'age %d' % age[j], fill=(20, 20, 20, 255))
    if mode == 'B':
        # Where the stored tracks place each entity, as seen from the agent's current pose.
        th = float(env.sensing.heading[i])
        c, sn = np.cos(th), np.sin(th)
        tok, mask = np.asarray(obs['ob_tok'][i]), np.asarray(obs['ob_mask'][i]) > 0
        for k in np.where(mask)[0]:
            ego = tok[k, :2]
            world_rel = np.array([c * ego[0] - sn * ego[1], sn * ego[0] + c * ego[1]])
            x, y = px(me.state.p_pos + world_rel)
            draw.line([x - 5, y - 5, x + 5, y + 5], fill=(20, 20, 20, 255), width=2)
            draw.line([x - 5, y + 5, x + 5, y - 5], fill=(20, 20, 20, 255), width=2)
    draw.rectangle([0, 0, PANEL, 28], fill=(26, 18, 11, 255))
    n_in = int(agents_in.sum() - (1 if agents_in[i] else 0) + lms_in.sum())
    draw.text((8, 8), '%s | agent %d sees %d entities (mode %s)' % (title, i, n_in, mode), fill=(253, 186, 116, 255))
    return img.convert('RGB')


def main(argv=None):
    """CLI entry point (see module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--set', default='val35', help='stored scenario set (default val35 = training range)')
    parser.add_argument('--scenario', type=int, default=0, help='scenario index in the set')
    parser.add_argument('--step', type=int, default=30, help='environment step to draw')
    parser.add_argument('--agent', type=int, action='append', required=True, help='agent id (repeat for side by side)')
    parser.add_argument('--checkpoint', type=Path, help='policy that drives the replay (default: random actions)')
    parser.add_argument('--obs_mode', choices=['A', 'B'], help='default: the checkpoint mode, else A')
    parser.add_argument('--seed', type=int, default=0, help='seed of the random actions (no checkpoint)')
    parser.add_argument('--output', type=Path, default=Path('perception.png'))
    args = parser.parse_args(argv)
    paths.setup()
    from PIL import Image
    from dycon.config import load, load_run_config
    from dycon.env.scenario import load_set
    cfg = load_run_config(args.checkpoint / 'effective_config.yaml') if args.checkpoint else load()
    cfg.device = 'cpu'
    if args.obs_mode:
        if args.checkpoint and args.obs_mode != cfg.obs.mode:
            raise SystemExit('the checkpoint was trained in mode %s; drop --obs_mode or use another checkpoint'
                             % cfg.obs.mode)
        cfg.obs.mode = args.obs_mode
    sets = load_set(args.set)
    if not 0 <= args.scenario < len(sets):
        raise SystemExit('scenario %d not in %s (size %d)' % (args.scenario, args.set, len(sets)))
    sc = sets[args.scenario]
    cfg.env.n_slots = max(int(cfg.env.n_slots), len(sc['chars']))
    if not 0 <= args.step <= cfg.env.max_steps:
        raise SystemExit('--step must be in [0, %d]' % cfg.env.max_steps)
    env, obs = replay(cfg, sc, args.step, args.checkpoint, args.seed)
    panels = []
    for i in args.agent:
        if not (0 <= i < env.n and env.world.agents[i].alive):
            raise SystemExit('agent %d is not active at step %d' % (i, args.step))
        panels.append(draw_panel(env, obs, i, cfg.obs.mode, '%s #%d  t=%d' % (args.set, args.scenario, args.step)))
    out = Image.new('RGB', (PANEL * len(panels) + 10 * (len(panels) - 1), panels[0].size[1]), (255, 255, 255))
    for k, p in enumerate(panels):
        out.paste(p, (k * (PANEL + 10), 0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.output)
    print('wrote', args.output, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
