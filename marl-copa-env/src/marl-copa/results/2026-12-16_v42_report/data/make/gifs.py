"""Policy GIFs of the v4.2 report (user, 2026-12-16).

Inside the container, from /root/marl-copa:

    PYTHONPATH=. python3 -B r_evals/v42_report_20261216/make/gifs.py policy  NAME CHECKPOINT      # plain policy GIF
    PYTHONPATH=. python3 -B r_evals/v42_report_20261216/make/gifs.py targets NAME CHECKPOINT N    # + target lines

Every GIF is ONE greedy episode (epsilon 0) of test scenario S5 #0 (the final evaluation's GIF scene), drawn by
``dycon.dashboard.render_frame`` exactly as the dashboard. The baselines (COPA, A-QMIX) are drawn without radio links:
their agents do not talk to each other (``links=False``, the renderer's rule for every baseline).

``targets``: same drawing, plus a dashed line from each agent to the target its policy decoded at that step
(``aux['target']`` of ``dycon4.agent``: v4's deterministic decoding of the agreed job; colour = job: red / green /
blue harvest, black intercept, violet scout). ``N`` agents: S5 #0 with only its first N agents (same resources,
invader, channel and start ring), so the 5-, 3- and 1-agent GIFs show the same map.
"""
import copy
import sys
from pathlib import Path

import numpy as np

from dycon import paths

OUT = paths.ROOT / 'r_evals' / 'v42_report_20261216'
JOB_RGB = [(220, 30, 30), (20, 160, 40), (30, 60, 230), (0, 0, 0), (140, 60, 200)]   # R, G, B, intercept, scout
JOB_NAME = ['harvest red', 'harvest green', 'harvest blue', 'intercept', 'scout']


def scene(n=None):
    from dycon.env.scenario import load_set
    sc = copy.deepcopy(load_set('S5')[0])
    if n is not None and n < sc['start_n']:
        sc['start_n'] = n
        sc['init_pos'] = sc['init_pos'][:n]
        sc['chars'] = [row if k < n else [0.0] * len(row) for k, row in enumerate(sc['chars'])]
        sc['events'] = []
    return sc


def config(checkpoint, need):
    from dycon.evaluate import load_checkpoint_config
    cfg = load_checkpoint_config(checkpoint)
    cfg.device = 'cpu'
    cfg.env.n_slots = max(int(cfg.env.n_slots), int(need))
    return cfg


def dashed(draw, a, b, colour, width=2, dash=9, gap=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    if L < 1:
        return
    u = (b - a) / L
    s = 0.0
    while s < L:
        e = min(s + dash, L)
        draw.line([tuple(a + u * s), tuple(a + u * e)], fill=colour, width=width)
        s = e + gap
    r = 4
    draw.ellipse([b[0] - r, b[1] - r, b[0] + r, b[1] + r], outline=colour, width=2)


def legend_strip(img, text_rows):
    from PIL import Image, ImageDraw
    h = 18 * len(text_rows) + 8
    out = Image.new('RGB', (img.width, img.height + h), (24, 20, 16))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    y = img.height + 5
    for row in text_rows:
        x = 8
        for txt, col in row:
            if col is not None:
                dashed(d, (x, y + 6), (x + 26, y + 6), col)
                x += 34
            d.text((x, y), txt, fill=(235, 225, 210))
            x += 7 * len(txt) + 14
        y += 18
    return out


def rollout(checkpoint, n=None, with_targets=False):
    """(frames, return) of one greedy episode; dashboard drawing (+ target lines)."""
    import torch
    from PIL import ImageDraw
    from dycon.dashboard import FX_FRAMES, render_frame
    from dycon.env.dynamic_env import DynamicResourceEnv
    from dycon.env.vec_env import stack
    from dycon.methods import build, dims_from_obs
    from dycon.strategy import job_names
    sc = scene(n)
    cfg = config(checkpoint, len(sc['chars']))
    env = DynamicResourceEnv(cfg)
    obs1 = env.reset(sc)
    obs = stack([obs1])
    method = build(cfg, dims_from_obs(obs, cfg), train=False)
    method.load_for_eval(str(checkpoint))
    method.policy.reset(obs)
    cos_min = cfg.readout.cos_min
    labels = job_names(cfg) if method.dycon else None
    v42 = cfg.get('v42') or {}
    if method.dycon and labels is None and str(v42.get('jobs', '')) == 'explicit':   # v4.2: v4's 5 named jobs
        from dycon.strategy import V4_JOB_NAMES
        labels = list(V4_JOB_NAMES)
    links = bool(method.dycon)
    T = cfg.env.max_steps
    timeline = (sc['events'], T)
    W = 700

    def to_px(p):
        return (p[0] + 1.0) / 2.0 * W, (1.0 - p[1]) / 2.0 * W

    rows = [[('dashed line = target the agent decoded this step; colour = its job:', None)],
            [(nm, c) for nm, c in zip(JOB_NAME, JOB_RGB)]]
    frames = [render_frame(env, obs1, None, 0, 0.0, cos_min=cos_min, timeline=timeline, links=links)]
    if with_targets:
        frames[0] = legend_strip(frames[0], rows)
    total, fx = 0.0, []
    with torch.no_grad():
        for t in range(T):
            before = [a.state.p_pos.copy() for a in env.world.agents]
            head = None
            if method.dycon:
                actions, rec = method.policy.act(obs, 0.0, cfg.consensus.T_r_end)
                roles = np.where(obs['alive'][0] > 0, np.asarray(rec['aux']['z'][0]).argmax(-1), -1)
                if getattr(method, 'has_target_head', False):
                    head = np.asarray(rec['aux']['target_logits'][0]).argmax(-1)
                tgt = np.asarray(rec['aux']['target'][0]) if with_targets else None
                job = np.asarray(rec['aux']['job'][0]) if with_targets else None
            else:
                actions, rec = method.policy.act(obs, 0.0, evaluate=True)
                roles = tgt = job = None
            alive = np.asarray(obs['alive'][0]) > 0
            obs1, reward, _, info = env.step(actions[0])
            total += reward
            obs = stack([obs1])
            fx = [(k, p, age + 1) for k, p, age in fx if age + 1 < FX_FRAMES]
            for ev in info['events']:
                if ev.get('event') == 'join':
                    fx.append(('join', env.world.agents[ev['agent_id']].state.p_pos.copy(), 0))
                elif ev.get('event') == 'leave':
                    fx.append(('leave', before[ev['agent_id']], 0))
            img = render_frame(env, obs1, roles, t + 1, total, head=head, role_labels=labels, cos_min=cos_min,
                               effects=fx, timeline=timeline, links=links)
            if with_targets:
                d = ImageDraw.Draw(img)
                now = [a.state.p_pos.copy() for a in env.world.agents]          # positions drawn in this frame
                for i in range(min(len(now), len(alive))):
                    if alive[i] and 0 <= int(job[i]) < len(JOB_RGB):
                        dashed(d, to_px(now[i]), to_px(tgt[i]), JOB_RGB[int(job[i])])
                img = legend_strip(img, rows)
            frames.append(img)
    return frames, total


def save(frames, path, fps=12):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=False)


if __name__ == '__main__':
    kind, name, ckpt = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else None
    if 'results_v42' in str(ckpt):                        # the package's config keys and agent (as its final_eval)
        from dycon42.install import install
    else:
        from dycon4.install import install
    install()
    frames, ret = rollout(ckpt, n, with_targets=(kind == 'targets'))
    path = OUT / ('%s.gif' % name)
    save(frames, path)
    print('wrote %s  (%d frames, return %.1f, agents %s)' % (path, len(frames), ret, n or 5), flush=True)
