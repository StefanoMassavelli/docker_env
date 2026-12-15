"""DyCon v4.2 strategy matrix: recording of the claim tables and the GIF with the agents x agents matrix.

Recording (:func:`replay`, used by :func:`dycon.strategy.record_checkpoint` for a v42 agent through
:mod:`dycon42.install`): the arrays of :func:`dycon.strategy.replay` plus, per step, two panels
(index 0 = after round 0, before any message; index 1 = after the consensus rounds):

* ``B_job [T, 2, N, N]``  claimed latent job of agent j in agent i's row (-1 = no claim held);
* ``B_cert``              its certainty (softmax probability at T = 1, age not applied); **1.0 on the diagonal**;
* ``B_src``               the claimant (on the diagonal: who decided the agent's job);
* ``B_slot``              the map entry the job decodes to (0 home, 1-6 resources, 7 invader; -1 none);
* ``own_soft [T, 2, N]``  the own claim's weight (k2 at round 0; the winning certainty after the rounds);
* ``rounds [T]``          consensus rounds used in the step.

``P_own`` is kept for the legacy readers: one-hot of the claimed job x certainty (so the diagonal argmax is the
committed job). ``D`` = share of linked pairs (both active) that disagree on at least one agent's job after the rounds.
"""
from pathlib import Path

import numpy as np
import torch

JOB_RGB = [(56, 189, 248), (236, 72, 153), (132, 204, 22), (250, 204, 21), (167, 139, 250),
           (251, 146, 60), (45, 212, 191), (244, 114, 182)]                 # fixed order, never cycled (m <= 8)
SLOT_TXT = ['H', 'r', 'g', 'b', 'r', 'g', 'b', 'I']                       # home, resource colours, invader
SLOT_RGB = [(17, 17, 17), (239, 68, 68), (34, 197, 94), (59, 130, 246), (239, 68, 68), (34, 197, 94), (59, 130, 246),
            (0, 0, 0)]


def disagreement(job, links, alive):
    """Share of linked active pairs whose rows differ on some agent both hold (after the rounds)."""
    N = job.shape[0]
    n = d = 0
    for i in range(N):
        for k in range(i + 1, N):
            if not (alive[i] and alive[k] and (links[i, k] or links[k, i])):
                continue
            both = (job[i] >= 0) & (job[k] >= 0)
            n += 1
            d += int(bool(((job[i] != job[k]) & both).any()))
    return d / n if n else np.nan


def replay(agent, cfg, scenario):
    """Greedy replay of ``scenario`` with a v42 agent; the arrays of the npz (see the module docstring)."""
    from dycon.env.dynamic_env import DynamicResourceEnv
    from dycon.env.vec_env import stack
    from dycon.rollout import DyConPolicy
    env = DynamicResourceEnv(cfg)
    obs1 = env.reset(scenario)
    policy = DyConPolicy(agent, cfg.obs.mode, torch.device(cfg.device), cfg)
    obs = stack([obs1])
    policy.reset(obs)
    N, m, T = env.n, cfg.model.n_roles, cfg.env.max_steps
    P_own = np.full((T, N, N, m), np.nan, dtype=np.float32)
    D = np.full(T, np.nan, dtype=np.float32)
    alive = np.zeros((T, N), dtype=bool)
    B_job = np.full((T, 2, N, N), -1, np.int8)
    B_cert = np.zeros((T, 2, N, N), np.float32)
    B_src = np.full((T, 2, N, N), -1, np.int8)
    B_slot = np.full((T, 2, N, N), -1, np.int8)
    own_soft = np.zeros((T, 2, N), np.float32)
    rounds = np.zeros(T, np.float32)
    L = len(env.world.landmarks)
    scene = dict(agent_pos=np.zeros((T, N, 2), np.float32), hold=np.zeros((T, N), np.int8),
                 lm_pos=np.zeros((T, L, 2), np.float32), lm_alive=np.zeros((T, L), bool),
                 lm_type=np.zeros((T, L), np.int8), links=np.zeros((T, N, N), bool), ret=np.zeros(T, np.float32),
                 lm_size=np.array([lm.size for lm in env.world.landmarks], np.float32))
    total = 0.0
    with torch.no_grad():
        for t in range(T):
            actions, rec = policy.act(obs, 0.0, cfg.consensus.T_r_end)
            ax = rec['aux']
            act = obs1['alive'] > 0
            alive[t] = act
            on = act[:, None] & act[None, :]
            for r in range(2):
                job = np.asarray(ax['claim_job'][0, r]).astype(np.int64)
                ok = (job >= 0) & act[:, None]
                B_job[t, r] = np.where(ok, job, -1)
                B_cert[t, r] = np.where(ok, ax['claim_p'][0, r], 0)
                B_src[t, r] = np.where(ok, ax['claim_src'][0, r], -1)
                B_slot[t, r] = np.where(ok, ax['claim_slot'][0, r], -1)
                own_soft[t, r] = np.where(act, ax['own_soft'][0, r], 0)
            job1 = B_job[t, 1].astype(np.int64)
            oh = np.eye(m, dtype=np.float32)[np.clip(job1, 0, m - 1)] * B_cert[t, 1][..., None]
            P_own[t] = np.where(((job1 >= 0) & act[:, None])[..., None], oh, np.nan)
            lk = np.asarray(obs1['links'])
            link_any = lk.max(0) > 0 if lk.size else np.zeros((N, N), bool)
            D[t] = disagreement(np.where(on, job1, -1), link_any, act)
            rounds[t] = float(ax['rounds'][0])
            w = env.world
            scene['agent_pos'][t] = [a.state.p_pos for a in w.agents]
            scene['hold'][t] = [int(a.hold) if a.alive else 0 for a in w.agents]
            scene['lm_pos'][t] = [lm.state.p_pos for lm in w.landmarks]
            scene['lm_alive'][t] = [bool(lm.alive) for lm in w.landmarks]
            scene['lm_type'][t] = [int(lm.type) for lm in w.landmarks]
            scene['links'][t] = link_any
            scene['ret'][t] = total
            obs1, reward, _, _ = env.step(actions[0])
            total += float(reward)
            obs = stack([obs1])
    events = np.array([[e['step'], e['slot'], 1 if e['kind'] == 'join' else -1] for e in scenario['events']],
                      dtype=np.int64).reshape(-1, 3)
    return dict(P_own=P_own, D=D, alive=alive, events=events, obs_mode=np.array(cfg.obs.mode), B_job=B_job,
                B_cert=B_cert, B_src=B_src, B_slot=B_slot, own_soft=own_soft, rounds=rounds, **scene)


def job_rgb(k):
    return JOB_RGB[int(k) % len(JOB_RGB)]


def matrix_panel(d, t, r, size=360):
    """PIL image of the agents x agents matrix of step ``t``, panel ``r`` (0 = round 0, 1 = after the rounds)."""
    from PIL import Image, ImageDraw
    from dycon.strategy import ink, temperature_rgb
    N = d['B_job'].shape[-1]
    img = Image.new('RGB', (size, size), (26, 18, 11))
    dr = ImageDraw.Draw(img)
    left, top = 58, 40
    c = int(min((size - left - 8) / N, (size - top - 8) / N))
    dr.text((8, 6), 'round 0 (own proposals)' if r == 0 else 'after the rounds (%d used)' % int(d['rounds'][t]),
            fill=(255, 247, 237))
    act = d['alive'][t]
    for j in range(N):
        dr.text((left + c * j + c // 2 - 3, top - 14), str(j), fill=(255, 247, 237) if act[j] else (107, 90, 74))
    for i in range(N):
        dr.text((6, top + c * i + c // 2 - 6), 'row %d' % i, fill=(255, 247, 237) if act[i] else (107, 90, 74))
        for j in range(N):
            x, y = left + c * j, top + c * i
            job = int(d['B_job'][t, r, i, j])
            if job < 0 or not (act[i] and act[j]):
                dr.rectangle([x + 1, y + 1, x + c - 2, y + c - 2], fill=(60, 50, 42))
                continue
            p = 1.0 if i == j else float(d['B_cert'][t, r, i, j])
            rgb = temperature_rgb(job_rgb(job), p)
            dr.rectangle([x + 1, y + 1, x + c - 2, y + c - 2], fill=rgb)
            dr.text((x + 4, y + 3), str(job), fill=ink(rgb))
            dr.text((x + 4, y + c - 14), '100%' if i == j else '%.2f' % p, fill=ink(rgb))
            slot = int(d['B_slot'][t, r, i, j])
            if slot >= 0:
                dr.rectangle([x + c - 13, y + 3, x + c - 4, y + 12], fill=SLOT_RGB[slot])
            if i == j:
                dr.rectangle([x + 2, y + 2, x + c - 3, y + c - 3], outline=(249, 115, 22), width=2)
                src = int(d['B_src'][t, r, i, j])
                if r == 1 and 0 <= src != i:
                    dr.text((x + c - 22, y + c - 14), '<-%d' % src, fill=ink(rgb))
    return img


def state_frames(path, size=520):
    """GIF frames of a v42 recording: the scene (:func:`dycon.strategy.state_frames`) next to the matrix after the rounds.

    Agents in the scene are coloured by the job they do (the diagonal after the rounds).
    """
    from PIL import Image, ImageDraw
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    from dycon.strategy import state_frames as base_frames
    frames = base_frames(path, size)
    out = []
    for t, img in enumerate(frames):
        dr = ImageDraw.Draw(img)
        for j in np.flatnonzero(d['alive'][t]):
            job = int(d['B_job'][t, 1, j, j])
            if job < 0:
                continue
            cx = int((d['agent_pos'][t, j, 0] + 1) / 2 * size)
            cy = int((1 - d['agent_pos'][t, j, 1]) / 2 * size) + 26
            dr.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=job_rgb(job), outline=(20, 20, 20), width=2)
            if int(d['hold'][t, j]) > 0:
                dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 255, 255))
        panel = matrix_panel(d, t, 1, size=img.height)
        both = Image.new('RGB', (img.width + panel.width, img.height), (26, 18, 11))
        both.paste(img, (0, 0))
        both.paste(panel, (img.width, 0))
        out.append(both)
    return out


def is_v42(path):
    """Whether an npz recording holds v42 claim tables."""
    with np.load(Path(path)) as z:
        return 'B_job' in z.files
