"""Strategy matrix of the best DyCon v4.2 policy (user, 2026-12-16).

Inside the container, from /root/marl-copa:

    PYTHONPATH=. python3 -B r_evals/v42_report_20261216/make/strategy.py RUN_DIR   # e.g. results_v42/+v42A/dycon/seed1009

Uses the recording the training made at the best checkpoint (``<run>/strategy/step_<best>.npz``: greedy replay of the
fixed strategy scene, val35 #assumptions.strategy_scenario, static team of 5). The recording stores the latent-role
names of the behaviour readout; v4.2 uses v4's 5 named jobs, so a copy with the job names (harvest red / green /
blue, intercept, scout -> letters R G B I S) is written to ``_recordings/`` and rendered:

* ``11_strategy_matrix_v42_best.png`` / ``.csv``: ``dycon.export.strategy_export`` (job over time per agent, the
  disagreement D_t, the agents x agents letter matrix at 6 steps; colour strength = certainty);
* ``11_strategy_matrix_v42_best.gif``: the scene (agents coloured by the job they do) next to the claim table after the
  3 rounds: cell (row i, column j) = the job agent i holds for agent j, its certainty, the map entry it decodes to;
  diagonal = the agent's own job, "<-k" = decided by agent k's more certain claim.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from dycon import paths
from dycon.strategy import LETTER_RGB, V4_JOB_NAMES, ink, temperature_rgb

OUT = paths.ROOT / 'r_evals' / 'v42_report_20261216'
LET = 'RGBIS'


def rgb(job):
    return LETTER_RGB[LET[int(job)]]


def panel(d, t, size):
    """Claim table after the rounds, v4 job letters and colours."""
    from PIL import Image, ImageDraw
    from dycon42.viz import SLOT_RGB
    N = d['B_job'].shape[-1]
    img = Image.new('RGB', (size, size), (26, 18, 11))
    dr = ImageDraw.Draw(img)
    left, top = 58, 40
    c = int(min((size - left - 8) / N, (size - top - 70) / N))
    dr.text((8, 6), 'claim table after the 3 rounds (row i = what agent i holds)', fill=(255, 247, 237))
    act = d['alive'][t]
    for j in range(N):
        dr.text((left + c * j + c // 2 - 3, top - 14), str(j), fill=(255, 247, 237) if act[j] else (107, 90, 74))
    for i in range(N):
        dr.text((6, top + c * i + c // 2 - 6), 'row %d' % i, fill=(255, 247, 237) if act[i] else (107, 90, 74))
        for j in range(N):
            x, y = left + c * j, top + c * i
            job = int(d['B_job'][t, 1, i, j])
            if job < 0 or not (act[i] and act[j]):
                dr.rectangle([x + 1, y + 1, x + c - 2, y + c - 2], fill=(60, 50, 42))
                continue
            p = 1.0 if i == j else float(d['B_cert'][t, 1, i, j])
            fill = temperature_rgb(rgb(job), p)
            dr.rectangle([x + 1, y + 1, x + c - 2, y + c - 2], fill=fill)
            dr.text((x + 5, y + 4), LET[job], fill=ink(fill))
            dr.text((x + 5, y + c - 15), '100%' if i == j else '%.2f' % p, fill=ink(fill))
            slot = int(d['B_slot'][t, 1, i, j])
            if slot >= 0:
                dr.rectangle([x + c - 13, y + 3, x + c - 4, y + 12], fill=SLOT_RGB[slot], outline=(200, 200, 200))
            if i == j:
                dr.rectangle([x + 2, y + 2, x + c - 3, y + c - 3], outline=(249, 115, 22), width=2)
                src = int(d['B_src'][t, 1, i, j])
                if 0 <= src != i:
                    dr.text((x + c - 24, y + c - 15), '<-%d' % src, fill=ink(fill))
    y = top + c * N + 10
    for k, name in enumerate(V4_JOB_NAMES):
        dr.rectangle([8 + (k % 3) * 120, y + (k // 3) * 18, 20 + (k % 3) * 120, y + 12 + (k // 3) * 18], fill=rgb(k),
                     outline=(200, 200, 200))
        dr.text((26 + (k % 3) * 120, y + (k // 3) * 18), '%s %s' % (LET[k], name), fill=(255, 247, 237))
    dr.text((8, y + 40), 'colour strength = certainty; small square = map entry decoded', fill=(200, 190, 175))
    return img


def frames(path, size=520):
    from PIL import Image, ImageDraw
    from dycon.strategy import state_frames as base_frames
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    out = []
    for t, img in enumerate(base_frames(path, size)):
        dr = ImageDraw.Draw(img)
        for j in np.flatnonzero(d['alive'][t]):
            job = int(d['B_job'][t, 1, j, j])
            if job < 0:
                continue
            cx = int((d['agent_pos'][t, j, 0] + 1) / 2 * size)
            cy = int((1 - d['agent_pos'][t, j, 1]) / 2 * size) + 26
            dr.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=rgb(job), outline=(249, 115, 22), width=3)
            dr.text((cx - 3, cy - 6), LET[job], fill=ink(rgb(job)))
            if int(d['hold'][t, j]) > 0:
                dr.ellipse([cx + 5, cy - 11, cx + 11, cy - 5], fill=(255, 255, 255))
        p = panel(d, t, img.height)
        both = Image.new('RGB', (img.width + p.width, img.height), (26, 18, 11))
        both.paste(img, (0, 0))
        both.paste(p, (img.width, 0))
        out.append(both)
    return out


def main(run):
    from dycon42.install import install
    install()
    from dycon.export import _plt, strategy_export
    run = Path(run)
    step = int(json.loads((run / 'best_val.json').read_text())['step'])
    src = run / 'strategy' / ('step_%09d.npz' % step)
    rec = OUT / '_recordings' / ('v42_%s' % run.name) / 'strategy'
    rec.mkdir(parents=True, exist_ok=True)
    with np.load(src) as z:
        d = {k: z[k] for k in z.files}
    d['role_names'] = np.array(V4_JOB_NAMES)
    np.savez_compressed(rec / src.name, **d)
    files = strategy_export(rec.parent, step, OUT, '11_strategy_matrix_v42_best', _plt())
    fr = frames(rec / src.name)
    fr[0].save(OUT / '11_strategy_matrix_v42_best.gif', save_all=True, append_images=fr[1:], duration=100, loop=0)
    print('run %s, best step %d, scene val35 #%d: %s + 11_strategy_matrix_v42_best.gif' % (
        run, step, int(d['scenario_id']), ', '.join(files)))


if __name__ == '__main__':
    main(sys.argv[1])
