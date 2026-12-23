"""Mag1's learned field and the reality field for the same agent at the same step (S5 scenario 0, seed 1001).
Run inside the container: PYTHONPATH=/root/marl-copa python3 -B r_evals/field_reality_20261214/figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dycon_mag1.install import install
install()
from dycon import paths  # noqa: E402
paths.setup()
from dycon.config import load_run_config  # noqa: E402
from dycon.env.dynamic_env import DynamicResourceEnv  # noqa: E402
from dycon.env.scenario import load_set  # noqa: E402
from dycon.env.vec_env import stack  # noqa: E402
from dycon.methods import build, dims_from_obs  # noqa: E402
from dycon.rollout import DyConPolicy  # noqa: E402
from dycon.strategy import isolated_rng  # noqa: E402
from dycon_mag1 import agent as magent, field  # noqa: E402
from dycon_mag2 import reality as R  # noqa: E402
from dycon4 import tasks  # noqa: E402

OUT = Path(__file__).resolve().parent
cap = {}
_amp, _row = magent.Mag1Agent.amplitudes, magent.Mag1Agent.own_row


def amp_hook(self, c_raw, hold, phi, prior, u):
    out = _amp(self, c_raw, hold, phi, prior, u)
    cap.update(hold=hold)
    return out


def row_hook(self, M, amp, claim, valid):
    cap.update(M=M, claim=claim, valid=valid, amp=amp)
    return _row(self, M, amp, claim, valid)


magent.Mag1Agent.amplitudes = amp_hook
magent.Mag1Agent.own_row = row_hook
COL = ['#c0392b', '#27ae60', '#2471a3']


def main():
    ck = Path('results_mag1/tr_A_mag1/dycon/seed1001/best_val')
    cfg = load_run_config(ck / 'effective_config.yaml')
    cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    ag = method.agent
    v = validate_tm()
    fm = R.RealityField(gamma=0.99, travel=R.TravelModel(v['a'], v['b']))
    pick, sc_i = [], -1
    with isolated_rng(), torch.no_grad():
      for sc_i in range(20):
        if pick:
            break
        env = DynamicResourceEnv(cfg)
        obs = stack([env.reset(load_set('S5')[sc_i])])
        pol = DyConPolicy(ag, cfg.obs.mode, torch.device('cpu'), cfg)
        pol.reset(obs)
        for t in range(cfg.env.max_steps):
            actions, rec = pol.act(obs, 0.0, cfg.consensus.T_r_end)
            job = np.asarray(rec['aux']['job'])[0]
            w = env.world
            pick = [i for i in range(len(job)) if w.agents[i].alive and int(w.agents[i].hold) == 0 and job[i] == 0
                    and cap['valid'][0, i, 1:7].sum() >= 2]
            if t >= 20 and pick:
                break
            obs1, _, _, _ = env.step(actions[0])
            obs = stack([obs1])
    i = pick[0]
    n = 121
    xs = np.linspace(-1, 1, n)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    M = cap['M'][0, i]
    pos = M[:, tasks.F_X:tasks.F_Y + 1]
    P = torch.as_tensor(pts, dtype=pos.dtype).view(1, 1, -1, 2)
    phi = field.field_at(P, pos.view(1, 1, -1, 2), cap['amp'][0:1, i:i + 1], cap['claim'][0:1, i:i + 1],
                         cap['valid'][0:1, i:i + 1], ag.s1, ag.s2)[0, 0].numpy()
    mag = (-phi).reshape(n, n)
    a = w.agents[i]
    res = [(k, np.array(lm.state.p_pos, float), int(lm.type) - 1) for k, lm in enumerate(w.landmarks[1:7], 1)
           if lm.alive]
    inv = np.array(w.landmarks[7].state.p_pos, float) if w.landmarks[7].alive else None
    real = fm.field_at(pts, False, a.attribute[:3], float(a.attribute[3]), res, inv, soft=False).reshape(n, n)
    amp = cap['amp'][0, i].numpy()
    vals = {('home' if k == 0 else 'invader' if k == 7 else f'res{k}'): float(amp[k]) for k in range(8)
            if cap['valid'][0, i, k] > 0}
    opts = fm.options(np.array(a.state.p_pos, float), False, a.attribute[:3], float(a.attribute[3]), res, inv)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), constrained_layout=True)
    for ax, Z, title, lab in ((axs[0], mag, 'Mag1 learned field  (−Φ, higher = more attractive)', '−Φ (Mag1 units)'),
                              (axs[1], real, 'Reality field  (value of the best option, reward units)',
                               'discounted reward')):
        im = ax.imshow(Z, origin='lower', extent=(-1, 1, -1, 1), cmap='Blues')
        fig.colorbar(im, ax=ax, label=lab, shrink=0.85)
        ax.add_patch(plt.Circle((0, 0), 0.08, fill=False, lw=2, color='k'))
        ax.text(0, -0.15, 'home', ha='center', fontsize=9)
        for k, p, c in res:
            ax.add_patch(plt.Circle(p, 0.05, color=COL[c], alpha=0.9))
            ax.text(p[0], p[1] + 0.07, f'{10 * a.attribute[c]:.1f}', ha='center', fontsize=8)
        if inv is not None:
            ax.plot(*inv, marker='X', ms=11, color='k')
        ax.plot(*a.state.p_pos, marker='*', ms=16, color='#f39c12', mec='k')
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
    fig.suptitle(f'Same agent (free, star), S5 scenario {sc_i}, step {t}: Mag1 job = home. '
                 'Numbers = this agent\'s pick-up reward 10·skill', fontsize=10)
    fig.savefig(OUT / 'field_compare.png', dpi=130)
    json.dump(dict(scenario=sc_i, step=t, agent=i, mag1_well_depths=vals,
                   reality_options=[(o[0], int(o[1]), float(o[3]), float(o[4])) for o in opts]),
              open(OUT / 'field_compare.json', 'w'), indent=1)
    print(json.dumps(dict(step=t, agent=i, mag1=vals), indent=1))


def validate_tm():
    p = OUT / 'validate.json'
    return json.load(open(p))['A']


if __name__ == '__main__':
    main()
