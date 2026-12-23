"""Magnet2: learned field vs the reality field (user 2026-12-14: "generate an image that compares the learned field
with the real accurate mathematical field ... and report").

For each seed (best_val), greedy replays of the first N_EP S5 scenarios:
* figures ``field_seed<S>.png``: one free and one carrying agent, 3 panels each:
  learned V_i (the agent's own knowledge) | reality field from the SAME map (dycon_mag2/reality.py) |
  reality field from the true state;
* metrics (free / carrying agents): learned option values at the own position against reality-from-map (home,
  resources, invader): correlation, mean absolute error (reward units); home value when free (must be 0);
  V_i(p_i) against the realised discounted return of the agent; share of actions equal to the field-only greedy
  choice (argmax of V(x_a^k) - V(x_0^k), k = 3 and 6).
Run inside the container:
  PYTHONPATH=/root/marl-copa python3 -B r_evals/mag2_field_20261214/compare.py --tag tr_A_mag2 --seeds 1001 1003 1005
  (--random: an untrained agent, to test the script)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dycon_mag2.install import install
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
from dycon4 import tasks  # noqa: E402
from dycon_mag2 import agent as magent  # noqa: E402
from dycon_mag2 import reality as R  # noqa: E402

OUT = Path(__file__).resolve().parent
COL = ['#c0392b', '#27ae60', '#2471a3']
COLOUR = (-1, 0, 1, 2, 0, 1, 2, -1)
GAMMA = 0.99
cap = {}
_parts = magent.Mag2Agent.parts


def parts_hook(self, st, M, u, cov, own, hold, c_raw, T_r):
    p = _parts(self, st, M, u, cov, own, hold, c_raw, T_r)
    cap.update(p=p, M=M)
    return p


magent.Mag2Agent.parts = parts_hook
TM = R.TravelModel(0.999, 1.37)
RF = R.RealityField(gamma=GAMMA, travel=TM)


def map_state(Mi):
    pres = (Mi[:, tasks.F_INFO] > 0) & (Mi[:, tasks.F_PRES] > 0)
    pos = Mi[:, tasks.F_X:tasks.F_Y + 1]
    res = [(k, pos[k].astype(float), COLOUR[k]) for k in range(1, 7) if pres[k]]
    inv = pos[7].astype(float) if pres[7] else None
    return res, inv


def true_state(w):
    res = [(k, np.array(lm.state.p_pos, float), int(lm.type) - 1) for k, lm in enumerate(w.landmarks[1:7], 1)
           if lm.alive]
    inv = np.array(w.landmarks[7].state.p_pos, float) if w.landmarks[7].alive else None
    return res, inv


def slice_parts(p, i):
    return {k: (v[:, i:i + 1] if torch.is_tensor(v) and v.dim() >= 2 and k not in ('reach',) else v)
            for k, v in p.items()}


def load_agent(run, random):
    ck = run / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml') if not random else None
    if random:
        from dycon.config import load
        cfg = load(Path('dycon_mag2/config/mag2.yaml'))
    cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    if not random:
        method.load_for_eval(ck)
    return cfg, method.agent


def episode(cfg, ag, sc, rows, shots):
    env = DynamicResourceEnv(cfg)
    obs1 = env.reset(sc)
    obs = stack([obs1])
    pol = DyConPolicy(ag, cfg.obs.mode, torch.device('cpu'), cfg)
    pol.reset(obs)
    w = env.world
    steps, rew = [], []
    for t in range(cfg.env.max_steps):
        actions, rec = pol.act(obs, 0.0, cfg.consensus.T_r_end)
        ax = rec['aux']
        p, M = cap['p'], cap['M'][0].numpy()
        a = np.asarray(actions).reshape(-1)
        dV = np.asarray(ax['dV'])[0]
        V = np.asarray(ax['V'])[0]
        own = torch.as_tensor(np.stack([ag_.state.p_pos for ag_ in w.agents]), dtype=torch.float32).view(1, -1, 1, 2)
        with torch.no_grad():
            v_l = ag.option_values(own, p)[0, :, 0].numpy()                         # [N,16]
        tres, tinv = true_state(w)
        for i, ag_ in enumerate(w.agents):
            if not ag_.alive:
                continue
            hold = int(ag_.hold) > 0
            mres, minv = map_state(M[i])
            x = np.array(ag_.state.p_pos, float)
            ro = RF.options(x, hold, ag_.attribute[:3], float(ag_.attribute[3]), mres, minv)
            real = {('home' if o[0] == 'home' else 'inv' if o[0] == 'inv' else o[1]): o[4] for o in ro}
            pairs = [(v_l[i, 0], real['home'])]
            pairs += [(v_l[i, k], real[k]) for k, _, _ in mres]
            if minv is not None and 'inv' in real:
                pairs.append((v_l[i, 7], real['inv']))
            rows.append(dict(free=not hold, pairs=pairs, home_free=float(v_l[i, 0]) if not hold else None,
                             V=float(V[i]), a=int(a[i]), g3=int(np.argmax(dV[i, :, 1])), g6=int(np.argmax(dV[i, :, 2])),
                             ep=len(shots['eps']), t=t, i=i))
            key = 'free' if not hold else 'carry'
            if shots.get('fallback') is None and t >= 20:
                key, want = 'fallback', True
            else:
                want = t >= 15 and (hold or len(mres) >= 2)
            if shots.get(key) is None and want:
                shots[key] = dict(t=t, i=i, p=slice_parts({k: v.clone() if torch.is_tensor(v) else v
                                                           for k, v in p.items()}, i),
                                  hold=hold, attr=np.array(ag_.attribute, float), x=x, mres=mres, minv=minv,
                                  tres=tres, tinv=tinv)
        steps.append(t)
        o1, r, done, info = env.step(actions[0])
        rew.append({ev['agent_id']: ev['reward'] for ev in info['events']
                    if ev.get('agent_id') is not None and ev['event'] in ('collect', 'deliver', 'catch')})
        obs = stack([o1])
        if done:
            break
    shots['eps'].append(rew)


def returns(rows, eps):
    """Attach the realised discounted return G_i(t) of each row."""
    for r in rows:
        rew = eps[r['ep']]
        g, disc = 0.0, 1.0
        for s in range(r['t'], len(rew)):
            g += disc * rew[s].get(r['i'], 0.0)
            disc *= GAMMA
        r['G'] = g


def panel(ax, Z, title, lab, sh, res, inv, fig):
    im = ax.imshow(Z, origin='lower', extent=(-1, 1, -1, 1), cmap='Blues')
    fig.colorbar(im, ax=ax, label=lab, shrink=0.8)
    ax.add_patch(plt.Circle((0, 0), 0.08, fill=False, lw=2, color='k'))
    for k, pp, c in res:
        ax.add_patch(plt.Circle(pp, 0.05, color=COL[c], alpha=0.9))
        ax.text(pp[0], pp[1] + 0.07, '%.1f' % (10 * sh['attr'][c]), ha='center', fontsize=7)
    if inv is not None:
        ax.plot(*inv, marker='X', ms=10, color='k')
    ax.plot(*sh['x'], marker='*', ms=15, color='#f39c12', mec='k')
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)


def figure(ag, shots, seed, out):
    n = 61
    xs = np.linspace(-1, 1, n)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    keys = [k for k in ('free', 'carry') if shots.get(k)] or (['fallback'] if shots.get('fallback') else [])
    if not keys:
        print('no snapshot for the figure of seed', seed)
        return
    fig, axs = plt.subplots(len(keys), 3, figsize=(16, 5 * len(keys)), constrained_layout=True, squeeze=False)
    for r, key in enumerate(keys):
        sh = shots[key]
        with torch.no_grad():
            L = ag.field_at(torch.as_tensor(pts, dtype=torch.float32).view(1, 1, -1, 2), sh['p'])[0, 0].numpy()
        args = (sh['hold'], sh['attr'][:3], float(sh['attr'][3]))
        Rm = RF.field_at(pts, *args, sh['mres'], sh['minv'], soft=False)
        Rt = RF.field_at(pts, *args, sh['tres'], sh['tinv'], soft=False)
        who = 'carrying agent' if sh['hold'] else 'free agent'
        panel(axs[r, 0], L.reshape(n, n), 'LEARNED field V_i (own knowledge), %s, step %d' % (who, sh['t']),
              'V (reward units)', sh, sh['mres'], sh['minv'], fig)
        panel(axs[r, 1], Rm.reshape(n, n), 'REALITY field from the same map', 'discounted reward', sh,
              sh['mres'], sh['minv'], fig)
        panel(axs[r, 2], Rt.reshape(n, n), 'REALITY field from the true state', 'discounted reward', sh,
              sh['tres'], sh['tinv'], fig)
    fig.suptitle('Magnet2 seed %d: learned vs reality field (S5). Numbers = this agent\'s pick-up reward 10 x skill'
                 % seed, fontsize=10)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def summarise(rows):
    out = {}
    for name, sel in (('free', lambda r: r['free']), ('carrying', lambda r: not r['free']), ('all', lambda r: True)):
        rs = [r for r in rows if sel(r)]
        if not rs:
            continue
        pl = np.array([p for r in rs for p in r['pairs']], float)
        hf = [r['home_free'] for r in rs if r['home_free'] is not None]
        VG = np.array([(r['V'], r['G']) for r in rs])
        out[name] = dict(
            n=len(rs),
            option_corr=float(np.corrcoef(pl[:, 0], pl[:, 1])[0, 1]) if len(pl) > 2 and pl[:, 0].std() > 0 else None,
            option_mae=float(np.abs(pl[:, 0] - pl[:, 1]).mean()),
            option_bias=float((pl[:, 0] - pl[:, 1]).mean()),
            home_when_free_max=float(np.max(hf)) if hf else None,
            V_vs_return_corr=float(np.corrcoef(VG[:, 0], VG[:, 1])[0, 1]) if VG[:, 0].std() > 0 else None,
            V_minus_return=float((VG[:, 0] - VG[:, 1]).mean()),
            act_eq_field_k3=float(np.mean([r['a'] == r['g3'] for r in rs])),
            act_eq_field_k6=float(np.mean([r['a'] == r['g6'] for r in rs])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results_mag2')
    ap.add_argument('--tag', default='tr_A_mag2')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1001, 1003, 1005])
    ap.add_argument('--n_ep', type=int, default=10)
    ap.add_argument('--random', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(2)
    res = {}
    for seed in a.seeds:
        run = Path(a.root) / a.tag / 'dycon' / ('seed%d' % seed)
        cfg, ag = load_agent(run, a.random)
        rows, shots = [], dict(eps=[])
        with isolated_rng(), torch.no_grad():
            for sc in load_set('S5')[:a.n_ep]:
                episode(cfg, ag, sc, rows, shots)
        returns(rows, shots['eps'])
        res[seed] = summarise(rows)
        figure(ag, shots, seed, OUT / ('field_seed%d.png' % seed))
        print(seed, json.dumps(res[seed]), flush=True)
    json.dump(res, open(OUT / ('metrics%s.json' % ('_random' if a.random else '')), 'w'), indent=1)


if __name__ == '__main__':
    main()
