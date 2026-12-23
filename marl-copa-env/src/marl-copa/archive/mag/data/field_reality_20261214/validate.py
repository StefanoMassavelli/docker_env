"""Does the reality field (dycon_mag2/reality.py) represent the environment? (user, 2026-12-14)

A. travel model: fit T = a * max(0, d - reach) / (0.1 speed) + b on exact-physics runs; error on fresh runs.
B. in the real simulator, S5 scenarios, every agent driven by the field (oracle state, depletion by arrival):
   for each held commitment that ends in its event (pick-up / delivery / catch), predicted vs actual arrival step
   and predicted vs realised immediate reward; share of commitments that end in their event.
C. team return of the field controller on S5 (with and without depletion), next to v4's 134.1.
Run inside the container: PYTHONPATH=/root/marl-copa python3 -B r_evals/field_reality_20261214/validate.py
"""
import json
import sys
from pathlib import Path

import numpy as np

from dycon_mag1.install import install
install()
from dycon import paths  # noqa: E402
paths.setup()
from dycon.config import load_run_config  # noqa: E402
from dycon.env.dynamic_env import DynamicResourceEnv  # noqa: E402
from dycon.env.scenario import load_set  # noqa: E402
from dycon_mag2 import reality as R  # noqa: E402

OUT = Path(__file__).resolve().parent
N_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 20
rng = np.random.default_rng(0)


def sim_steps(d0, speed, reach, v0):
    p, v, goal = np.zeros(2), v0.copy(), np.array([d0, 0.0])
    for t in range(1, 400):
        a = R.track(p, v, goal, speed)
        v = R.next_velocity(v, a, speed)
        p = p + v * R.DT
        if np.linalg.norm(p - goal) <= reach:
            return t
    return 400


def part_a(speeds):
    rows = []
    for _ in range(3000):
        s = float(rng.choice(speeds))
        d = rng.uniform(0.0, 2.0)
        reach = float(rng.choice([R.REACH['res'], R.REACH['home'], R.REACH['inv']]))
        ang = rng.uniform(0, 2 * np.pi)
        v0 = np.array([np.cos(ang), np.sin(ang)]) * rng.uniform(0, s)
        rows.append((d, s, reach, sim_steps(d, s, reach, v0)))
    rows = np.array(rows)
    fit, test = rows[:2000], rows[2000:]
    m = fit[:, 0] > fit[:, 2]
    X = np.stack([(fit[m, 0] - fit[m, 2]) / (R.DT * fit[m, 1]), np.ones(m.sum())], 1)
    a, b = np.linalg.lstsq(X, fit[m, 3], rcond=None)[0]
    tm = R.TravelModel(a, b)
    pred = np.array([tm(d, r, s) for d, s, r, _ in test])
    err = pred - test[:, 3]
    return tm, dict(a=float(a), b=float(b), mae_steps=float(np.abs(err).mean()), bias=float(err.mean()),
                    within_2=float((np.abs(err) <= 2).mean()), mean_steps=float(test[:, 3].mean()))


def state(env):
    w = env.world
    res = [(k, np.array(lm.state.p_pos, float), int(lm.type) - 1) for k, lm in enumerate(w.landmarks[1:7], 1)
           if lm.alive]
    inv = w.landmarks[7]
    return res, (np.array(inv.state.p_pos, float) if inv.alive else None)


def run_episode(cfg, sc, fieldm, deplete):
    env = DynamicResourceEnv(cfg)
    env.reset(sc)
    w = env.world
    total, commit, log, segs = 0.0, {}, [], []
    cnt = dict(catch=0, breach=0, collect=0, deliver=0)
    for t in range(cfg.env.max_steps):
        res, inv = state(env)
        opts = {}
        for i, ag in enumerate(w.agents):
            if not ag.alive:
                continue
            opts[i] = fieldm.options(np.array(ag.state.p_pos, float), int(ag.hold) > 0, ag.attribute[:3],
                                     float(ag.attribute[3]), res, inv)
        if deplete:
            chosen = R.assign(opts)
        else:
            chosen = {i: max(o, key=lambda z: z[4]) for i, o in opts.items()}
        acts = np.zeros(len(w.agents), dtype=np.int64)
        for i, o in chosen.items():
            ag = w.agents[i]
            acts[i] = R.track(np.array(ag.state.p_pos, float), np.array(ag.state.p_vel, float), o[2],
                              float(ag.attribute[3])) if o[4] > 0 else 0
            key = (o[0], o[1])
            if commit.get(i, (None,))[0] != key:
                if i in commit:
                    segs.append(dict(ok=False, kind=commit[i][0][0]))
                commit[i] = (key, t, [])
            if o[0] == 'res':
                imm = 10 * float(ag.attribute[[k for k_, _, k in res if k_ == o[1]][0]])
            else:
                imm = 4.0 if o[0] == 'inv' else 1.0
            commit[i][2].append((t, float(o[3]), imm))
        hold_before = {i: int(a.hold) for i, a in enumerate(w.agents)}
        inv_alive = w.landmarks[7].alive
        before_pos = {k: np.array(w.landmarks[k].state.p_pos, float) for k in range(1, 7)}
        _, r, done, info = env.step(acts)
        total += r
        for ev in info['events']:
            if ev['event'] in cnt:
                cnt[ev['event']] += 1
        for ev in info['events']:
            i = ev.get('agent_id')
            if i is None or i not in commit:
                continue
            key, t0, hist = commit[i]
            kind = {'collect': 'res', 'deliver': 'home', 'catch': 'inv'}.get(ev['event'])
            if kind is None:
                continue
            match = kind == key[0]
            if match and kind == 'res':
                match = not np.allclose(before_pos[key[1]], np.array(w.landmarks[key[1]].state.p_pos, float))
            if match:
                for s, tp, imm in hist:
                    actual = t + 1 - s
                    real, pred = 0.99 ** actual * float(ev['reward']), 0.99 ** tp * imm
                    log.append(dict(kind=kind, t_pred=tp, t_act=actual, v_pred=pred, v_real=real))
                segs.append(dict(ok=True, kind=kind))
            else:
                segs.append(dict(ok=False, kind=key[0]))
            del commit[i]
        if done:
            break
    return total, log, segs, cnt


def main():
    cfg = load_run_config(Path('results_mag1/tr_A_mag1/dycon/seed1001/best_val/effective_config.yaml'))
    cfg.device = 'cpu'
    scs = load_set('S5')[:N_EP]
    env = DynamicResourceEnv(cfg)
    speeds = []
    for sc in scs:
        env.reset(sc)
        speeds += [float(a.attribute[3]) for a in env.world.agents if a.alive]
    tm, a_stats = part_a(np.array(speeds))
    print('A', json.dumps(a_stats), flush=True)
    out = dict(A=a_stats, speeds=dict(min=min(speeds), max=max(speeds), mean=float(np.mean(speeds))))
    for deplete in (True, False):
        fieldm = R.RealityField(gamma=0.99, travel=tm)
        tot, logs, segs, cnts = [], [], [], []
        for sc in scs:
            r, lg, sg, cn = run_episode(cfg, sc, fieldm, deplete)
            cnts.append(cn)
            tot.append(r)
            logs += lg
            segs += sg
        name = 'depletion' if deplete else 'no_depletion'
        stats = dict(return_mean=float(np.mean(tot)), return_sd=float(np.std(tot, ddof=1)), n_ep=len(tot),
                     per_episode={k: float(np.mean([c[k] for c in cnts])) for k in cnts[0]})
        for kind in ('res', 'home', 'inv'):
            L = [x for x in logs if x['kind'] == kind]
            S = [x for x in segs if x['kind'] == kind]
            if L:
                e = np.array([x['t_pred'] - x['t_act'] for x in L])
                ve = np.array([x['v_pred'] - x['v_real'] for x in L])
                stats[kind] = dict(n=len(L), t_mae=float(np.abs(e).mean()), t_bias=float(e.mean()),
                                   t_within_2=float((np.abs(e) <= 2).mean()), v_mae=float(np.abs(ve).mean()),
                                   v_bias=float(ve.mean()),
                                   corr=float(np.corrcoef([x['v_pred'] for x in L], [x['v_real'] for x in L])[0, 1]),
                                   commit_success=float(np.mean([x['ok'] for x in S])) if S else None)
        out[name] = stats
        print(name, json.dumps(stats), flush=True)
    json.dump(out, open(OUT / 'validate.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
