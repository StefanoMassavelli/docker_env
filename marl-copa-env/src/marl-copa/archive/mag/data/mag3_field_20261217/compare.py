"""Magnet3 stage-1 decision (plan approved by the user 2026-12-16): learned field vs the reality field, and S5 reward.

Uses Mag2's comparison (r_evals/mag2_field_20261214/compare.py: greedy S5 replays; learned option values at the own
position vs reality.py from the SAME map; figures learned | reality-from-map | reality-from-truth) on Mag3 checkpoints.

Bar (user): field correlation (option_corr, all agents, mean over seeds) >= 0.8 AND S5 mean reward (best_val final
evaluations, mean over seeds) >= 134.1 (v4, 12 seeds) -> ``MAG3 PASS``, else ``MAG3 STOP``. Writes decision.json,
metrics.json and field_seed<S>.png here; prints the decision line (read by the chain).
Run inside the container:
  PYTHONPATH=/root/marl-copa python3 -B r_evals/mag3_field_20261217/compare.py --tag tr_A_mag3 --seeds 1001 1003 1005
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from dycon_mag3.install import install
install()
from dycon_mag3 import agent as m3  # noqa: E402

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cmp2', 'r_evals/mag2_field_20261214/compare.py')
cmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp)
CORR_BAR, S5_BAR = 0.8, 134.1
_parts = m3.Mag3Agent.parts


def parts_hook(self, st, M, u, cov, own, hold, c_raw, T_r):
    p = _parts(self, st, M, u, cov, own, hold, c_raw, T_r)
    cmp.cap.update(p=p, M=M)
    return p


m3.Mag3Agent.parts = parts_hook


def s5_mean(run):
    """Mean S5 reward of the newest best_val final evaluation of one seed (None if missing)."""
    files = sorted(glob.glob(str(run / 'evals' / 'S5_best_*' / 'eval.json')))
    return json.loads(Path(files[-1]).read_text())['metrics']['reward']['mean'] if files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results_mag3')
    ap.add_argument('--tag', default='tr_A_mag3')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1001, 1003, 1005])
    ap.add_argument('--n_ep', type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(2)
    res, corr, s5 = {}, [], []
    for seed in a.seeds:
        run = Path(a.root) / a.tag / 'dycon' / ('seed%d' % seed)
        cfg, ag = cmp.load_agent(run, False)
        rows, shots = [], dict(eps=[])
        with cmp.isolated_rng(), torch.no_grad():
            for sc in cmp.load_set('S5')[:a.n_ep]:
                cmp.episode(cfg, ag, sc, rows, shots)
        cmp.returns(rows, shots['eps'])
        res[seed] = cmp.summarise(rows)
        res[seed]['S5_reward'] = s5_mean(run)
        cmp.figure(ag, shots, seed, HERE / ('field_seed%d.png' % seed))
        c = (res[seed].get('all') or {}).get('option_corr')
        corr.append(float('nan') if c is None else c)
        s5.append(float('nan') if res[seed]['S5_reward'] is None else res[seed]['S5_reward'])
        print(seed, json.dumps(res[seed]), flush=True)
    c_mean, r_mean = float(np.mean(corr)), float(np.mean(s5))
    ok = bool(c_mean >= CORR_BAR and r_mean >= S5_BAR)               # NaN (missing) fails both comparisons
    dec = dict(decision='PASS' if ok else 'STOP', field_corr_mean=c_mean, S5_mean=r_mean,
               bars=dict(field_corr=CORR_BAR, S5=S5_BAR), seeds=a.seeds, tag=a.tag)
    (HERE / 'metrics.json').write_text(json.dumps(res, indent=1))
    (HERE / 'decision.json').write_text(json.dumps(dec, indent=1))
    print('MAG3 %s field_corr %.3f (bar %.1f) S5 %.1f (bar %.1f)' % (dec['decision'], c_mean, CORR_BAR, r_mean, S5_BAR),
          flush=True)


if __name__ == '__main__':
    main()
