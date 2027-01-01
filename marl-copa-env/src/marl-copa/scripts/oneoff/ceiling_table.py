#!/usr/bin/env python3
"""Tables of the ceiling test (scripts/oneoff/ceiling_test.py), from results/2027-01-01_ceiling/data.

    python3 -B scripts/oneoff/ceiling_table.py [--out results/2027-01-01_ceiling/data/table.txt]

1. Scripted robots: what a plan is worth, and what agreeing is worth (maps_go - greedy_go, all_go - all_greedy_go).
2. Trained robots with a central plan against the same robots on their own (same seeds, same first 300 episodes, paired t-test).
3. Trained robots with and without their consensus on every map (Welch, all seeds).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

DATA = Path(__file__).resolve().parents[2] / 'results/2027-01-01_ceiling/data'
MAPS = ('S5', 'S5_inv2', 'S5_inv3', 'S5_scarce', 'S5_scarce_inv2', 'S5_scarce_inv3')
OWN = {'tr_A_v42': '+v42A', 'tr_A_v4': '+v4A_std'}            # the same policies under their 12-seed name


def rewards(planner, run, m, n=None):
    """``{seed: mean reward}`` of the first ``n`` episodes."""
    out = {}
    for f in sorted((DATA / planner / run).glob('seed*_%s/episodes.csv' % m)):
        r = [float(x['M1_reward']) for x in csv.DictReader(f.open())]
        if n is None or len(r) >= n:
            out[int(f.parent.name[4:8])] = float(np.mean(r[:n]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out')
    a = ap.parse_args()
    L = ['1. Scripted robots that walk straight to their target (mean reward)', '',
         '%-16s %8s %8s %9s | %10s %8s %9s' % ('map', 'alone', 'agreed', 'gain', 'alone,all', 'agr.,all', 'gain')]
    for m in MAPS:
        v = [rewards(p, 'tr_A_v4', m).get(1001, np.nan) for p in ('greedy_go', 'maps_go', 'all_greedy_go', 'all_go')]
        L.append('%-16s %8.1f %8.1f %+9.1f | %10.1f %8.1f %+9.1f' % (m, v[0], v[1], v[1] - v[0], v[2], v[3], v[3] - v[2]))
    L += ['', '"alone": every robot takes its own best task. "agreed": one plan for all. Left: what the team has seen; right: full view.',
          '', '2. Trained robots that receive a central plan, minus the same robots on their own (300 episodes, paired)', '',
          '%-9s %-16s %5s %8s %20s %20s' % ('run', 'map', 'seeds', 'own', 'plan, team map', 'plan, full view')]
    for run, name in OWN.items():
        for m in MAPS:
            own, cells, n = rewards('self', name, m, 300), [], 0
            for p in ('maps', 'all'):
                x = rewards(p, run, m, 300)
                x.update({s: v for s, v in rewards(p, name, m, 300).items() if s not in x})
                s = sorted(set(x) & set(own))
                n = len(s)
                d = np.array([x[i] - own[i] for i in s])
                cells.append('%+6.1f (p %.3f)' % (d.mean(), stats.ttest_1samp(d, 0).pvalue) if n > 2 else 'n/a')
            L.append('%-9s %-16s %5d %8s %20s %20s' % (run[5:], m, n, '%.1f' % np.mean([own[i] for i in s]) if n else '-', *cells))
    L += ['', '3. Consensus effect of the old versions on every map (1000 episodes, all seeds, Welch)', '',
          '%-9s %-16s %14s %14s %16s' % ('run', 'map', 'with', 'without', 'difference')]
    for with_, without in (('+v42A', 'tr_A_v42_noCons'), ('+v4A_std', '+v4A_noCons')):
        for m in MAPS:
            x, y = list(rewards('self', with_, m).values()), list(rewards('self', without, m).values())
            if len(x) > 2 and len(y) > 2:
                L.append('%-9s %-16s %8.1f (%2d) %9.1f (%2d) %+7.1f (p %.3f)' % (
                    with_[1:5], m, np.mean(x), len(x), np.mean(y), len(y), np.mean(x) - np.mean(y),
                    stats.ttest_ind(x, y, equal_var=False).pvalue))
    text = '\n'.join(L) + '\n'
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == '__main__':
    main()
