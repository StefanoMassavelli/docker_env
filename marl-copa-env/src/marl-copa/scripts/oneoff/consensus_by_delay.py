"""Does the consensus pay when messages arrive without delay? (report Part 7.3.2; 2026-12-27)

From the stored S5 evaluations (``episodes.csv``, all seeds): reward and job-conflict rate (M3, share of comparisons in which two
neighbours hold different jobs for the same agent) per message delay, and paired differences between runs on their common seeds.

    python3 -B scripts/oneoff/consensus_by_delay.py      (container, a few seconds)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dycon import paths   # noqa: E402

DELAYS = (0, 1, 2)
RUNS = ('+v4A_std', '+v4A_noCons', 'tr_A_v42', 'tr_A_v42_noCons', 'tr_A_v42_K5', 'tr_A_v42_noPred', 'tr_A_v43')
PAIRS = (('+v4A_std', '+v4A_noCons'), ('tr_A_v42', 'tr_A_v42_noCons'), ('tr_A_v42_K5', 'tr_A_v42_noCons'),
         ('tr_A_v43', 'tr_A_v42_noCons'), ('tr_A_v43', 'tr_A_v42'))


def load(tag):
    """``{seed: [episodes, (delay, reward, conflict rate)]}``."""
    num = lambda x: float(x) if x not in ('', 'nan') else np.nan   # noqa: E731
    out = {}
    for sd in sorted(paths.find_run(tag).glob('dycon/seed*')):
        files = sorted(sd.glob('evals/S5_best_*/episodes.csv'))
        if files:
            with files[-1].open() as f:
                out[int(sd.name[4:])] = np.array([[num(r[k]) for k in ('delay', 'M1_reward', 'M3_conflict_rate')]
                                                  for r in csv.DictReader(f)])
    return out


def mean(ep, d, col):
    return np.nanmean(ep[ep[:, 0] == d, col])


data = {t: load(t) for t in RUNS}
one = next(iter(data['tr_A_v42'].values()))
print('S5 episodes per seed with delay 0 / 1 / 2:', ' / '.join(str(int((one[:, 0] == d).sum())) for d in DELAYS))
print('\n%-18s %5s  %s' % ('run', 'seeds', 'job-conflict rate / reward at delay 0, 1, 2'))
for t, seeds in data.items():
    cells = ['%.3f / %.1f' % tuple(np.mean([mean(ep, d, c) for ep in seeds.values()]) for c in (2, 1)) for d in DELAYS]
    print('%-18s %5d  %s' % (t, len(seeds), '   '.join(cells)))
print('\n%-34s %5s  %s' % ('paired difference in reward', 'seeds', 'at delay 0, 1, 2: mean [95 % interval] (p)'))
for a, b in PAIRS:
    common = sorted(set(data[a]) & set(data[b]))
    cells = []
    for d in DELAYS:
        diff = np.array([mean(data[a][s], d, 1) - mean(data[b][s], d, 1) for s in common])
        half = stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / len(diff) ** .5
        cells.append('%+.1f [%.1f, %.1f] (%.2f)' % (diff.mean(), diff.mean() - half, diff.mean() + half, stats.ttest_1samp(diff, 0)[1]))
    print('%-34s %5d  %s' % (a + ' - ' + b, len(common), '   '.join(cells)))
