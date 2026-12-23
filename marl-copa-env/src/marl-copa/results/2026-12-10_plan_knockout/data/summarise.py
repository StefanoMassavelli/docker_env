"""Summarise the plan knockouts: per seed, the S5 reward of the knockout vs the normal evaluation of the same
checkpoint (paired), mean change, paired t-test over seeds. Writes knockout_summary.txt next to this file."""
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
RUNS = {'v5_FL': 'results_v5/tr_A_v5_fl', 'v4_std': 'results_v4/+v4A_std'}
SEEDS = [1001, 1003, 1005, 1007, 1009, 1011]
KEYS = [('reward', 'M1_reward'), ('caught', 'M2_caught'), ('breaches', 'M2_breaches'), ('delivered', 'M2_delivered')]


def base(root, s):
    f = sorted(glob.glob(str(ROOT / root / 'dycon' / ('seed%d' % s) / 'evals' / 'S5_best_*' / 'eval.json')))[-1]
    m = json.loads(Path(f).read_text())['metrics']
    return dict(reward=m['reward']['mean'], caught=m['defenses_succeeded']['mean'], breaches=m['defenses_failed']['mean'],
                delivered=m['deliveries']['mean'])


def knock(label, k, s):
    f = D / label / k / ('seed%d' % s) / 'summary.json'
    if not f.exists():
        return None
    m = json.loads(f.read_text())['sets']['S5']
    return {name: m[key]['mean'] for name, key in KEYS}


lines = ['Plan knockouts at test time (S5, 1000 episodes, best_val; seeds %s)' % ' '.join(map(str, SEEDS)),
         'tau = 0: target features zeroed at the Q-head; z uniform: plan vector = 1/m in the Q-head and the GRU input.',
         'Change = knockout - normal evaluation of the same checkpoint (paired by seed); paired t-test over seeds.', '']
for label, root in RUNS.items():
    b = {s: base(root, s) for s in SEEDS}
    lines.append('## %s (%s)   normal reward per seed: %s   mean %.1f' % (
        label, root, '  '.join('%d: %.1f' % (s, b[s]['reward']) for s in SEEDS), np.mean([b[s]['reward'] for s in SEEDS])))
    lines.append('%-6s %-28s %10s %16s %10s %8s %9s %9s' % ('knock', 'per-seed change', 'mean', 'change (p)', '% of base',
                                                         'caught', 'breaches', 'deliv.'))
    for k in ('tau', 'z', 'both'):
        kk = {s: knock(label, k, s) for s in SEEDS}
        have = [s for s in SEEDS if kk[s]]
        if not have:
            continue
        d = np.array([kk[s]['reward'] - b[s]['reward'] for s in have])
        p = stats.ttest_1samp(d, 0.0).pvalue if len(d) > 1 else float('nan')
        mean_k = np.mean([kk[s]['reward'] for s in have])
        mean_b = np.mean([b[s]['reward'] for s in have])
        dc = np.mean([kk[s]['caught'] - b[s]['caught'] for s in have])
        db = np.mean([kk[s]['breaches'] - b[s]['breaches'] for s in have])
        dd = np.mean([kk[s]['delivered'] - b[s]['delivered'] for s in have])
        lines.append('%-6s %-28s %10.1f %8.1f (%.3f) %9.0f%% %+8.2f %+9.2f %+9.2f' % (
            k, ' '.join('%+.0f' % x for x in d), mean_k, d.mean(), p, 100 * (mean_k / mean_b - 1), dc, db, dd))
    lines.append('')
check = D / 'v5_FL' / 'none' / 'seed1003' / 'summary.json'
if check.exists():
    r = json.loads(check.read_text())['sets']['S5']['M1_reward']['mean']
    lines.append('Check: v5_FL seed1003 without knockout through dycon5.evaluate = %.2f (final_eval: %.2f)' % (
        r, base(RUNS['v5_FL'], 1003)['reward']))
(D / 'knockout_summary.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
