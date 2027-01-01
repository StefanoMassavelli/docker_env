"""One-line progress of the ablation chain 2026-12-17 (scripts/chain_ablations_20261217.sh; reports at 07:00, 13:00,
00:00).

    python3 scripts/progress_ablations_20261217.py      ->  "Ablations 18 % · now v4.2 noMapMem, 62 %"

Share of TRAINING steps done (evaluations are short and not counted) over every arm of the chain, in order.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = 7_499_400
S6 = (1001, 1003, 1005, 1007, 1009, 1011)
BLOCKS = [('v4.3', 'ablations/v4.3/_reference/data/tr_A_v43', S6)]
BLOCKS += [('v4.4 %s' % a, 'ablations/v4.4/%s/data/tr_A_v44_%s' % (a, a), S6) for a in ('rule', 'learned')]
BLOCKS += [('v4.2 %s' % a, 'ablations/v4.2/%s/data/tr_A_v42_%s' % (a, a), S6) for a in
           ('noGRU', 'noMapMem', 'noMem', 'noPred', 'flatCert', 'noCtxQ', 'vdn')]


def seed_steps(run):
    if (run / 'completed.json').exists():
        return STEPS
    try:
        return min(STEPS, int(json.loads((run / 'progress.json').read_text())['step']))
    except (OSError, ValueError, KeyError):
        return 0


def line(root=ROOT):
    log = root / 'results/2026-12-23_ablation-chain/data/chain_ablations_20261217.log'
    text = log.read_text(errors='replace') if log.exists() else ''
    done_all, total, now = 0, 0, None
    for name, path, seeds in BLOCKS:
        d = root / path / 'dycon'
        done = sum(seed_steps(d / ('seed%d' % s)) for s in seeds)
        done_all += done
        total += STEPS * len(seeds)
        if now is None and done < STEPS * len(seeds):
            now = (name, 100.0 * done / (STEPS * len(seeds)))
    head = 'Ablations %d %%' % round(100.0 * done_all / total)
    if '=== all done chain_ablations_20261217' in text:
        return head + ' · finished'
    if now:
        return '%s · now %s, %d %%' % (head, now[0], round(now[1]))
    return head + ' · evaluations / summary'


if __name__ == '__main__':
    print(line())
