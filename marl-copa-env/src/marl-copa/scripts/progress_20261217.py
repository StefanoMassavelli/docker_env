"""One-line progress of the campaign 2026-12-17 (user 2026-12-16: daily at 07:00, 13:00, 00:00).

    python3 scripts/progress_20261217.py      ->  "Campaign 18 % · now Mag3 stage 1, 62 %"

Share of TRAINING steps done (evaluations are short and not counted) over every block of scripts/chain_20261217.sh, in
order. Mag3 stage 2 counts only while the Mag3 decision is pending or PASS (a STOP removes it from the total).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = 7_499_400
S6 = (1001, 1003, 1005, 1007, 1009, 1011)
BLOCKS = [('Mag3 stage 1', 'results_mag3/tr_A_mag3', (1001, 1003, 1005)),
          ('Mag3 stage 2', 'results_mag3/+mag3A', (1007, 1009, 1011, 1013, 1015, 1017, 1019, 1021, 1023))]
BLOCKS += [('v4.2 %s' % a, 'results_v42/tr_A_v42_%s' % a, S6) for a in
           ('noCons', 'lmerge', 'noMap', 'K5', 'job0', 'job2', 'job3', 'pred0', 'pred2', 'pred3', 'int0', 'int2', 'int3')]


def seed_steps(run):
    if (run / 'completed.json').exists():
        return STEPS
    try:
        return min(STEPS, int(json.loads((run / 'progress.json').read_text())['step']))
    except (OSError, ValueError, KeyError):
        return 0


def main():
    log = (ROOT / 'results_v42' / 'chain_20261217.log')
    text = log.read_text(errors='replace') if log.exists() else ''
    stop = 'MAG3 STOP' in text
    done_all, total, now = 0, 0, None
    for name, path, seeds in BLOCKS:
        if stop and name == 'Mag3 stage 2':
            continue
        d = ROOT / path / 'dycon'
        done = sum(seed_steps(d / ('seed%d' % s)) for s in seeds)
        done_all += done
        total += STEPS * len(seeds)
        if now is None and done < STEPS * len(seeds):
            now = (name, 100.0 * done / (STEPS * len(seeds)))
    head = 'Campaign %d %%' % round(100.0 * done_all / total)
    if '=== all done chain_20261217' in text:
        print(head + ' · finished')
    elif now:
        print('%s · now %s, %d %%' % (head, now[0], round(now[1])))
    else:
        print(head + ' · evaluations / summary')


if __name__ == '__main__':
    main()
