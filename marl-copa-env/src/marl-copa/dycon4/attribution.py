"""Consensus or communication? The report of the v4 campaign (``dycon4/scripts/chain_v4.sh``
(historical; script removed 2026-12-17)), S5, best_val.

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon4.attribution            # default arms (below); prints the report and a one-line verdict

**Training effects** (5 seeds per arm, Welch t-test on the reward). The Q-head of every v4 arm reads
``[h_i; z_i; tau_i]``; what differs is what agent i knew when it built its plan row and target:

=================  ===========================================  =================
arm                trained with                                 tag (default)
=================  ===========================================  =================
full               messages, map sharing, consensus (eps 0.5)    ``tr_A_v4``
no consensus       messages, map sharing; eps 0 and no L_acc     ``tr_A_v4_eps0``
no messages        K = 0 (own map, own plan row only)            ``tr_A_v4_K0``
=================  ===========================================  =================

* consensus effect     = full - no consensus      (the value of AGREEING on the plan)
* communication effect = no consensus - no messages (the value of the SHARED INFORMATION)

**Test-time knockouts** of the full runs (:mod:`dycon4.robustness`): eps0, nomap, eps0_nomap, K0, with v2 next to
them. "Consensus share" = drop(eps0) / drop(K0): how much of the reliance on messages is reliance on the agreement.

**Verdict** (fixed rule, on the training effects; alpha = 0.05):

* consensus effect > 0 significant, and >= the communication effect or
  the communication effect not significant                           -> the gain is now due to CONSENSUS
* communication effect > 0 significant, consensus effect not          -> the gain is still due to COMMUNICATION
* both > 0 significant, communication larger                          -> BOTH, mostly communication
* otherwise                                                           -> NOT SEPARABLE with these seeds
"""
import argparse
import math

from dycon4.compare import seed_means, welch
from dycon4.robustness import drops, mean_drop

ALPHA = 0.05
KNOCKOUTS = ('eps0', 'nomap', 'eps0_nomap', 'K0')


def rewards(tag):
    """Per-seed S5 rewards of the first (only) method of ``tag`` (empty list if not evaluated)."""
    by_method = seed_means(tag)
    if not by_method:
        return []
    seeds = by_method[sorted(by_method)[0]]
    return [m['reward'] for _, m in sorted(seeds.items()) if m.get('reward') is not None]


def mean_std(v):
    """``'m +/- s'``."""
    if not v:
        return '-'
    m = sum(v) / len(v)
    s = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return '%.1f +/- %.1f' % (m, s)


def effect(a, b):
    """``(difference of means, p)`` of a vs b (``(None, None)`` if a side is missing)."""
    if not a or not b:
        return None, None
    return welch(a, b)


def significant(diff, p):
    """True for a positive difference with p < ALPHA."""
    return diff is not None and p is not None and diff > 0 and p < ALPHA


def fmt(diff, p):
    """``'+x.x (p = 0.xxx)'``."""
    if diff is None:
        return 'n/a'
    return '%+.1f%s' % (diff, '' if p is None else ' (p = %.3f)' % p)


def verdict(cons, comm, n):
    """One-line verdict from the consensus / communication effects (see the module docstring)."""
    (dc, pc), (dm, pm) = cons, comm
    if dc is None or dm is None:
        return 'VERDICT: not available yet (the three mode-A arms need a final evaluation).'
    sc, sm = significant(dc, pc), significant(dm, pm)
    nums = 'consensus %s, communication %s, %s seeds per arm' % (fmt(dc, pc), fmt(dm, pm), n)
    if pc is None or pm is None:
        return 'VERDICT: no p-values (scipy missing); ' + nums + '.'
    if sc and (dc >= dm or not sm):
        return 'VERDICT: the gain is now due to CONSENSUS (' + nums + ').'
    if sm and not sc:
        return 'VERDICT: the gain is still due to COMMUNICATION (' + nums + ').'
    if sc and sm:
        return 'VERDICT: BOTH contribute, mostly communication (' + nums + ').'
    return 'VERDICT: NOT SEPARABLE with these seeds (' + nums + ').'


def report(full, no_cons, no_msg, ref, knock_tags):
    """Lines of the report."""
    r = {t: rewards(t) for t in (full, no_cons, no_msg, ref)}
    lines = ['=== Consensus or communication? (S5, best_val; Welch t-test, alpha = %.2f)' % ALPHA, '',
             'Training effects (mode A):',
             '%-30s %-18s %5s %24s' % ('arm', 'tag', 'seeds', 'reward')]
    for name, t in (('full', full), ('no consensus (eps 0, no L_acc)', no_cons), ('no messages (K = 0)', no_msg),
                    ('A-QMIX (reference)', ref)):
        lines.append('%-30s %-18s %5d %24s' % (name, t, len(r[t]), mean_std(r[t])))
    cons = effect(r[full], r[no_cons])
    comm = effect(r[no_cons], r[no_msg])
    lines += ['',
              '  consensus effect      (full - no consensus)        %s' % fmt(*cons),
              '  communication effect  (no consensus - no messages) %s' % fmt(*comm),
              '  total                 (full - no messages)         %s' % fmt(*effect(r[full], r[no_msg])),
              '  full vs A-QMIX                                     %s' % fmt(*effect(r[full], r[ref])),
              '  no consensus vs A-QMIX                             %s' % fmt(*effect(r[no_cons], r[ref])),
              '  no messages vs A-QMIX                              %s' % fmt(*effect(r[no_msg], r[ref])),
              '',
              'Test-time knockouts (reward change of the same policy; mean over seeds, (n) seeds):',
              '%-22s' % 'run' + ''.join('%13s' % k for k in KNOCKOUTS) + '%17s' % 'consensus share']
    for tag in knock_tags:
        by_method = drops(tag, KNOCKOUTS)
        if not by_method:
            lines.append('%-22s  (no S5 best_val evaluation found)' % tag)
            continue
        seeds = by_method[sorted(by_method)[0]]
        cells, means = [], {}
        for k in KNOCKOUTS:
            m, n = mean_drop(seeds, k)
            means[k] = m
            cells.append('%13s' % ('-' if m is None else '%+.1f (%d)' % (m, n)))
        e, k0 = means['eps0'], means['K0']
        share = '%16.0f%%' % (100 * e / k0) if e is not None and k0 not in (None, 0) else '%17s' % '-'
        lines.append('%-22s' % tag + ''.join(cells) + share)
    n = min(len(r[full]), len(r[no_cons]), len(r[no_msg])) if r[full] and r[no_cons] and r[no_msg] else 0
    lines += ['  eps0 = no averaging; nomap = received maps not merged (v4 only); K0 = no messages.',
              '  consensus share = drop(eps0) / drop(K0); v2 mode A: -3.8 / -36.0 = 11 %.', '',
              verdict(cons, comm, n)]
    return lines


def main(argv=None):
    """Print the report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--full', default='tr_A_v4')
    parser.add_argument('--no_consensus', default='tr_A_v4_eps0')
    parser.add_argument('--no_messages', default='tr_A_v4_K0')
    parser.add_argument('--ref', default='tr_AQMIX1')
    parser.add_argument('--knockouts', nargs='+', default=['tr_A_v4', 'tr_Bego_v4', 'tr_A_abl_noplan', 'tr_Bego3'],
                        help='runs whose test-time knockouts are listed (v2 runs for comparison)')
    args = parser.parse_args(argv)
    print('\n'.join(report(args.full, args.no_consensus, args.no_messages, args.ref, args.knockouts)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
