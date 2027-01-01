"""Test sets with scarce resources: ``S5_scarce``, ``S5_scarce_inv2``, ``S5_scarce_inv3`` (user, 2027-01-01).

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon.scenarios_scarce            # creates the missing sets
    python3 -B -m dycon.scenarios_scarce --check    # regenerates in memory and compares with the stored files

Each set is ``S5`` / ``S5_inv2`` / ``S5_inv3`` with two more fields per scenario: ``resources_on``, the 4 resource
landmarks that exist (one of each colour plus one of a random colour), and ``return_delay`` = 15 steps between a pick-up
and the return of the resource. The colour is drawn from a generator seeded by the scenario's ``env_seed``, so the three
sets use the same 4 resources. Test only: no training uses them.
"""
import argparse
import copy
import json

import numpy as np

SETS = {'S5_scarce': 'S5', 'S5_scarce_inv2': 'S5_inv2', 'S5_scarce_inv3': 'S5_inv3'}
RETURN_DELAY = 15
SEED_SALT = 7_500_000


def derive(base):
    """The scenarios of ``base`` with 4 resources that come back after :data:`RETURN_DELAY` steps."""
    out = []
    for sc in base:
        extra = int(np.random.default_rng([int(sc['env_seed']), SEED_SALT]).integers(4, 7))   # landmark 4, 5, 6 = red, green, blue
        new = copy.deepcopy(sc)
        new.update(resources_on=[1, 2, 3, extra], return_delay=RETURN_DELAY)
        out.append(new)
    return out


def main(argv=None):
    """Create the missing sets (or check the stored ones)."""
    from dycon.env.scenario import SCENARIO_DIR, _encode, load_set, save_set
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='compare the stored sets with a fresh generation')
    args = parser.parse_args(argv)
    for name, base in SETS.items():
        path = SCENARIO_DIR / (name + '.json')
        if path.exists() and not args.check:
            print('%s exists (sets are never regenerated)' % name)
            continue
        sets = derive(load_set(base))
        if args.check:
            same = path.exists() and json.loads(path.read_text()) == json.loads(_encode(sets))
            print('%s: %s' % (name, 'matches' if same else 'DIFFERS or missing'))
        else:
            save_set(name, sets, generation_seed='%s+scarce' % base)
            print('%s written: %d scenarios' % (name, len(sets)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
