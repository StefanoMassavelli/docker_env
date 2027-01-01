"""Evaluation sets with several invaders at the same time: ``S5_inv2`` / ``S5_inv3`` (user request, 2026-11-30).

Usage (inside the container, from /root/marl-copa)::

    python3 -B -m dycon.scenarios_multi_invader            # creates S5_inv2 and S5_inv3 if missing
    python3 -B -m dycon.scenarios_multi_invader --check    # regenerates in memory and compares with the stored files

Each set is the 1000 scenarios of the stored ``S5`` set (same teams, characteristics, resources, invader, channel,
seeds), each with ``extra_invaders``: the start positions of 1 (``S5_inv2``) or 2 (``S5_inv3``) more invaders. They
are drawn with COPA's own invader sampler formula (random angle on the radius-1.42 circle, clipped to the arena) from
a generator seeded by the scenario's ``env_seed`` and the set, so the sets are reproducible. All invaders start at
step 0. ``S5`` itself is untouched; the new sets are written once with their hash in ``MANIFEST.json``
(:func:`dycon.env.scenario.save_set`). Evaluate with ``dycon.evaluate --scenario_set S5_inv3`` (mode A), which sets
``env.n_invaders`` from the set.
"""
import argparse
import copy
import json

import numpy as np

BASE = 'S5'
SETS = {'S5_inv2': 2, 'S5_inv3': 3}
SEED_SALT = 7_400_000            # generator seed = (env_seed, salt + number of invaders)


def invader_start(rng):
    """COPA's ``get_new_invader_position`` with an explicit generator: angle on the 1.42 circle, clipped to +-0.99."""
    th = rng.random() * np.pi * 2
    return [float(v) for v in np.clip(np.array([np.cos(th), np.sin(th)]) * 1.42, -0.99, 0.99)]


def derive(base, n_invaders):
    """The scenarios of ``base`` with ``n_invaders - 1`` extra invader start positions each."""
    out = []
    for sc in base:
        rng = np.random.default_rng([int(sc['env_seed']), SEED_SALT + int(n_invaders)])
        new = copy.deepcopy(sc)
        new['extra_invaders'] = [invader_start(rng) for _ in range(n_invaders - 1)]
        out.append(new)
    return out


def n_invaders_of(scenarios):
    """Invaders of a scenario list (1 + the longest ``extra_invaders``)."""
    return 1 + max((len(sc.get('extra_invaders') or []) for sc in scenarios), default=0)


def set_env_for(cfg, scenarios):
    """Set ``env.n_invaders`` and ``env.scarce`` from a scenario list (every evaluator calls this)."""
    cfg.env.n_invaders = n_invaders_of(scenarios)
    cfg.env.scarce = any(sc.get('resources_on') for sc in scenarios)


def main(argv=None):
    """Create the missing sets (or check the stored ones)."""
    from dycon.env.scenario import SCENARIO_DIR, _encode, load_set, save_set
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='compare the stored sets with a fresh generation')
    args = parser.parse_args(argv)
    base = load_set(BASE)
    for name, k in SETS.items():
        sets = derive(base, k)
        path = SCENARIO_DIR / (name + '.json')
        if args.check:
            same = path.exists() and json.loads(path.read_text()) == json.loads(_encode(sets))
            print('%s: %s' % (name, 'matches' if same else 'DIFFERS or missing'))
        elif path.exists():
            print('%s exists (sets are never regenerated)' % name)
        else:
            save_set(name, sets, generation_seed='%s+invaders%d' % (BASE, k))
            print('%s written: %d scenarios, %d invaders' % (name, len(sets), k))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
