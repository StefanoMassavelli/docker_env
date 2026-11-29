"""Generate the stored scenario sets ONCE (Val + test sets) and record their hashes.

Usage::

    python3 -B -m dycon.generate_scenarios            # all sets of the config
    python3 -B -m dycon.generate_scenarios --sets val S5

Rules (user specification):

* every set is generated once with its fixed ``generation_seed`` and saved to
  ``dycon/scenarios/<set>.json``; existing files are never overwritten;
* ``MANIFEST.json`` stores the SHA-256 of every file, verified on every load;
* no seed stored in a scenario may coincide with a training seed or a
  rollout-worker seed (``seed + 1000 * rank``) - checked here and in the tests;
* set sizes must match the config (Val 200, test sets 1000).
"""
import argparse

from dycon.config import load
from dycon.env.scenario import SCENARIO_DIR, generate_set, save_set, scenario_seeds, training_seeds


def main(argv=None):
    """Generate the requested sets; returns 0 on success."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sets', nargs='+', help='subset of scenario_sets (default: all)')
    parser.add_argument('--directory', default=str(SCENARIO_DIR))
    args = parser.parse_args(argv)
    cfg = load()
    names = args.sets or list(cfg.scenario_sets)
    forbidden = training_seeds(cfg)
    for name in names:
        spec = cfg.scenario_sets[name]
        if spec.generation_seed in forbidden:
            raise ValueError('generation_seed of {} collides with a training seed'.format(name))
        scenarios = generate_set(cfg, name)
        clash = scenario_seeds(scenarios) & forbidden
        if clash:
            raise ValueError('Set {} contains training seeds {}'.format(name, sorted(clash)[:5]))
        if len(scenarios) != spec.size:
            raise ValueError('Set {} has {} scenarios, expected {}'.format(name, len(scenarios), spec.size))
        path = save_set(name, scenarios, args.directory, spec.generation_seed)
        n_events = sum(len(s['events']) for s in scenarios)
        print('generated {:6s} {:5d} scenarios, {:5d} composition events -> {}'.format(
            name, len(scenarios), n_events, path), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
