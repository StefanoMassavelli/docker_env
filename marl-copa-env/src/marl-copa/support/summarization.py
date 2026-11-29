"""Quantitative policy performance from saved episode logs; no model/environment imports."""
import argparse
import csv
from pathlib import Path
import numpy as np
from .common import METHODS, atomic_json, digest

# Per-episode metrics that are summarised, and the columns that identify an episode.
METRICS = ('undiscounted_team_return', 'resource_pickups', 'resource_deliveries',
           'defense_successes', 'defense_failures')
KEYS = ('condition', 'environment', 'training_seed', 'episode')


def load_episodes(path, methods=None, seeds=None, environments=None):
    """Read and validate an episode log (``task_metrics.csv``) and filter it.

    Args:
        path: CSV written by the evaluation.
        methods: Methods to keep, or None for all.
        seeds: Training seeds to keep, or None for all.
        environments: Environments to keep, or None for all.

    Returns:
        List of row dicts with integer ids and float metrics.

    Raises:
        ValueError: For malformed, duplicate or unverified rows, or when a
            requested method/seed/environment is absent.
    """
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames and len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError('Duplicate episode log columns')
        missing = set(KEYS + METRICS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError('Missing episode log columns: ' + ', '.join(sorted(missing)))
        episodes, seen = [], set()
        for line, raw in enumerate(reader, 2):
            if None in raw:
                raise ValueError('Too many CSV fields on line ' + str(line))
            row = dict(raw)
            if row['condition'] == 'without_vi':
                row['condition'] = 'copa_without_vi'
            if not row['condition'] or not row['environment']:
                raise ValueError('Missing method/environment on line ' + str(line))
            try:
                for key in ('training_seed', 'episode'):
                    row[key] = int(row[key])
                    if row[key] < 0:
                        raise ValueError('negative identifier')
                for metric in METRICS:
                    value = float(row[metric])
                    if not np.isfinite(value) or (metric != 'undiscounted_team_return'
                            and (value < 0 or not value.is_integer())):
                        raise ValueError('invalid count/return')
                    row[metric] = value
            except (ValueError, TypeError) as error:
                raise ValueError('Invalid episode log value on line {}: {}'.format(line, error)) from error
            for check in ('reward_reconstruction_verified', 'inventory_balance_verified'):
                if check in row and row[check] != 'True':
                    raise ValueError('Unverified episode on line {}: {}'.format(line, check))
            key = tuple(row[k] for k in KEYS)
            if key in seen:
                raise ValueError('Duplicate episode: ' + str(key))
            seen.add(key)
            episodes.append(row)
    selected = [r for r in episodes if (methods is None or r['condition'] in methods)
                and (seeds is None or r['training_seed'] in seeds)
                and (environments is None or r['environment'] in environments)]
    if not selected:
        raise ValueError('No matching episodes')
    for values, field in ((methods, 'condition'), (seeds, 'training_seed'), (environments, 'environment')):
        if values is not None and set(values) - {r[field] for r in selected}:
            raise ValueError('Requested values are missing from episode log: ' + field)
    return selected


def write_csv(path, rows, fields):
    """Write ``rows`` (dicts) to a CSV file with the given column order."""
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_tasks(output, input_path=None, methods=None, seeds=None, environments=None):
    """Keep legacy seed-mean statistics; also pool raw episodes within each method/environment."""
    # Writes three tables to ``output``:
    #   seed_summary.csv           mean per (method, environment, seed)
    #   method_summary.csv         mean/SD across seed means
    #   method_episode_summary.csv statistics over all pooled episodes
    # plus aggregation.json describing inputs and statistical conventions.
    # Returns the method_summary rows.
    output = Path(output)
    input_path = Path(input_path) if input_path is not None else output / 'task_metrics.csv'
    episodes = load_episodes(input_path, methods, seeds, environments)
    # Validate every selected value before creating/writing any output files.
    output.mkdir(parents=True, exist_ok=True)
    fields = list(METRICS) + ['defense_success_rate']
    per_seed = {}
    for row in episodes:
        key = row['condition'], row['environment'], row['training_seed']
        per_seed.setdefault(key, []).append(row)
    seed_rows = []
    for (condition, environment, seed), group in sorted(per_seed.items()):
        for metric in fields:
            if metric == 'defense_success_rate':
                successes = sum(r['defense_successes'] for r in group)
                resolved = successes + sum(r['defense_failures'] for r in group)
                value = successes / resolved if resolved else None
            else:
                value = float(np.mean([r[metric] for r in group]))
            seed_rows.append(dict(condition=condition, environment=environment, training_seed=seed,
                                  metric=metric, value=value, episodes=len(group)))
    write_csv(output / 'seed_summary.csv', seed_rows,
              ['condition', 'environment', 'training_seed', 'metric', 'value', 'episodes'])
    grouped = {}
    for row in seed_rows:
        key = row['condition'], row['environment'], row['metric']
        grouped.setdefault(key, []).append(row)
    method_rows = []
    for (condition, environment, metric), rows in sorted(grouped.items()):
        values = [r['value'] for r in rows if r['value'] is not None]
        method_rows.append(dict(condition=condition, environment=environment, metric=metric,
            n_seeds=len(rows), n_valid_seeds=len(values),
            mean=float(np.mean(values)) if values else None,
            std_across_seed_means_ddof0=float(np.std(values)) if values else None))
    write_csv(output / 'method_summary.csv', method_rows,
              ['condition', 'environment', 'metric', 'n_seeds', 'n_valid_seeds', 'mean', 'std_across_seed_means_ddof0'])
    pooled = {}
    for row in episodes:
        pooled.setdefault((row['condition'], row['environment']), []).append(row)
    episode_rows = []
    for (condition, environment), group in sorted(pooled.items()):
        counts = {seed: sum(r['training_seed'] == seed for r in group)
                  for seed in sorted({r['training_seed'] for r in group})}
        for metric in METRICS:
            values = [r[metric] for r in group]
            seed_means = [float(np.mean([r[metric] for r in group if r['training_seed'] == seed]))
                          for seed in counts]
            episode_rows.append(dict(condition=condition, environment=environment, metric=metric,
                n_seeds=len(counts), total_episodes=len(values),
                min_episodes_per_seed=min(counts.values()), max_episodes_per_seed=max(counts.values()),
                mean=float(np.mean(values)), std_across_episodes_ddof0=float(np.std(values)),
                mean_of_seed_means=float(np.mean(seed_means)),
                std_across_seed_means_ddof0=float(np.std(seed_means))))
    write_csv(output / 'method_episode_summary.csv', episode_rows,
              ['condition', 'environment', 'metric', 'n_seeds', 'total_episodes',
               'min_episodes_per_seed', 'max_episodes_per_seed', 'mean', 'std_across_episodes_ddof0',
               'mean_of_seed_means', 'std_across_seed_means_ddof0'])
    atomic_json(output / 'aggregation.json', dict(input=str(input_path.resolve()), input_sha256=digest(input_path),
        selected_methods=sorted({r['condition'] for r in episodes}),
        selected_seeds=sorted({r['training_seed'] for r in episodes}),
        selected_environments=sorted({r['environment'] for r in episodes}),
        episodes_per_method_environment_seed=[dict(condition=c, environment=e, training_seed=s, episodes=len(rows))
            for (c, e, s), rows in sorted(per_seed.items())], ddof=0,
        episode_statistics='Pool all episode values within each method/environment. Each episode has equal weight.',
        seed_statistics='Average episodes within each training seed, then give each seed mean equal weight.',
        defense_success_rate='Existing method_summary uses captures/(captures+breaches) per seed, then averages seeds. '
                             'It is excluded from pooled count statistics.',
        standard_deviation='Population standard deviation (ddof=0), not standard error or confidence interval.'))
    return method_rows


def main(arguments=None):
    """Command-line entry point of ``python -m support summarize``.

    Args:
        arguments: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--evaluation', type=Path, help='Directory containing task_metrics.csv')
    source.add_argument('--input', type=Path, help='Episode task_metrics.csv; source models are not required')
    parser.add_argument('--output', type=Path, help='Defaults to <input directory>/statistics')
    parser.add_argument('--methods', nargs='+', choices=list(METHODS))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--environments', nargs='+')
    args = parser.parse_args(arguments)
    path = args.input.resolve() if args.input else args.evaluation.resolve() / 'task_metrics.csv'
    output = args.output.resolve() if args.output else path.parent / 'statistics'
    summarize_tasks(output, path, args.methods, args.seeds, args.environments)
    with (output / 'method_episode_summary.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['metric'] in ('resource_pickups', 'resource_deliveries', 'defense_successes'):
                print('{} / {} / {}: {:.4f} +/- {:.4f} (episodes={}, seeds={}; SD across episodes)'.format(
                    row['condition'], row['environment'], row['metric'], float(row['mean']),
                    float(row['std_across_episodes_ddof0']), row['total_episodes'], row['n_seeds']))
    print('STATISTICS_COMPLETE', output)
    return 0
