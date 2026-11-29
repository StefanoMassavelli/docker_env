"""Backend-independent plots for new scalar CSVs and existing TensorBoard runs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .common import LABELS, METHODS, atomic_json, digest, read_experiment, select_jobs, verify_experiment

from .summarization import load_episodes

# Colour-blind-friendly (Okabe-Ito) colour per method, shared by all figures.
COLORS = {'copa': '#0072B2', 'copa_without_vi': '#D55E00', 'aqmix': '#009E73', 'aqmix_full': '#CC79A7', 'consensus': '#56B4E9'}


def load_scalars(job):
    """Load all scalar curves of one run.

    Prefers the run's ``metrics.csv``; runs made before the CSV logger existed
    are read from their TensorBoard event files instead.

    Args:
        job: Normalised job dict (``run_dir`` / ``directory``).

    Returns:
        Mapping tag -> list of ``(env_steps, value)`` in increasing step order.

    Raises:
        ValueError: For non-finite or unordered values or a missing reward curve.
    """
    path = Path(job['run_dir']) / 'metrics.csv'
    result = {}
    if path.exists():
        with path.open() as stream:
            for row in csv.DictReader(stream):
                result.setdefault(row['tag'], []).append((int(row['env_steps']), float(row['value'])))
    else:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        accumulator = EventAccumulator(str(Path(job['directory']) / 'logs'), size_guidance={'scalars': 0})
        accumulator.Reload()
        for tag in accumulator.Tags()['scalars']:
            result[tag] = [(int(e.step), float(e.value)) for e in accumulator.Scalars(tag)]
    for tag, rows in result.items():
        values = np.asarray(rows)
        if not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
            raise ValueError('Nonfinite, duplicate or unordered scalar: ' + tag)
    if 'reward' not in result:
        raise ValueError('Missing reward curve: ' + job['run_dir'])
    return result


def aligned(curves):
    """Restrict several curves to the environment steps they all share.

    Args:
        curves: List of ``[(step, value), ...]`` curves (one per seed).

    Returns:
        ``(steps, values)``: shared steps of shape [n_steps] and the values of
        every curve at those steps, shape [n_curves, n_steps]. No interpolation.
    """
    shared = sorted(set.intersection(*(set(step for step, _ in curve) for curve in curves)))
    if not shared:
        raise ValueError('No common environment steps across seeds')
    lookups = [dict(curve) for curve in curves]
    values = np.asarray([[lookup[step] for step in shared] for lookup in lookups])
    return np.asarray(shared), values


def smooth(values, window):
    """Smooth a curve for display with a degree-3 Savitzky-Golay filter.

    Args:
        values: 1-D sequence of values.
        window: Odd window length; 1 disables smoothing. It is shortened for
            short curves, and curves shorter than 5 points are returned as is.

    Returns:
        Numpy array of the same length as ``values``.
    """
    if window == 1:
        return np.asarray(values)
    from scipy.signal import savgol_filter
    window = min(window, len(values) if len(values) % 2 else len(values) - 1)
    return savgol_filter(values, window, 3) if window >= 5 else np.asarray(values)


def save_figure(figure, output, name):
    """Save ``figure`` as ``<name>.png`` and ``<name>.pdf`` in ``output``."""
    for suffix in ('png', 'pdf'):
        figure.savefig(output / (name + '.' + suffix), bbox_inches='tight', dpi=160)


def main(arguments=None):
    """Command-line entry point of ``python -m support plot``.

    Writes training curves (mean +/- SD across seeds and per seed), optimisation
    diagnostics, CSV exports and, if an evaluation is available, the evaluation
    comparison into ``<experiment>/analysis`` (or ``--output``).

    Args:
        arguments: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=list(METHODS))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--evaluation', type=Path, help='Evaluation output; otherwise use evaluation/latest.json when available')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoothing-window', type=int, default=101)
    args = parser.parse_args(arguments)
    if args.smoothing_window < 1 or args.smoothing_window % 2 != 1:
        parser.error('smoothing-window must be a positive odd integer')
    experiment = args.experiment.resolve()
    manifest, jobs = read_experiment(experiment)
    verify_experiment(experiment, manifest)
    jobs = select_jobs(jobs, args.methods, args.seeds)
    output = args.output.resolve() if args.output else experiment / 'analysis'
    output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Figure 1: mean training return per method with a +/- 1 SD band across seeds.
    data = [(j, load_scalars(j)) for j in jobs]
    methods = [m for m in METHODS if any(j['condition'] == m for j in jobs)]
    long_rows, summary_rows = [], []
    figure, axis = plt.subplots(figsize=(9, 5))
    for method in methods:
        group = [(j, s) for j, s in data if j['condition'] == method]
        steps, values = aligned([s['reward'] for _, s in group])
        displayed = np.asarray([smooth(v, args.smoothing_window) for v in values])
        mean, std = displayed.mean(0), displayed.std(0)
        axis.plot(steps, mean, color=COLORS[method], label=LABELS[method] + ' (n={})'.format(len(group)))
        axis.fill_between(steps, mean - std, mean + std, color=COLORS[method], alpha=0.18)
        for step, rawmean, rawstd in zip(steps, values.mean(0), values.std(0)):
            summary_rows.append(dict(condition=method, env_steps=int(step), mean=float(rawmean), std_ddof0=float(rawstd), n_seeds=len(group)))
        for job, scalars in group:
            for tag, curve in scalars.items():
                long_rows += [dict(condition=method, seed=job['seed'], tag=tag, env_steps=step, value=value) for step, value in curve]
    axis.set(xlabel='Environment steps', ylabel='Training return (rolling episode mean)')
    axis.grid(alpha=.25)
    axis.legend()
    save_figure(figure, output, 'training_curves')
    plt.close(figure)
    # Figure 2: one panel per method, one line per seed.
    figure, axes = plt.subplots(len(methods), 1, figsize=(9, 3 * len(methods)), squeeze=False)
    for method, axis in zip(methods, axes[:, 0]):
        for job, scalars in data:
            if job['condition'] == method:
                curve = np.asarray(scalars['reward'])
                axis.plot(curve[:, 0], smooth(curve[:, 1], args.smoothing_window), label='seed {}'.format(job['seed']))
        axis.set(title=LABELS[method], xlabel='Environment steps', ylabel='Training return')
        axis.grid(alpha=.25)
        axis.legend()
    figure.tight_layout()
    save_figure(figure, output, 'training_curves_by_seed')
    plt.close(figure)
    # Figure 3: optimisation diagnostics (whichever of these tags were logged).
    tags = [tag for tag in ('q_loss', 'vi', 'grad_norm', 'im_q_loss') if any(tag in s for _, s in data)]
    if tags:
        figure, axes = plt.subplots(1, len(tags), figsize=(5 * len(tags), 4), squeeze=False)
        for tag, axis in zip(tags, axes[0]):
            for method in methods:
                curves = [s[tag] for j, s in data if j['condition'] == method and tag in s]
                if curves:
                    steps, values = aligned(curves)
                    axis.plot(steps, values.mean(0), color=COLORS[method], label=LABELS[method])
            axis.set(title=tag, xlabel='Environment steps')
            axis.grid(alpha=.25)
            axis.legend(fontsize=8)
        figure.tight_layout()
        save_figure(figure, output, 'optimization_diagnostics')
        plt.close(figure)
    for name, rows, fields in [('training_curves.csv', long_rows, ['condition', 'seed', 'tag', 'env_steps', 'value']),
                               ('training_summary.csv', summary_rows, ['condition', 'env_steps', 'mean', 'std_ddof0', 'n_seeds'])]:
        with (output / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    # Use the explicit --evaluation, else the experiment's latest evaluation.
    evaluation = args.evaluation
    pointer = experiment / 'evaluation/latest.json'
    if evaluation is None and pointer.exists():
        evaluation = Path(json.loads(pointer.read_text())['directory'])
    if evaluation is not None:
        plot_evaluation(Path(evaluation), output, methods, args.seeds)
    atomic_json(output / 'plot_settings.json', dict(source_commit=manifest['source_commit'],
        methods=methods, seeds=sorted({j['seed'] for j in jobs}), smoothing_window=args.smoothing_window,
        plotter_sha256={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
        smoothing='Savitzky-Golay degree 3; automatically shorten for short curves; display only',
        band='Population standard deviation across displayed seed curves (ddof=0)',
        alignment='Intersection of observed environment steps; no interpolation',
        csv='Unsmoothed values; evaluation spread is computed over training-seed means'))
    print('PLOTS_COMPLETE', output)
    return 0


def plot_evaluation(evaluation, output, methods, seeds=None):
    """Bar chart comparing methods per environment for the main task metrics.

    Each bar is the mean over training seeds of the per-seed episode mean; the
    error bar is the SD across those seed means.

    Args:
        evaluation: Evaluation output directory (contains task_metrics.csv).
        output: Directory receiving the figure and evaluation_comparison.csv.
        methods: Methods to include, in display order.
        seeds: Training seeds to include, or None for all.

    Raises:
        ValueError: If no episode matches the selection.
    """
    import matplotlib.pyplot as plt
    # Filter raw episodes before recomputing summaries, so seed selection is respected.
    all_rows = load_episodes(evaluation / 'task_metrics.csv')
    rows = [r for r in all_rows if r['condition'] in methods
            and (seeds is None or r['training_seed'] in seeds)]
    if not rows:
        raise ValueError('No matching evaluation episodes')
    methods = [m for m in methods if any(r['condition'] == m for r in rows)]
    metrics = ['undiscounted_team_return', 'resource_pickups', 'resource_deliveries', 'defense_success_rate']
    environments = list(dict.fromkeys(r['environment'] for r in rows))
    figure, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False)
    exported = []
    for metric, axis in zip(metrics, axes[0]):
        width = .8 / len(methods)
        for index, method in enumerate(methods):
            means, stds = [], []
            for environment in environments:
                group = [r for r in rows if r['condition'] == method and r['environment'] == environment]
                values = []
                for seed in sorted({r['training_seed'] for r in group}):
                    episodes = [r for r in group if r['training_seed'] == seed]
                    # Success rate is a ratio of totals, not a mean of episodes.
                    if metric == 'defense_success_rate':
                        success = sum(int(r['defense_successes']) for r in episodes)
                        resolved = success + sum(int(r['defense_failures']) for r in episodes)
                        if not resolved:
                            continue
                        values.append(success / resolved)
                    else:
                        values.append(float(np.mean([float(r[metric]) for r in episodes])))
                mean, std = (float(np.mean(values)), float(np.std(values))) if values else (None, None)
                means.append(mean if mean is not None else np.nan)
                stds.append(std if std is not None else 0)
                exported.append(dict(condition=method, environment=environment, metric=metric,
                                     n_valid_seeds=len(values), mean=mean, std_across_seed_means_ddof0=std))
            # Place the bars of the methods side by side around each environment tick.
            x = np.arange(len(environments)) - .4 + width * (index + .5)
            valid = np.isfinite(means)
            if valid.any():
                axis.bar(x[valid], np.asarray(means)[valid], width=width, yerr=np.asarray(stds)[valid],
                         label=LABELS[method], color=COLORS[method], capsize=3)
        axis.set_xticks(np.arange(len(environments)))
        axis.set_xticklabels(environments, rotation=20, ha='right')
        axis.set_title(metric)
        axis.grid(axis='y', alpha=.25)
        if metric == 'defense_success_rate':
            axis.set_ylim(0, 1.05)
    axes[0, 0].legend()
    figure.tight_layout()
    save_figure(figure, output, 'evaluation_comparison')
    plt.close(figure)
    with (output / 'evaluation_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['condition', 'environment', 'metric', 'n_valid_seeds', 'mean', 'std_across_seed_means_ddof0'])
        writer.writeheader()
        writer.writerows(exported)
