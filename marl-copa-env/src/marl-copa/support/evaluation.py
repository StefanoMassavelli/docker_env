"""Evaluate saved public-code policies, observe task events and optionally record GIFs."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import numpy as np
import torch
import yaml
from .common import METHODS, ENVIRONMENTS, digest, identifier, read_experiment, select_jobs, verify_experiment, atomic_json, require
from .config import DEFAULTS, positive
from .event_metrics import EventMetrics, NativeGif
from .runtime import install_baselines_interface
from .summarization import summarize_tasks


def main(arguments=None):
    """Command-line entry point of ``python -m support evaluate``.

    Runs greedy (epsilon = 0) episodes of every selected trained policy in every
    selected environment, with a fixed evaluation seed, and writes:
    summary.json, episode_returns.csv, task_metrics.csv, events.csv,
    agent_metrics.csv, statistics/ and optional GIFs. Checkpoints and source
    files are verified before and after, so evaluation is provably read-only.

    Args:
        arguments: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--eval-seed', type=int)
    parser.add_argument('--methods', '--conditions', dest='conditions', nargs='+', choices=list(METHODS))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--environments', nargs='+', choices=list(ENVIRONMENTS))
    parser.add_argument('--gifs-per-run', type=int)
    parser.add_argument('--fps', type=float)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(arguments)
    experiment = args.experiment.resolve()
    manifest, jobs = read_experiment(experiment)
    # Command-line values override the experiment's evaluation settings.
    settings = manifest.get('config', DEFAULTS)['evaluation']
    args.episodes = settings['episodes'] if args.episodes is None else args.episodes
    args.eval_seed = settings['seed'] if args.eval_seed is None else args.eval_seed
    args.gifs_per_run = settings['gif']['episodes_per_run'] if args.gifs_per_run is None else args.gifs_per_run
    args.fps = settings['gif']['fps'] if args.fps is None else args.fps
    args.environments = settings['environments'] if args.environments is None else args.environments
    positive(args.episodes, 'episodes', integer=True)
    positive(args.eval_seed, 'eval-seed', integer=True, zero=True)
    positive(args.gifs_per_run, 'gifs-per-run', integer=True, zero=True)
    positive(args.fps, 'fps')
    if args.gifs_per_run > args.episodes or args.fps > 100 or args.eval_seed >= 2**32:
        parser.error('Require gifs <= episodes, fps <= 100 and eval-seed < 2**32')
    if args.gifs_per_run and not os.environ.get('DISPLAY'):
        raise RuntimeError('GIF rendering needs DISPLAY; use scripts/evaluate.sh or xvfb-run -a')
    jobs = select_jobs(jobs, args.conditions, args.seeds)
    source = experiment / 'source'
    verify_experiment(experiment, manifest)
    # Validate every selected checkpoint before writing any output.
    checkpoints = {}
    for job in jobs:
        directory = Path(job['directory'])
        config = yaml.safe_load(Path(job['config_path']).read_text())
        required = ['mac.th'] + (['coach.th'] if config['has_coach'] else [])
        if config['max_steps'] != 145:
            raise ValueError('Resource evaluation currently supports the native 145-step horizon')
        for name in required:
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
        checkpoints.update({str(p): digest(p) for p in directory.glob('*.th')})
    install_baselines_interface()
    output = args.output.resolve() if args.output else experiment / 'evaluation' / identifier('eval')
    output.mkdir(parents=True, exist_ok=False)
    # The author's code reads config/ and test.npy relative to the working directory.
    work = output / 'work'
    work.mkdir()
    for name in ('config', 'test.npy'):
        (work / name).symlink_to(source / name, target_is_directory=name == 'config')
    os.chdir(work)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    sys.path.insert(1, str(source / 'multiagent-particle-envs'))
    from main import update_config, reset_wrapper, step_wrapper
    from environment.env_wrappers import DummyVecEnv
    from environment.mpe84 import make_env
    from environment.mpe84_5 import make_env_5
    from environment.mpe84_6 import make_env_6
    from modules.agent import Agent
    from modules.coach import Coach
    all_factories = {'training_distribution': make_env, 'five_agents': make_env_5, 'six_agents': make_env_6}
    factories = {k: all_factories[k] for k in args.environments}
    torch.set_num_threads(1)
    rows = []
    episode_rows, event_rows = [], []
    now = datetime.now(timezone(timedelta(hours=9)))
    atomic_json(output / 'settings.json', dict(experiment=str(experiment), methods=[j['condition'] for j in jobs],
        episodes=args.episodes, eval_seed=args.eval_seed, environments=args.environments,
        gifs_per_run=args.gifs_per_run, fps=args.fps, checkpoint_sha256=checkpoints,
        configuration_sha256={j['config_path']: digest(Path(j['config_path'])) for j in jobs},
        evaluator_sha256={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}))
    for job in jobs:
        directory = Path(job['directory'])
        for environment_name, factory in factories.items():
            # Identical seeding for every checkpoint/environment pair, so all
            # methods face exactly the same sequence of episodes.
            random.seed(args.eval_seed)
            np.random.seed(args.eval_seed)
            torch.manual_seed(args.eval_seed)
            torch.cuda.manual_seed_all(args.eval_seed)
            config = SimpleNamespace(**yaml.safe_load(Path(job['config_path']).read_text()))
            if args.device is not None:
                config.device = args.device
            def seeded_factory():
                """Create the environment after re-seeding numpy (it samples the task layout)."""
                np.random.seed(args.eval_seed)
                return factory()
            env = DummyVecEnv([seeded_factory])
            try:
                update_config(env, config)
                require(env.envs[0].shared_reward is False, 'Expected original per-agent rewards')
                tracker = EventMetrics(env.envs[0])
                # Rebuild the policy exactly as trained and load its weights strictly.
                mac = Agent(config).to(config.device)
                mac.load_state_dict(torch.load(directory / 'mac.th', map_location=config.device), strict=True)
                mac.eval()
                coach = None
                if config.has_coach:
                    coach = Coach(config).to(config.device)
                    coach.load_state_dict(torch.load(directory / 'coach.th', map_location=config.device), strict=True)
                    coach.eval()
                returns = []
                episode_details = []
                active_counts = set()
                with torch.inference_mode():
                    for episode in range(args.episodes):
                        o, e, c, m, ms = reset_wrapper(env)
                        tracker.reset()
                        # Hash of the whole trajectory: proves identical runs give identical data.
                        trajectory = hashlib.sha256()
                        video = None
                        if episode < args.gifs_per_run:
                            name = '{}-seed{}-{}-episode{}.gif'.format(job['condition'], job['seed'], environment_name, episode)
                            video = NativeGif(output / name, args.fps)
                            video.write(env.envs[0])
                        previous_action = torch.zeros(o.shape[:2], dtype=torch.long, device=config.device)
                        hidden = mac.init_hidden(o.shape[0], o.shape[1])
                        total_return = 0.0
                        # One episode = the fixed 145-step horizon of MPE84.
                        for t in range(config.max_steps):
                            tracker.step = t
                            active_counts.add(int((ms[0].sum(-1) > 0).sum()))
                                # "full" methods observe everything: use the full mask.
                            if 'full' in config.method:
                                m = ms
                            inputs = mac.tensorize(o, e, c, m, ms)
                            if coach is not None and t % config.centralized_every == 0:
                                # The author test_exp uses the mean, rather than
                                # the sampled strategy used during training.
                                _, strategy, _ = coach(inputs[0], inputs[1], inputs[2], inputs[4])
                                active = inputs[4].sum(-1).gt(0).float()
                                # At beta=0, overwriting an exactly equal strategy
                                # also produces the same action as test_exp.
                                mac.set_team_strategy(strategy * active.unsqueeze(-1))
                            actions, hidden = mac.step(*inputs, hidden, previous_action, epsilon=0.0)
                            require(np.isfinite(actions).all() and np.all((actions >= 0) & (actions < 5)), 'Invalid policy actions')
                            require(bool(torch.isfinite(hidden).all()), 'Nonfinite policy hidden state')
                            previous_action = torch.as_tensor(actions, dtype=torch.long, device=config.device)
                            o, e, m, ms, reward, done = step_wrapper(env, actions)
                            require(np.asarray(reward).shape == (1,) and np.isfinite(reward).all(), 'Invalid environment reward')
                            total_return += float(np.asarray(reward)[0])
                            for value in (actions, o, e, c, m, ms, reward):
                                trajectory.update(np.asarray(value, dtype=np.float64).tobytes())
                            if video is not None:
                                video.write(env.envs[0])
                        returns.append(total_return)
                        details = dict(condition=job['condition'], training_seed=job['seed'],
                                       environment=environment_name, episode=episode,
                                       undiscounted_team_return=total_return,
                                       trajectory_sha256=trajectory.hexdigest(), **tracker.finish(total_return))
                        if video is not None:
                            details['video'] = video.close()
                        episode_details.append(details)
                        episode_rows.append(details)
                        for event in tracker.events:
                            event_rows.append(dict(condition=job['condition'], training_seed=job['seed'],
                                environment=environment_name, episode=episode, **event))
                row = dict(condition=job['condition'], method=job['method'], training_seed=job['seed'],
                           environment=environment_name, eval_seed=args.eval_seed, device=config.device,
                           episodes=args.episodes, steps_per_episode=config.max_steps, epsilon=0.0,
                           centralized_every=config.centralized_every,
                           coach_strategy='mean, beta=0' if coach is not None else None,
                           active_agent_counts=sorted(active_counts), returns=returns,
                           episode_metrics=episode_details,
                           mean_return=float(np.mean(returns)), std_across_episodes_ddof0=float(np.std(returns)),
                           checkpoint_directory=str(directory), all_steps_completed=True)
                rows.append(row)
                print(json.dumps({k: row[k] for k in ('condition', 'training_seed', 'environment', 'mean_return', 'active_agent_counts') }), flush=True)
                (output / 'partial_results.json').write_text(json.dumps(rows, indent=2) + '\n')
            finally:
                for viewer in env.envs[0].viewers:
                    if viewer is not None:
                        viewer.close()
                env.close()
    require(all(digest(Path(p)) == expected for p, expected in checkpoints.items()), 'Checkpoint files changed during evaluation')
    verify_experiment(experiment, manifest)
    # Everything below only writes reports from the collected rows.
    report = dict(purpose='Read-only greedy evaluation; assess statistical reliability using episode and training-seed counts.',
                  started_at=now.isoformat(), finished_at=datetime.now(timezone(timedelta(hours=9))).isoformat(),
                  source_commit=manifest['source_commit'], author_source_unchanged=True,
                  checkpoint_files_unchanged=True, checkpoint_files_verified=len(checkpoints),
                  checkpoint_count=len(jobs), environment_count=len(factories), episodes_per_checkpoint_per_environment=args.episodes,
                  total_episodes=sum(r['episodes'] for r in rows), all_checks_passed=True,
                  protocol='Original Agent.step with epsilon=0; original Coach mean at each checkpoint-specified communication interval and beta=0; original environments. Fresh environment and eval seed {} for each checkpoint/environment. No optimizer updates.'.format(args.eval_seed),
                  event_metrics='Wrap the original reward callback and invoke it exactly once. Derive pickup/delivery/capture/breach events from state transitions. Verify event-weighted reward and inventory balance.',
                  defense_success_rate_definition='Captures / (captures + Home breaches); unresolved invaders at episode end are excluded.',
                  reward_definition='Sum the six per-agent rewards at each step, then sum over 145 steps without discounting; average episodic returns.',
                  limitations=['Episode count alone does not replace independent training seeds.', 'Dynamic-agent environment not included: public code never updates num_agents after adding/removing an agent.', 'Original test.npy retained: resource abilities range approximately 0 to 1.'],
                  results=rows)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    with (output / 'episode_returns.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['condition', 'training_seed', 'environment', 'episode', 'undiscounted_team_return'])
        for row in rows:
            for i, value in enumerate(row['returns']):
                writer.writerow([row['condition'], row['training_seed'], row['environment'], i, value])
    with (output / 'task_metrics.csv').open('w', newline='') as stream:
        fields = ['condition', 'training_seed', 'environment', 'episode', 'undiscounted_team_return',
                  'resource_pickups', 'resource_deliveries', 'defense_successes', 'defense_failures',
                  'defense_success_rate', 'resources_carried_at_end', 'invader_unresolved_at_end',
                  'pickup_reward', 'reconstructed_return', 'reward_reconstruction_verified', 'inventory_balance_verified',
                  'trajectory_sha256']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(episode_rows)
    with (output / 'events.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['condition', 'training_seed', 'environment', 'episode',
            'step', 'event', 'agent_id', 'resource_color', 'reward_contribution'])
        writer.writeheader()
        writer.writerows(event_rows)
    with (output / 'agent_metrics.csv').open('w', newline='') as stream:
        fields = ['condition', 'training_seed', 'environment', 'episode', 'agent_id',
                  'pickups', 'deliveries', 'defense_successes',
                  'red_pickups', 'green_pickups', 'blue_pickups',
                  'red_deliveries', 'green_deliveries', 'blue_deliveries']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for episode in episode_rows:
            for agent_id, values in episode['per_agent'].items():
                row = {k: episode[k] for k in ('condition', 'training_seed', 'environment', 'episode')}
                row.update(agent_id=agent_id, **{k: values[k] for k in ('pickups', 'deliveries', 'defense_successes')})
                row.update({color + '_pickups': count for color, count in values['pickups_by_color'].items()})
                row.update({color + '_deliveries': count for color, count in values['deliveries_by_color'].items()})
                writer.writerow(row)
    summarize_tasks(output)
    atomic_json(experiment / 'evaluation/latest.json', dict(directory=str(output), all_checks_passed=True))
    print('EVALUATION_COMPLETE', output, 'episodes', report['total_episodes'], flush=True)
    return 0

