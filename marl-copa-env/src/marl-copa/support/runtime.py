"""Execute the unchanged public main with external configuration/logging adapters."""
import argparse
import hashlib
import json
import os
import pickle
import random
import signal
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import yaml
from .common import METHODS, atomic_json, timestamp, verify_experiment
from .config import native_settings
from .logging import ExperimentLogger

class VecEnv:
    """Only the Baselines base interface used by the author's env wrappers."""
    def __init__(self, num_envs, observation_space, action_space):
        """Store the vectorised-environment shape like ``baselines.common.vec_env.VecEnv``.

        Args:
            num_envs: Number of parallel environments.
            observation_space: Gym observation space of one environment.
            action_space: Gym action space of one environment.
        """
        self.num_envs = num_envs
        self.observation_space = observation_space
        self.action_space = action_space
        self.closed = False

    def step(self, actions):
        """Synchronous step: send the actions, then wait for all results."""
        self.step_async(actions)
        return self.step_wait()


class CloudpickleWrapper:
    """Pickle helper so environment factories (closures) reach subprocess workers.

    Mirrors ``baselines.common.vec_env.CloudpickleWrapper``: ``cloudpickle`` can
    serialise lambdas and closures that the standard pickle module cannot.
    """
    def __init__(self, value):
        """Wrap ``value`` (typically an environment factory function)."""
        self.x = value

    def __getstate__(self):
        """Serialise the wrapped value with cloudpickle."""
        import cloudpickle
        return cloudpickle.dumps(self.x)

    def __setstate__(self, value):
        """Restore the wrapped value from cloudpickle bytes."""
        self.x = pickle.loads(value)


def install_baselines_interface():
    """Register a minimal in-memory ``baselines`` package in ``sys.modules``.

    The author's ``env_wrappers.py`` imports ``VecEnv`` and ``CloudpickleWrapper``
    from OpenAI Baselines; providing just those two avoids installing Baselines.
    """
    # Do not install or replace system packages. The author imports just these
    # two interfaces; rollout, stepping and reset remain in the author file.
    package = types.ModuleType('baselines')
    package.__path__ = []
    common = types.ModuleType('baselines.common')
    common.__path__ = []
    vec = types.ModuleType('baselines.common.vec_env')
    vec.VecEnv = VecEnv
    vec.CloudpickleWrapper = CloudpickleWrapper
    package.common = common
    common.vec_env = vec
    sys.modules.update({'baselines': package, 'baselines.common': common,
                        'baselines.common.vec_env': vec})


def parameter_fingerprint(module):
    """Return a SHA-256 over all parameter names and values of a torch module.

    Args:
        module: Any ``torch.nn.Module``.

    Returns:
        Hex digest; equal digests mean bit-identical parameters.
    """
    result = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def main(args=None):
    """Run one training job (``python -m support runtime``) for a method and seed.

    The author's ``main.py`` is imported from the experiment's frozen source and
    executed unmodified. Only a few hooks are swapped in from outside: the
    config, output paths, the scalar logger, a learner wrapper (status and live
    GIF renderer) and an environment registry for clean shutdown. Progress is
    written to ``runtime.json``; ``completed.json`` marks a successful run.

    Args:
        args: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--method', choices=list(METHODS), required=True)
    parser.add_argument('--seed', type=int, required=True)
    options = parser.parse_args(args)
    experiment = options.experiment.resolve()
    manifest = json.loads((experiment / 'manifest.json').read_text())
    verify_experiment(experiment, manifest, support=True)
    settings = manifest['config']
    source = experiment / 'source'
    job = next(j for j in manifest['jobs'] if j['condition'] == options.method and j['seed'] == options.seed)
    run_dir, checkpoints = Path(job['run_dir']), Path(job['directory'])
    run_dir.mkdir(parents=True, exist_ok=False)
    # Private working directory: the author's code reads config/default.yaml and
    # test.npy relative to the current directory.
    work = run_dir / 'work'
    (work / 'config').mkdir(parents=True)
    native = native_settings(settings, source)
    native.update(method=METHODS[options.method], seed=options.seed)
    (work / 'config/default.yaml').write_text(yaml.safe_dump(native))
    (work / 'test.npy').symlink_to(source / 'test.npy')
    os.chdir(work)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    sys.path.insert(1, str(source / 'multiagent-particle-envs'))
    # The author's Config parses sys.argv, so present exactly the native flags.
    sys.argv = [str(source / 'main.py'), '--method', native['method'], '--seed', str(options.seed),
                '--vi_lambda', str(native['vi_lambda']), '--agent_hidden_dim', str(native['agent_hidden_dim']),
                '--env_name', 'mpe84']
    install_baselines_interface()
    import main as author
    configuration = author.Config()  # Keep the author's batch adjustment exactly once.
    # Seed every generator once, after Config, exactly like a native run.
    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    torch.cuda.manual_seed_all(options.seed)
    torch.set_num_threads(1)
    # From now on the author's run() receives this already-built configuration.
    author.Config = lambda: configuration
    started_clock = time.monotonic()
    state = dict(status='starting', started_at=timestamp(), condition=options.method, seed=options.seed,
                 environment_steps=0, learner_updates=0,
                 source_commit=manifest['source_commit'], author_source_unmodified=True,
                 effective_batch_size=configuration.batch_size, logging_backend=settings['logging']['backend'],
                 runtime_adapters=['Config input', 'Baselines base interface', 'Parent RNG seeding',
                                   'One CPU thread', 'Output paths', 'Common scalar logger and metadata',
                                   'Live dashboard renderer process'])
    environments, writers, learners, renderer = [], [], [], []
    # Lists (not plain variables) so the nested hooks below can append to them.
    def live_coach(learner):
        """Return the learner's coach network, or None for methods without a coach."""
        return getattr(learner, 'coach', None) if getattr(configuration, 'has_coach', False) else None
    succeeded = False
    def save_state():
        """Write the current run state (plus elapsed time) to runtime.json."""
        state['elapsed_seconds'] = time.monotonic() - started_clock
        atomic_json(run_dir / 'runtime.json', state)
    def prerun(config):
        """Replacement for the author's ``prerun``: create the output directories.

        Returns:
            ``(checkpoint_dir, log_dir)`` as the author's code expects.
        """
        checkpoints.mkdir()
        logs = run_dir / 'logs'
        logs.mkdir()
        return checkpoints, logs
    author.prerun = prerun
    original_update = author.update_config
    def update_config(env, config):
        """Run the author's ``update_config``, then record the final configuration."""
        original_update(env, config)
        for path in (Path(job['config_path']), checkpoints / 'config.yaml'):
            path.write_text(yaml.safe_dump(vars(config), sort_keys=True))
        state.update(status='running', python=sys.version.split()[0], pytorch=torch.__version__,
                     cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                     deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
        save_state()
    author.update_config = update_config
    original_factory = author.make_parallel_env
    def make_parallel_env(*args, **kwargs):
        """Create the author's parallel environments and remember them for cleanup."""
        env = original_factory(*args, **kwargs)
        environments.append(env)
        return env
    author.make_parallel_env = make_parallel_env
    class RecordedLogger(ExperimentLogger):
        """The author's ``SummaryWriter``, redirected to :class:`ExperimentLogger`.

        Besides logging, it updates runtime.json and feeds the live renderer.
        """
        def __init__(self, log_dir):
            """Open the run's logger; ``log_dir`` from the author is ignored."""
            super().__init__(settings['logging'], run_dir,
                dict(vars(configuration), condition=options.method, source_commit=manifest['source_commit'],
                     experiment=experiment.name), experiment.name,
                '{}-seed{}'.format(options.method, options.seed))
            writers.append(self)
            self.last_progress = -float('inf')
        def add_scalar(self, tag, scalar_value, global_step):
            """Log a scalar, then refresh progress state and offer weights to the renderer.

            Args:
                tag: Metric name.
                scalar_value: Metric value.
                global_step: Environment steps so far.
            """
            super().add_scalar(tag, scalar_value, global_step)
            # Hand the live renderer fresh weights only when it asks for them.
            if renderer and learners:
                try:
                    renderer[0].offer(global_step, learners[-1].mac, live_coach(learners[-1]))
                except Exception:
                    pass
            # Keep terminal progress responsive within long rollouts without
            # writing metadata on every fast optimizer update.
            now = time.monotonic()
            if tag == 'reward' or (tag == 'q_loss' and (learners[-1].t == 1 or now - self.last_progress >= 1)):
                state.update(environment_steps=int(global_step),
                             learner_updates=learners[-1].t, updated_at=timestamp())
                if tag == 'reward':
                    state['last_reward'] = float(scalar_value)
                save_state()
                self.last_progress = now
    author.SummaryWriter = RecordedLogger
    original_learner = author.QLearner
    class RecordedLearner(original_learner):
        """The author's ``QLearner`` with run-state bookkeeping and the live GIF renderer."""
        def __init__(self, *args, **kwargs):
            """Build the learner, start the dashboard renderer and fingerprint initial weights."""
            super().__init__(*args, **kwargs)
            learners.append(self)
            if not renderer:
                # Live dashboard GIFs run in their own process; failure must never stop training.
                try:
                    from .live_render import start_live_renderer
                    gif = settings.get('evaluation', {}).get('gif', {})
                    renderer.append(start_live_renderer(
                        configuration, experiment, '{}-seed{}'.format(options.method, options.seed),
                        fps=gif.get('fps', 12), archive_every=gif.get('archive_every_steps', 100000)))
                except Exception:
                    import traceback
                    print('[dashboard] live renderer could not start:', file=sys.stderr, flush=True)
                    traceback.print_exc()
            state['initial_parameters_sha256'] = {
                name: parameter_fingerprint(getattr(self, name))
                for name in ('mac', 'mixer', 'coach', 'vi') if hasattr(self, name)}
            save_state()
        def save_models(self, path):
            """Save checkpoints as the author does and record when it happened."""
            result = super().save_models(path)
            state.update(last_checkpoint_at=timestamp(), checkpoint_updates=self.t)
            save_state()
            return result
    author.QLearner = RecordedLearner
    def terminate(signum, frame):
        """Turn SIGTERM into KeyboardInterrupt so cleanup and status updates still run."""
        raise KeyboardInterrupt('Training interrupted by signal ' + str(signum))
    signal.signal(signal.SIGTERM, terminate)
    save_state()
    try:
        author.run()
        state.update(status='completed', finished_at=timestamp())
        succeeded = True
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=repr(error), finished_at=timestamp())
        raise
    finally:
        cleanup_errors = []
        # Final policy render (and archive), then stop the renderer before other cleanup.
        if renderer and learners:
            try:
                renderer[0].close(state.get('environment_steps', 0), learners[-1].mac, live_coach(learners[-1]))
            except Exception:
                import traceback
                traceback.print_exc()
        try:
            verify_experiment(experiment, manifest, support=True)
            state['author_source_unchanged_at_exit'] = True
        except BaseException as error:
            state['author_source_unchanged_at_exit'] = False
            cleanup_errors.append(repr(error))
        # Close environments first, so a cleanup/provenance failure also marks W&B failed.
        for resource in environments + writers:
            try:
                if isinstance(resource, ExperimentLogger):
                    resource.close(exit_code=0 if succeeded and not cleanup_errors else 1)
                else:
                    resource.close()
            except BaseException as error:
                cleanup_errors.append(repr(error))
        if cleanup_errors:
            state.update(status='failed', cleanup_errors=cleanup_errors)
        save_state()
        if cleanup_errors:
            raise RuntimeError('Training cleanup/provenance check failed: ' + '; '.join(cleanup_errors))
    if succeeded:
        atomic_json(run_dir / 'completed.json', state)
        print('TRAINING_COMPLETE', options.method, options.seed, state['environment_steps'], flush=True)
