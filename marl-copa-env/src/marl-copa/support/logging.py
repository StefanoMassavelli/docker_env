"""One scalar stream, with local CSV plus selected visualization sinks."""
import contextlib
import csv
import math
import random
import time
from pathlib import Path


@contextlib.contextmanager
def preserve_rng():
    """Context manager that restores all random-number generator states on exit.

    Used around third-party start-up code (TensorBoard, W&B) so that logging
    can never change the random streams, and therefore the results, of training.
    """
    # SDK startup must not consume any of the learner's random-number streams.
    import numpy as np
    import torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


class ExperimentLogger:
    """SummaryWriter-compatible interface used by the unmodified public learner."""
    def __init__(self, settings, run_dir, metadata, group, name):
        """Open the metric sinks for one training run.

        Args:
            settings: The ``logging`` section of the user configuration.
            run_dir: Run directory; ``metrics.csv`` (always), ``tensorboard/``
                and/or ``wandb/`` are created inside it.
            metadata: Run description stored as the W&B config.
            group: W&B group name (the experiment name).
            name: W&B run name, e.g. ``consensus-seed1000``.

        Raises:
            ValueError: For an unknown backend.
        """
        self.writer = self.run = self.stream = None
        self.closed = False
        self.metrics, self.step, self.last_steps = {}, None, {}
        self.flush_secs = settings['flush_secs']
        self.last_flush = time.monotonic()
        run_dir = Path(run_dir)
        backend = settings['backend']
        if backend not in ('tensorboard', 'wandb', 'both'):
            raise ValueError('Unknown logging backend: ' + str(backend))
        try:
            # 'x' mode: refuse to overwrite the metrics of an existing run.
            self.stream = (run_dir / 'metrics.csv').open('x', newline='')
            self.csv = csv.writer(self.stream)
            self.csv.writerow(['env_steps', 'tag', 'value'])
            with preserve_rng():
                if backend in ('tensorboard', 'both'):
                    from tensorboardX import SummaryWriter
                    self.writer = SummaryWriter(str(run_dir / 'tensorboard'), flush_secs=self.flush_secs)
                if backend in ('wandb', 'both'):
                    import wandb
                    (run_dir / 'wandb').mkdir()
                    self.run = wandb.init(project=settings['wandb']['project'],
                        entity=settings['wandb']['entity'], mode=settings['wandb']['mode'],
                        group=group, job_type=metadata['condition'], name=name,
                        config=metadata, dir=str(run_dir / 'wandb'), reinit='finish_previous')
                    self.run.define_metric('env_steps')
                    self.run.define_metric('*', step_metric='env_steps')
            self.flush()
        except BaseException:
            self.close(exit_code=1)
            raise

    def add_scalar(self, tag, scalar_value, global_step):
        """Record one scalar, mirroring ``tensorboardX.SummaryWriter.add_scalar``.

        Args:
            tag: Metric name such as ``reward`` or ``q_loss``.
            scalar_value: Finite numeric value.
            global_step: Environment steps; must not decrease, and each tag
                may be logged at most once per step.

        Raises:
            RuntimeError: If the logger is closed.
            ValueError: For non-finite values or out-of-order steps.
        """
        if self.closed:
            raise RuntimeError('Cannot log to a closed logger')
        value, step = float(scalar_value), int(global_step)
        if not math.isfinite(value) or step < 0 or step != global_step:
            raise ValueError('Invalid scalar/step: ' + str(tag))
        if tag in self.last_steps and step <= self.last_steps[tag]:
            raise ValueError('Duplicate or decreasing step for ' + tag)
        if self.step is not None and step < self.step:
            raise ValueError('Decreasing global environment step')
        # W&B receives one row per environment step: send the previous step's
        # collected metrics once the step changes.
        if self.step is not None and step != self.step:
            self._flush_wandb()
        self.step = step
        self.last_steps[tag] = step
        self.csv.writerow([step, tag, repr(value)])
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)
        if self.run is not None:
            self.metrics[tag] = value
        if tag == 'reward' or time.monotonic() - self.last_flush >= self.flush_secs:
            self.flush()

    def _flush_wandb(self):
        """Send the metrics collected for the current step to W&B as one row."""
        if self.run is not None and self.metrics:
            self.run.log(dict(self.metrics, env_steps=self.step))
            self.metrics.clear()

    def flush(self):
        """Push buffered data of every sink to disk / the W&B service."""
        self._flush_wandb()
        if self.stream is not None:
            self.stream.flush()
        if self.writer is not None:
            self.writer.flush()
        self.last_flush = time.monotonic()

    def close(self, exit_code=0):
        """Flush and close all sinks; safe to call more than once.

        Every sink is closed even if an earlier one fails; the first error is
        re-raised afterwards.

        Args:
            exit_code: Exit code reported to W&B (forced to 1 if closing failed).
        """
        if self.closed:
            return
        errors = []
        try:
            self.flush()
        except BaseException as error:
            errors.append(error)
        self.closed = True
        for resource in (self.writer, self.stream):
            if resource is not None:
                try:
                    resource.close()
                except BaseException as error:
                    errors.append(error)
        if self.run is not None:
            try:
                self.run.finish(exit_code=1 if errors else exit_code)
            except BaseException as error:
                errors.append(error)
        if errors:
            raise errors[0]
