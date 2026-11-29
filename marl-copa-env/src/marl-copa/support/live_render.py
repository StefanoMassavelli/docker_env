"""Background process that keeps the dashboard scenario GIFs continuously fresh.

Training only hands over a byte copy of the current weights when the worker asks
for them; every rollout, image and GIF is produced in a separate spawned process,
so training speed and training randomness are unaffected by the dashboard.
"""
import io
import multiprocessing
import queue
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace


class LiveRenderer:
    """Training-side handle of the render worker process.

    Attributes:
        request: Set by the worker when it wants a fresh copy of the weights.
        weights: Queue (size 1) carrying ``(env_step, mac_bytes, coach_bytes)``.
        stop: Set by training to ask the worker for a final render and exit.
        process: The spawned worker process.
    """

    def __init__(self, request, weights, stop, process):
        """Keep the IPC objects and the worker process (see the class attributes)."""
        self.request, self.weights, self.stop, self.process = request, weights, stop, process

    def offer(self, env_step, mac, coach=None, force=False):
        """Send the weights if the worker asked for them (or ``force``); never blocks.

        Args:
            env_step: Environment steps reached by training.
            mac: Agent network whose ``state_dict`` is sent.
            coach: Optional coach network, sent alongside the agents.
            force: Send even without a pending request (used for the final policy).
        """
        if not (force or self.request.is_set()):
            return
        payload = (int(env_step), _state_bytes(mac), _state_bytes(coach) if coach is not None else None)
        try:
            self.weights.put_nowait(payload)
            self.request.clear()
        except queue.Full:
            pass

    def close(self, env_step, mac, coach=None, timeout=120):
        """Hand over the final weights, let the worker render them, then stop it.

        Args:
            env_step: Final environment step count.
            mac: Final agent network.
            coach: Final coach network, if any.
            timeout: Seconds to wait for the final render before terminating.
        """
        try:
            # Replace any unread payload so the final render uses the final policy.
            try:
                self.weights.get_nowait()
            except queue.Empty:
                pass
            self.offer(env_step, mac, coach, force=True)
        finally:
            self.stop.set()
            self.process.join(timeout)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(5)


def _state_bytes(module):
    """Serialize a module's parameters to CPU bytes (copies tensors, uses no RNG)."""
    import torch
    buffer = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, buffer)
    return buffer.getvalue()


def archive_bucket(env_step, archive_every):
    """Index of the archive interval containing ``env_step``; ``None`` if archiving is off.

    Args:
        env_step: Environment steps of the rendered weights.
        archive_every: Archive interval in environment steps (0 disables archiving).

    Returns:
        ``env_step // archive_every``, or ``None`` when ``archive_every`` is 0.
    """
    if not archive_every:
        return None
    return int(env_step) // int(archive_every)


def start_live_renderer(config, experiment, run_name, fps=12, archive_every=100000):
    """Spawn the render worker for one training run.

    Args:
        config: The author's ``Config`` object (its attributes are copied).
        experiment: Experiment directory; GIFs go to ``dashboard/<run_name>/``.
        run_name: Run label such as ``consensus-seed1000``.
        fps: GIF playback frame rate.
        archive_every: Keep one GIF set per this many environment steps (0 = none).

    Returns:
        A :class:`LiveRenderer` handle.
    """
    context = multiprocessing.get_context('spawn')  # Never fork a CUDA process.
    request, stop = context.Event(), context.Event()
    weights = context.Queue(maxsize=1)
    settings = dict(vars(config), device='cpu')
    process = context.Process(target=_worker_main, name='dashboard-renderer', daemon=True,
                              args=(settings, str(experiment), str(run_name), fps, archive_every,
                                    request, weights, stop))
    process.start()
    return LiveRenderer(request, weights, stop, process)


def _worker_main(settings, experiment, run_name, fps, archive_every, request, weights, stop):
    """Worker loop: fetch weights, render all scenarios, publish, wait for playback to end."""
    # Args:
    #     settings: ``vars(config)`` of the training run with device forced to 'cpu'.
    #     experiment: Experiment directory (string).
    #     run_name: Run label; GIFs go to dashboard/<run_name>/.
    #     fps: GIF frame rate.
    #     archive_every: Archive interval in environment steps (0 = no archive).
    #     request, weights, stop: IPC objects shared with :class:`LiveRenderer`.
    #
    # Timeline of one cycle (GIF length D, render time r):
    #     publish GIF k  --(wait D - r)-->  request weights, render  --(r)-->  publish GIF k+1
    # so GIF k+1 is ready just as GIF k finishes playing in the browser.
    sys.dont_write_bytecode = True
    import torch
    from .common import atomic_json, timestamp
    from .dashboard import SCENARIOS, _rollout_frames, _save_gif, run_directory_name
    from .runtime import install_baselines_interface

    torch.set_num_threads(1)
    source_dir = Path(experiment) / 'source'
    for p in (source_dir / 'multiagent-particle-envs', source_dir):
        if str(p) not in sys.path and p.exists():
            sys.path.insert(0, str(p))
    install_baselines_interface()
    from modules.agent import Agent

    config = SimpleNamespace(**settings)
    mac = Agent(config)
    coach = None
    if getattr(config, 'has_coach', False):
        from modules.coach import Coach
        coach = Coach(config)
    for module in (mac, coach):
        if module is not None:
            module.eval()

    run_dir = Path(experiment) / 'dashboard' / run_directory_name(run_name)
    history = run_dir / 'history'
    run_dir.mkdir(parents=True, exist_ok=True)
    status_file = run_dir / 'status.json'
    # status.json is the contract with the dashboard page (see read_dashboard_runs).
    status = dict(run=run_name, render_id=0, scenario_updates={}, rendered_at={},
                  durations_ms={}, errors={})
    last_bucket = None
    last_render_seconds = 0.0
    playback_ends = time.monotonic()

    while True:
        # Ask for weights just early enough that the new GIFs land when the old ones end.
        stop.wait(max(0.0, playback_ends - last_render_seconds - time.monotonic()))
        started = time.monotonic()
        final = stop.is_set()
        payload = None
        if not final:
            request.set()
            while payload is None and not stop.is_set():
                try:
                    payload = weights.get(timeout=0.5)
                except queue.Empty:
                    pass
            # Weights that arrive together with the stop signal are the final policy.
            final = stop.is_set()
        if payload is None:
            try:
                payload = weights.get(timeout=5)
            except queue.Empty:
                return
        env_step, mac_bytes, coach_bytes = payload
        mac.load_state_dict(torch.load(io.BytesIO(mac_bytes), map_location='cpu'))
        if coach is not None and coach_bytes is not None:
            coach.load_state_dict(torch.load(io.BytesIO(coach_bytes), map_location='cpu'))

        # Archive the first render, the first render of each new interval and the final one.
        bucket = archive_bucket(env_step, archive_every)
        archive = bucket is not None and (final or last_bucket is None or bucket > last_bucket)
        duration_ms = 0
        with torch.no_grad():
            for scenario_name, module_name, factory_name in SCENARIOS:
                try:
                    factory = getattr(__import__(module_name, fromlist=[factory_name]), factory_name)
                    frames = _rollout_frames(mac, config, factory, coach)
                    copy = (history / 'scenario_{}_step{:09d}.gif'.format(scenario_name, env_step)
                            if archive else None)
                    duration = _save_gif(frames, run_dir / 'scenario_{}.gif'.format(scenario_name),
                                         fps, loop=False, archive=copy)
                    duration_ms = max(duration_ms, duration)
                    status['scenario_updates'][scenario_name] = env_step
                    status['rendered_at'][scenario_name] = timestamp()
                    status['durations_ms'][scenario_name] = duration
                    status['errors'].pop(scenario_name, None)
                except Exception as error:
                    print('[dashboard] {} {} render failed:'.format(run_name, scenario_name),
                          file=sys.stderr, flush=True)
                    traceback.print_exc()
                    status['errors'][scenario_name] = '{}: {}'.format(type(error).__name__, error)
        if archive:
            last_bucket = bucket
        status['render_id'] += 1
        status.update(step=env_step, final=final, updated_at=timestamp(), updated_epoch=time.time())
        try:
            atomic_json(status_file, status)
        except Exception:
            traceback.print_exc()
        if final:
            return
        published = time.monotonic()
        last_render_seconds = published - started
        # If every scenario failed there is nothing playing; retry after a short pause.
        playback_ends = published + (duration_ms / 1000.0 if duration_ms else 5.0)
