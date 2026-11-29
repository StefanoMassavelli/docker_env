"""Run several training jobs concurrently (used by ``run_seeds`` and ``grid_search``).

Why processes: one DyCon run uses ~1 GB of GPU memory and leaves the GPU mostly
idle (its learner update is bound by Python / kernel-launch overhead), so
running one process per (method, seed) side by side on the same GPU gives an
almost linear speed-up. Every process keeps its own RNG streams, so a seed
trained in parallel gives exactly the result it would give alone.

Features
--------
* at most ``max_parallel`` children; ``CUDA_VISIBLE_DEVICES`` assigned
  round-robin over ``gpus`` (job index modulo the number of GPUs);
* one thread per BLAS library and per OpenMP runtime in each child, so the
  concurrent runs do not oversubscribe the CPU;
* jobs whose output already holds ``completed.json`` are skipped; an existing
  output *without* it is refused (training has no mid-run resume);
* one log file per job; a live status block with one loading bar per run
  (steps done / total, reward, best Val, speed, ETA, phase) and a TOTAL bar,
  read from each run's ``progress.json``; redrawn in place every ``poll``
  seconds on a terminal, printed as plain lines every 30 s otherwise;
* ``launch.json`` (written atomically) records commands, PIDs, states and exit
  codes; the DyCon dashboard reads it;
* Ctrl+C / SIGTERM: children get SIGTERM (training then closes its envs and
  logs), then SIGKILL of their process group after ``kill_timeout`` seconds;
* ``--train-only`` launches (``cpu=True``): a CPU column per run (its process tree: trainer +
  environment workers, % of one core) and a machine CPU line (:class:`CpuMonitor`, psutil);
* NVIDIA MPS (:class:`MPS`, on by default): without it, processes of different
  CUDA contexts only time-slice the GPU; with it their small kernels run
  concurrently. Measured on the RTX 5090 with 3 DyCon seeds: 1.8x the
  throughput of a single run without MPS, 2.5x with MPS, identical results.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from dycon.progress import bar, fit, fmt_duration, read_progress, speed_eta, terminal_columns

# Progress lines printed by dycon.train (see train.py).
IT_LINE = re.compile(r'^it\s+(\d+)\s+step\s+(\d+)\s+eps\s+([\d.]+)\s+reward\(100\)\s+(-?[\d.]+|nan)\s+(\d+)s')
CKPT_LINE = re.compile(r'^\[checkpoint\] step (\d+)\s+Val M1 (-?[\d.]+|nan)\s+best (-?[\d.]+|nan) @ (\S+)')


@dataclass
class Job:
    """One training process.

    Attributes:
        name: Display name (e.g. ``dycon/seed1001``).
        cmd: Command line (list).
        out: Output directory of the run (``completed.json`` marks success).
        log: Log file receiving stdout + stderr.
        total_steps: Planned environment steps (for the ETA), or None.
    """
    name: str
    cmd: list
    out: Path
    log: Path
    total_steps: int = None
    state: str = 'queued'      # queued | running | completed | failed | skipped | stopped
    gpu: str = None
    pid: int = None
    exit_code: int = None
    started: float = None
    finished: float = None
    process: object = field(default=None, repr=False)


def parse_progress(log_path):
    """Latest progress of a training log.

    Returns:
        Dict with ``step``, ``reward``, ``elapsed`` (seconds since the run started),
        ``val`` (last Val M1) and ``best`` (best Val M1) - missing values are None.
    """
    out = dict(step=None, reward=None, elapsed=None, val=None, best=None)
    try:
        with open(log_path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            lines = f.read().decode(errors='replace').splitlines()
    except OSError:
        return out
    for line in lines:
        m = IT_LINE.match(line.strip())
        if m:
            out.update(step=int(m.group(2)), reward=float(m.group(4)), elapsed=float(m.group(5)))
        m = CKPT_LINE.match(line.strip())
        if m:
            out.update(val=float(m.group(2)), best=float(m.group(3)))
    return out


def eta_seconds(progress, total_steps):
    """Remaining seconds from the average step rate so far, or None."""
    step, elapsed = progress.get('step'), progress.get('elapsed')
    if not step or not elapsed or not total_steps:
        return None
    return max(0.0, (total_steps - step) * elapsed / step)


def _stamp(t):
    """ISO time string of an epoch time (None stays None)."""
    return datetime.fromtimestamp(t).isoformat(timespec='seconds') if t else None


def write_launch(path, jobs, tag=None, created=None, extra=None):
    """Atomically write ``launch.json`` describing every job.

    ``dycon: true`` marks DyCon launches (the dashboard follows the newest one by
    ``created_at``); ``tag`` is the results folder name; ``extra`` = more launch-level keys
    (e.g. ``train_only: true``).
    """
    if path is None:
        return
    data = dict(dycon=True, tag=tag, created_at=_stamp(created), created_epoch=created,
                updated_at=_stamp(time.time()), **(extra or {}))
    data['jobs'] = [dict(
        name=j.name, cmd=j.cmd, out=str(j.out), log=str(j.log), total_steps=j.total_steps,
        state=j.state, gpu=j.gpu, pid=j.pid, exit_code=j.exit_code,
        started=_stamp(j.started), finished=_stamp(j.finished)) for j in jobs]
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(tmp, path)


def job_progress(job):
    """Progress of a job: its ``progress.json`` if present, else the log lines (older runs)."""
    p = read_progress(job.out)
    if p is not None:
        return p
    q = parse_progress(job.log)
    return dict(step=q['step'], total_steps=job.total_steps, reward=q['reward'], elapsed=q['elapsed'],
                best_val=q['best'], phase='training' if q['step'] else 'starting')


class CpuMonitor:
    """CPU usage of every running job (its whole process tree) and of the machine, between two samples.

    A job's tree is the trainer plus its children (environment workers, the periodic-evaluation
    worker): the CPU time they used since the previous sample, as % of ONE core (``312`` = 3.1
    cores busy). The machine value is :func:`psutil.cpu_percent` (all cores, 0-100). Shown by
    the launcher of ``--train-only`` launches. Raises ImportError without psutil.
    """
    def __init__(self, min_interval=0.5):
        """Prime the counters (the first sample of a job has no value yet)."""
        import psutil
        self.psutil = psutil
        self.cores = psutil.cpu_count() or 1
        self.min_interval = min_interval
        self.prev = {}          # job name -> (wall time, CPU seconds of the tree)
        self.job_pct = {}       # job name -> last % of one core
        psutil.cpu_percent(None)
        self.machine_t = time.time()
        self.machine_pct = None

    def tree_seconds(self, pid):
        """User + system CPU seconds of ``pid`` and all its descendants (None if it is gone)."""
        ps = self.psutil
        try:
            root = ps.Process(pid)
            procs = [root] + root.children(recursive=True)
        except ps.Error:
            return None
        total = 0.0
        for proc in procs:
            try:
                t = proc.cpu_times()
                total += t.user + t.system
            except ps.Error:
                pass
        return total

    def sample(self, jobs):
        """Update the values from the running ``jobs``; returns ``(per-job %, machine %)``."""
        now = time.time()
        for j in jobs:
            if j.state != 'running' or not j.pid:
                self.job_pct.pop(j.name, None)
                continue
            secs = self.tree_seconds(j.pid)
            if secs is None:
                continue
            prev = self.prev.get(j.name)
            if prev is None or now - prev[0] >= self.min_interval:
                if prev is not None:
                    # A worker that exited takes its CPU time with it: never negative.
                    self.job_pct[j.name] = max(0.0, (secs - prev[1]) / (now - prev[0]) * 100.0)
                self.prev[j.name] = (now, secs)
        if now - self.machine_t >= self.min_interval:
            self.machine_pct = self.psutil.cpu_percent(None)
            self.machine_t = now
        return dict(self.job_pct), self.machine_pct

    def line(self, name_w):
        """``CPU  machine 63% of 20 cores | this launch 9.4 cores`` (after :meth:`sample`)."""
        launch = sum(self.job_pct.values()) / 100.0
        return '%-*s machine %s of %d cores | this launch %.1f cores' % (
            name_w, 'CPU', '-' if self.machine_pct is None else '%.0f%%' % self.machine_pct, self.cores, launch)


def status_lines(jobs, width=20, cpu=None):
    """Status block: one loading bar per job (steps done / total) and a TOTAL bar.

    With a :class:`CpuMonitor` (``cpu``) every running job also shows its CPU use and a machine
    CPU line comes before TOTAL; without it the block is unchanged.
    """
    lines = []
    done_sum = total_sum = 0
    name_w = max([len(j.name) for j in jobs] + [5])
    job_cpu = cpu.sample(jobs)[0] if cpu is not None else {}
    for j in jobs:
        p = job_progress(j)
        total = p.get('total_steps') or j.total_steps or 0
        step = p.get('step') or 0
        speed, left = speed_eta(p)
        phase = j.state if j.state != 'running' else (p.get('phase') or 'starting')
        lines.append('%-*s %s  rew %7s  bestVal %7s  %9s  %sETA %6s  %s' % (
            name_w, j.name, bar(step, total, width),
            '-' if p.get('reward') is None else '%.2f' % p['reward'],
            '-' if p.get('best_val') is None else '%.2f' % p['best_val'],
            '-' if not speed else '%.0f st/s' % speed,
            '' if cpu is None else 'cpu %5s  ' % ('-' if job_cpu.get(j.name) is None else '%.0f%%' % job_cpu[j.name]),
            fmt_duration(left) if j.state == 'running' else '-', phase))
        done_sum += step
        total_sum += total
    if cpu is not None:
        lines.append(cpu.line(name_w))
    lines.append('%-*s %s' % (name_w, 'TOTAL', bar(done_sum, total_sum, width)))
    return lines


def status_table(jobs):
    """The status block as one string (used in plain / non-terminal output)."""
    return '\n'.join(status_lines(jobs))


class Display:
    """Terminal output of the launcher.

    On a terminal the status block is redrawn in place every ``refresh`` seconds
    (ANSI: move up, clear); event lines (START / DONE / ...) are printed above it.
    Redirected to a file, the block is printed as plain lines every ``plain_every``
    seconds. A custom ``printer`` (tests) receives events and blocks as strings.
    """
    def __init__(self, printer=None, tty=None, refresh=2.0, plain_every=30.0, cpu=None):
        """Choose the mode (``cpu``: optional :class:`CpuMonitor` shown in the block)."""
        self.cpu = cpu
        self.printer = printer
        self.tty = (sys.stdout.isatty() if tty is None else tty) and printer is None
        self.every = refresh if (self.tty or printer is not None) else plain_every
        self.drawn = []           # lines of the block currently on screen (terminal mode)
        self.last = 0.0

    def _write(self, text):
        """Write to stdout or the custom printer."""
        if self.printer is not None:
            self.printer(text)
        else:
            sys.stdout.write(text + '\n')
            sys.stdout.flush()

    def _clear(self):
        """Erase the block drawn last time (terminal mode).

        Moves the cursor up by the number of *screen rows* the block occupies at
        the current width (a line can still wrap if the window was narrowed since
        it was drawn), then clears to the end of the screen.
        """
        if self.tty and self.drawn:
            cols = terminal_columns()
            rows = sum(max(1, -(-len(line) // cols)) for line in self.drawn)
            sys.stdout.write('\033[%dF\033[J' % rows)
            self.drawn = []

    def event(self, text):
        """Print one event line (above the live block)."""
        self._clear()
        self._write(text)

    def block(self, jobs, force=False):
        """Redraw the status block if ``refresh`` seconds passed (or ``force``)."""
        if not force and time.time() - self.last < self.every:
            return
        self.last = time.time()
        lines = status_lines(jobs, cpu=self.cpu)
        if self.tty:
            self._clear()
            cols = terminal_columns()
            lines = [fit(line, cols) for line in lines]      # never wraps -> fully erased next time
            sys.stdout.write('\n'.join(lines) + '\n')
            sys.stdout.flush()
            self.drawn = lines
        else:
            self._write('\n'.join(lines))


class MPS:
    """NVIDIA Multi-Process Service daemon for the duration of a launch.

    If a daemon already listens on ``pipe_dir`` it is reused (and left running);
    otherwise one is started and stopped again by :meth:`stop`. If the control
    binary is missing or fails, MPS stays off and the jobs simply time-slice
    the GPU (still correct, just slower).
    """
    BINARY = 'nvidia-cuda-mps-control'

    def __init__(self, pipe_dir='/tmp/nvidia-mps-dycon', log_dir='/tmp/nvidia-mps-dycon-log'):
        """Remember the pipe / log directories (nothing is started yet)."""
        self.pipe_dir, self.log_dir = str(pipe_dir), str(log_dir)
        self.active = False
        self.started = False

    def env(self):
        """Environment variables that point clients (and the control tool) at this daemon."""
        return dict(CUDA_MPS_PIPE_DIRECTORY=self.pipe_dir, CUDA_MPS_LOG_DIRECTORY=self.log_dir)

    def running(self):
        """True if a daemon answers on ``pipe_dir``.

        The control socket file outlives a stopped daemon, so its existence is
        not enough; the daemon is queried instead (exit code 1 = no daemon).
        """
        result = subprocess.run([self.BINARY], input=b'get_server_list\n', env=dict(os.environ, **self.env()),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return result.returncode == 0

    def start(self):
        """Start (or reuse) the daemon; returns a short human-readable status."""
        if shutil.which(self.BINARY) is None:
            return 'MPS unavailable (%s not found); jobs will time-slice the GPU' % self.BINARY
        os.makedirs(self.pipe_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        if self.running():
            self.active = True
            return 'MPS daemon already running (%s), reused' % self.pipe_dir
        result = subprocess.run([self.BINARY, '-d'], env=dict(os.environ, **self.env()),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            return 'MPS could not start (%s); jobs will time-slice the GPU' % result.stdout.decode().strip()
        self.active = self.started = True
        return 'MPS daemon started (%s)' % self.pipe_dir

    def stop(self):
        """Stop the daemon if this object started it."""
        if self.started:
            subprocess.run([self.BINARY], input=b'quit\n', env=dict(os.environ, **self.env()),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.started = self.active = False


def child_env(gpu, mps=None):
    """Environment of a child: chosen GPU, one BLAS/OpenMP thread, unbuffered output, MPS pipe."""
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    if mps is not None and mps.active:
        env.update(mps.env())
    return env


def run_jobs(jobs, max_parallel=None, gpus=('0',), poll=2.0, launch_file=None, cwd=None,
             kill_timeout=30.0, printer=None, mps=False, tag=None, plain_every=30.0, cpu=False, launch_extra=None):
    """Run ``jobs`` with at most ``max_parallel`` at a time.

    Args:
        jobs: List of :class:`Job`.
        max_parallel: Concurrency limit (default: all jobs at once).
        gpus: GPU ids assigned round-robin by job index (None entries = keep env).
        poll: Seconds between redraws of the live status block (terminal) - also the
            loop period.
        launch_file: Path of ``launch.json`` (None = do not write).
        cwd: Working directory of the children.
        kill_timeout: Seconds between SIGTERM and SIGKILL on interruption.
        printer: Optional output function (tests); default = terminal display.
        mps: Run the children under NVIDIA MPS (started here if needed, stopped at the end).
        tag: Results tag written into ``launch.json``.
        plain_every: Seconds between status blocks when stdout is not a terminal.
        cpu: Show the CPU use of every run and of the machine (``--train-only`` launches;
            silently off without psutil).
        launch_extra: More launch-level keys for ``launch.json`` (e.g. ``train_only``).

    Returns:
        0 if every job completed (or was already complete), 1 if any failed,
        130 if interrupted.

    Raises:
        RuntimeError: An output directory exists without ``completed.json``.
    """
    max_parallel = max_parallel or len(jobs)
    gpus = list(gpus) if gpus else [None]
    for index, job in enumerate(jobs):
        job.gpu = gpus[index % len(gpus)]
        if (Path(job.out) / 'completed.json').exists():
            job.state = 'skipped'
        elif Path(job.out).exists():
            raise RuntimeError('Output exists but is incomplete (no mid-run resume); remove it or use another '
                               '--tag: %s' % job.out)
    monitor = None
    if cpu:
        try:
            monitor = CpuMonitor()
        except ImportError:
            monitor = None
    display = Display(printer, refresh=poll, plain_every=plain_every, cpu=monitor)
    created = time.time()
    stopping = []
    def on_signal(signum, frame):
        """Request a graceful stop at the next loop iteration."""
        stopping.append(signum)
    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    daemon = None
    if mps and any(j.state == 'queued' for j in jobs):
        daemon = MPS()
        display.event(daemon.start())
    try:
        while True:
            # Reap finished children.
            for job in jobs:
                if job.state == 'running' and job.process.poll() is not None:
                    job.exit_code = job.process.returncode
                    job.finished = time.time()
                    ok = job.exit_code == 0 and (Path(job.out) / 'completed.json').exists()
                    job.state = 'completed' if ok else 'failed'
                    display.event('%s %s (exit %s, %s)%s' % (
                        'DONE ' if ok else 'FAIL ', job.name, job.exit_code, fmt_duration(job.finished - job.started),
                        '' if ok else '  -> see ' + str(job.log)))
            if stopping:
                _stop_all(jobs, kill_timeout, display)
                write_launch(launch_file, jobs, tag, created, launch_extra)
                return 130
            # Start queued jobs while slots are free.
            running = sum(j.state == 'running' for j in jobs)
            for job in jobs:
                if running >= max_parallel:
                    break
                if job.state != 'queued':
                    continue
                Path(job.log).parent.mkdir(parents=True, exist_ok=True)
                stream = open(job.log, 'w')
                job.process = subprocess.Popen(job.cmd, cwd=cwd, env=child_env(job.gpu, daemon), stdout=stream,
                                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                               start_new_session=True)
                stream.close()
                job.pid, job.started, job.state = job.process.pid, time.time(), 'running'
                running += 1
                display.event('START %s (pid %d, gpu %s) -> %s' % (job.name, job.pid, job.gpu, job.log))
            write_launch(launch_file, jobs, tag, created, launch_extra)
            done = all(j.state in ('completed', 'failed', 'skipped') for j in jobs)
            display.block(jobs, force=done)
            if done:
                return 0 if all(j.state in ('completed', 'skipped') for j in jobs) else 1
            time.sleep(min(0.5, poll))
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
        if daemon is not None:
            daemon.stop()


def _stop_all(jobs, kill_timeout, display):
    """SIGTERM every running child, then SIGKILL its process group after a timeout."""
    display.event('Stopping %d running job(s)...' % sum(j.state == 'running' for j in jobs))
    for job in jobs:
        if job.state == 'running':
            try:
                job.process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.time() + kill_timeout
    while time.time() < deadline and any(j.state == 'running' and j.process.poll() is None for j in jobs):
        time.sleep(0.2)
    for job in jobs:
        if job.state == 'running':
            if job.process.poll() is None:
                try:
                    os.killpg(job.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                job.process.wait()
            job.exit_code = job.process.returncode
            job.finished = time.time()
            job.state = 'completed' if (Path(job.out) / 'completed.json').exists() else 'stopped'
    display.block(jobs, force=True)
