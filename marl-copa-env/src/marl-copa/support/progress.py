"""Terminal progress and queue ETA from observational learner metadata only."""
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
import heapq
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
import time
from .common import LABELS


def duration(seconds):
    """Format seconds as ``HH:MM:SS`` (rounded up); ``None`` becomes ``--:--:--``."""
    if seconds is None:
        return '--:--:--'
    seconds = max(0, math.ceil(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return '{:02d}:{:02d}:{:02d}'.format(hours, minutes, seconds)


def epoch(value):
    """Parse an ISO-8601 timestamp into Unix seconds; invalid or missing gives None."""
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return None


def number(value):
    """Return True for a finite, non-negative int/float (booleans excluded)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def queue_eta(rows, max_parallel):
    """Simulate the actual FIFO queue, preferring each method's measured rate."""
    # rows: one dict per job with status, condition, steps, total_steps and
    # steps_per_second (None if not measured yet). Returns (eta_seconds or None,
    # provisional flag); provisional means some speeds were borrowed from other
    # methods because that method has no measurement yet.
    if any(row['status'] in ('failed', 'interrupted') for row in rows):
        return None, False
    unfinished = [row for row in rows if row['status'] != 'completed']
    if not unfinished:
        return 0.0, False
    measured = [row for row in rows if row['steps_per_second'] is not None]
    if not measured:
        return None, False
    rates = {}
    for method in {row['condition'] for row in measured}:
        rates[method] = median(row['steps_per_second'] for row in measured if row['condition'] == method)
    fallback = median(row['steps_per_second'] for row in measured)
    provisional = False
    def remaining(row):
        """Seconds a job still needs at its own (or borrowed) speed."""
        nonlocal provisional
        rate = row['steps_per_second']
        if rate is None:
            provisional = provisional or row['condition'] not in rates
            rate = rates.get(row['condition'], fallback)
        return (row['total_steps'] - row['steps']) / rate
    active = [remaining(row) for row in unfinished if row['status'] == 'running']
    # A lower concurrency limit does not kill already-running jobs. Wait until
    # enough of them finish before admitting another queued job.
    slots = sorted(active)[-max_parallel:]
    slots += [0.0] * (max_parallel - len(slots))
    heapq.heapify(slots)
    # Each queued job starts on the slot that frees up first.
    for row in unfinished:
        if row['status'] == 'queued':
            heapq.heappush(slots, heapq.heappop(slots) + remaining(row))
    return max(slots), provisional


class ProgressTracker:
    """Estimate per-job and overall progress from each run's runtime.json.

    Only reads files that the training processes already write, so measuring
    progress cannot influence training.
    """
    def __init__(self, config):
        """Prepare the tracker.

        Args:
            config: Validated user configuration (training section is used).
        """
        # Match public main.run(): floor to complete 145-step vector rollouts.
        rollout = 145 * config['training']['rollout_envs']
        self.total = config['training']['total_steps'] // rollout * rollout
        # Recent (elapsed_seconds, steps) samples per job, used to measure speed.
        self.samples = {}
        self.learning = set()
        self.started = time.monotonic()

    def snapshot(self, jobs, max_parallel, status, now=None):
        """Build one progress snapshot of the whole queue.

        Args:
            jobs: Current job table from the scheduler.
            max_parallel: Concurrent job limit (used for the queue ETA).
            status: Overall queue status ('running', 'completed', ...).
            now: Unix time to use instead of the current time (for tests).

        Returns:
            Dict with per-job rows, overall steps/percent, elapsed time and ETA.
        """
        now = time.time() if now is None else now
        rows = []
        for job in jobs:
            try:
                state = json.loads((Path(job['run_dir']) / 'runtime.json').read_text())
                if not isinstance(state, dict):
                    state = {}
            except (OSError, ValueError):
                state = {}
            steps = state.get('environment_steps', 0)
            steps = min(self.total, int(steps)) if number(steps) else 0
            if job['status'] == 'completed':
                steps = self.total
            started = epoch(state.get('started_at')) or epoch(job.get('started_at'))
            finished = epoch(state.get('finished_at')) or epoch(job.get('finished_at'))
            observed = state.get('elapsed_seconds')
            if not number(observed):
                updated = epoch(state.get('updated_at')) or finished
                observed = updated - started if updated is not None and started is not None else None
            key = (job['condition'], job['seed'])
            samples = self.samples.setdefault(key, deque([(0.0, 0)], maxlen=20))
            updates = state.get('learner_updates')
            if number(updates) and updates > 0 and key not in self.learning:
                # Initial collection has no optimizer cost. Measure the learning
                # phase separately instead of extrapolating the warmup speed.
                samples.clear()
                self.learning.add(key)
            if number(state.get('environment_steps')) and number(observed) and (not samples or (observed > samples[-1][0] and steps > samples[-1][1])):
                samples.append((observed, steps))
            # Speed over the sliding window of the last (up to 20) samples.
            rate = None
            if len(samples) >= 2:
                rate = (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])
            if number(updates) and updates == 0:
                rate = None
            elapsed = max(0, (finished or now) - started) if started is not None else None
            phase = job['status']
            if phase == 'running':
                phase = 'starting' if steps == 0 else 'finalizing' if steps == self.total else 'training'
                if phase == 'training' and number(updates) and updates == 0:
                    phase = 'warming_up'
            rows.append(dict(condition=job['condition'], seed=job['seed'], status=job['status'], phase=phase,
                steps=steps, total_steps=self.total, percent=100 * steps / self.total,
                elapsed_seconds=elapsed, steps_per_second=rate,
                eta_seconds=(self.total - steps) / rate if rate is not None and phase == 'training' else None))
        eta, provisional = queue_eta(rows, max_parallel)
        eta_state = 'estimated' if eta is not None else 'measuring'
        if status in ('failed', 'interrupted') or any(row['status'] in ('failed', 'interrupted') for row in rows):
            eta, eta_state = None, 'stopped'
        elif status == 'completed':
            eta, eta_state = 0.0, 'completed'
        elif any(row['phase'] == 'finalizing' for row in rows) and not any(row['status'] == 'queued' for row in rows) and all(row['phase'] in ('finalizing', 'completed') for row in rows):
            eta, eta_state = None, 'finalizing'
        total = self.total * len(rows)
        steps = sum(row['steps'] for row in rows)
        return dict(status=status, counts=dict(Counter(row['status'] for row in rows)), jobs=rows,
            steps=steps, total_steps=total, percent=100 * steps / total if total else 0,
            elapsed_seconds=time.monotonic() - self.started, eta_seconds=eta, eta_state=eta_state,
            eta_provisional=provisional, estimated_finish_at=datetime.fromtimestamp(now + eta,
                timezone(timedelta(hours=9))).isoformat(timespec='seconds') if eta is not None else None)


class ProgressDisplay:
    """Draw the progress snapshot in the terminal.

    In 'auto' mode on a real terminal the block is redrawn in place once per
    second; otherwise ('plain', logs, pipes) a new block is printed every 30 s.
    """
    def __init__(self, mode='auto', stream=None):
        """Choose the output mode.

        Args:
            mode: 'auto', 'plain' or 'off'.
            stream: Output stream; defaults to stdout.
        """
        if mode not in ('auto', 'plain', 'off'):
            raise ValueError('progress must be auto, plain or off')
        self.stream = sys.stdout if stream is None else stream
        self.enabled = mode != 'off'
        self.live = mode == 'auto' and self.stream.isatty() and os.environ.get('TERM') != 'dumb'
        self.lines = 0
        self.last_render = -math.inf

    def clear(self):
        """Erase the previously drawn live block (ANSI cursor up + clear)."""
        if self.live and self.lines:
            # ESC[nF moves the cursor up n lines, ESC[J clears to the end of the screen.
            self.stream.write('\033[{}F\033[J'.format(self.lines))
            self.lines = 0

    def event(self, *parts):
        """Print a one-off message (START, COMPLETED, ...) above the live block."""
        self.clear()
        print(*parts, file=self.stream, flush=True)
        self.last_render = -math.inf

    def render(self, snapshot, force=False):
        """Draw a snapshot, rate-limited unless ``force`` is True.

        Args:
            snapshot: Output of :meth:`ProgressTracker.snapshot`.
            force: Draw even if the last draw was very recent.
        """
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and now - self.last_render < (1.0 if self.live else 30.0):
            return
        self.last_render = now
        width, height = shutil.get_terminal_size(fallback=(100, 24)) if self.live else (120, 100000)
        def bar(percent):
            """Return an 18-character text progress bar for ``percent``."""
            filled = min(18, int(18 * percent / 100))
            return '[' + '#' * filled + '-' * (18 - filled) + ']'
        counts = snapshot['counts']
        rows = ['Training {} | {}/{} done | {} running | {} queued | {} failed/stopped'.format(
            snapshot['status'].upper(), counts.get('completed', 0), len(snapshot['jobs']),
            counts.get('running', 0), counts.get('queued', 0), counts.get('failed', 0) + counts.get('interrupted', 0)),
            'ALL {} {:5.1f}%  {:,}/{:,} env steps'.format(bar(snapshot['percent']), snapshot['percent'], snapshot['steps'], snapshot['total_steps'])]
        eta = '~' + duration(snapshot['eta_seconds']) if snapshot['eta_seconds'] is not None else snapshot['eta_state']
        rows.append('Elapsed {} | ETA {}{}'.format(duration(snapshot['elapsed_seconds']), eta,
                    ' (provisional)' if snapshot['eta_provisional'] else ''))
        if snapshot['estimated_finish_at'] is not None and snapshot['status'] == 'running':
            rows.append('Estimated finish: {} JST'.format(snapshot['estimated_finish_at'][:19].replace('T', ' ')))
        active = [row for row in snapshot['jobs'] if row['status'] == 'running']
        visible = max(0, (height - len(rows) - 3) // 2)
        for row in active[:visible]:
            rows.append('{} / seed {} {} {:5.1f}%  {:,}/{:,}'.format(LABELS[row['condition']], row['seed'],
                bar(row['percent']), row['percent'], row['steps'], row['total_steps']))
            eta = '~' + duration(row['eta_seconds']) if row['eta_seconds'] is not None else row['phase']
            rate = '{:,.0f} steps/s'.format(row['steps_per_second']) if row['steps_per_second'] is not None else 'measuring speed'
            rows.append('  elapsed {} | {} | ETA {}'.format(duration(row['elapsed_seconds']), rate, eta))
        if len(active) > visible:
            rows.append('... {} more running jobs (details in console/ and processes.json)'.format(len(active) - visible))
        if counts.get('queued', 0) and snapshot['status'] == 'running':
            rows.append('Queue ETA includes waiting jobs; unmeasured job speeds use provisional estimates.')
        if self.live:
            rows = [row[:max(1, width - 1)] for row in rows[:max(1, height - 1)]]
        self.clear()
        self.stream.write('\n'.join(rows) + '\n')
        self.stream.flush()
        self.lines = len(rows) if self.live else 0

    def close(self):
        """Stop live redrawing, leaving the last block on screen."""
        # Leave the final screen visible, including failure/interruption status.
        self.lines = 0
        self.stream.flush()
