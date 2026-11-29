"""Live progress of a training run: ``progress.json`` + text loading bars.

``dycon.train`` rewrites ``<run>/progress.json`` atomically after every
iteration (one episode in every parallel env, i.e. every few seconds) and around
the Val evaluation. The launcher (:mod:`dycon.jobs`) and the dashboard read it,
so the terminal and the page update far more often than the checkpoints.

Fields of ``progress.json``:

``step``          environment steps done (all parallel envs together)
``total_steps``   planned environment steps
``reward``        mean episodic team reward of the last 100 training episodes
``epsilon``       current exploration rate
``T_r``           current role temperature
``updates``       learner updates done
``phase``         ``training`` | ``validating`` (Val evaluation at a checkpoint) | ``done``
``last_val``      Val M1 of the latest checkpoint; ``best_val`` / ``best_val_step`` the best one
``elapsed``       seconds since training started; ``updated_at`` epoch time of this write
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

BAR_FULL, BAR_EMPTY = '█', '░'


def write_json_atomic(path, value):
    """Write JSON so readers never see a half-written file (temp file + rename)."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def read_progress(run_dir):
    """``progress.json`` of a run as a dict, or None if missing / unreadable."""
    try:
        return json.loads((Path(run_dir) / 'progress.json').read_text())
    except (OSError, ValueError):
        return None


def bar(done, total, width=28):
    """``[████████░░░░░░░░] 1,234,560 / 5,000,000 (24.7%)``."""
    total = max(int(total or 0), 1)
    done = max(0, min(int(done or 0), total))
    filled = int(round(width * done / total))
    return '[%s%s] %s / %s (%5.1f%%)' % (BAR_FULL * filled, BAR_EMPTY * (width - filled),
                                        '{:,}'.format(done), '{:,}'.format(total), 100.0 * done / total)


def terminal_columns():
    """Current terminal width (re-read at every redraw, so resizing is followed)."""
    return max(20, shutil.get_terminal_size((120, 24)).columns)


def fit(line, columns=None):
    """Clip ``line`` to ``columns - 1`` characters.

    An in-place redraw moves the cursor up by the number of lines it drew; a
    line longer than the terminal wraps onto a second row, the cursor then does
    not go back far enough and the old block stays on screen. Clipped lines
    never wrap, so every redraw erases the previous one completely.
    """
    columns = columns or terminal_columns()
    return line if len(line) <= columns - 1 else line[:max(1, columns - 2)] + '…'


def fmt_duration(seconds):
    """``1h02m`` / ``4m05s`` / ``-``."""
    if seconds is None:
        return '-'
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return '%dh%02dm' % (h, m) if h else '%dm%02ds' % (m, s)


def speed_eta(p):
    """``(steps per second, seconds left)`` from a progress dict (None when unknown)."""
    if not p or not p.get('step') or not p.get('elapsed'):
        return None, None
    speed = p['step'] / p['elapsed']
    left = max(0, (p.get('total_steps') or 0) - p['step']) / speed if p.get('phase') != 'done' else 0
    return speed, left


class ProgressWriter:
    """Writes ``progress.json`` for one run and, on a terminal, a one-line bar.

    Args:
        run_dir: Output directory of the run.
        total_steps: Planned environment steps.
        tty: Draw the in-place bar on stdout (default: only if stdout is a terminal).
    """
    def __init__(self, run_dir, total_steps, tty=None):
        """Start the clock."""
        self.path = Path(run_dir) / 'progress.json'
        self.total = int(total_steps)
        self.start = time.time()
        self.tty = sys.stdout.isatty() if tty is None else tty
        self.state = dict(step=0, total_steps=self.total, reward=None, epsilon=None, T_r=None, updates=0,
                          phase='training', last_val=None, best_val=None, best_val_step=None)

    def update(self, **fields):
        """Merge ``fields`` into the state, write progress.json, redraw the terminal bar."""
        self.state.update(fields)
        self.state.update(elapsed=time.time() - self.start, updated_at=time.time())
        write_json_atomic(self.path, self.state)
        if self.tty:
            s = self.state
            speed, left = speed_eta(s)
            line = '%s  reward %s  best Val %s  %s  ETA %s  %s' % (
                bar(s['step'], self.total), '-' if s['reward'] is None else '%.2f' % s['reward'],
                '-' if s['best_val'] is None else '%.2f' % s['best_val'],
                '-' if speed is None else '%.0f st/s' % speed, fmt_duration(left), s['phase'])
            sys.stdout.write('\r' + fit(line) + '\033[K')
            sys.stdout.flush()
            if s['phase'] == 'done':
                sys.stdout.write('\n')
