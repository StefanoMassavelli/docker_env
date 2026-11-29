"""Run metadata: start / end time and final status of a run or a launch (``run_meta.json``).

Written by ``dycon.train`` (one per run) and ``dycon.run_seeds`` (one per launch, in
``results/<TAG>/``); read by the dashboard.

Fields::

    status        running | finished | stopped | crashed
    start_local   ISO 8601 with seconds and UTC offset, in the display time zone (e.g. 2026-11-17T10:55:55+09:00)
    timezone      IANA name of that zone (e.g. Asia/Tokyo)
    start_utc     ISO 8601 in UTC (…Z)
    start_epoch   seconds since the epoch
    end_local / end_utc / end_epoch   once the run has ended
    elapsed_s     end - start, fixed once the run has ended
    pid, host     process and machine that wrote the file
    error         short description when status = crashed

Time zone: ``$TZ`` if set, else ``assumptions.display_timezone`` (Asia/Tokyo).

The end is written by :func:`write_end` from ``try / except / finally`` blocks:
normal end -> ``finished``; Ctrl+C or SIGTERM (``dycon.train`` turns SIGTERM into
KeyboardInterrupt) -> ``stopped``; any other exception -> ``crashed``. A process
killed without a chance to write (SIGKILL, power loss) keeps ``status = running``;
the dashboard then uses the heartbeat (``progress.json`` ``updated_at``, rewritten
every iteration) together with the pid to show ``crashed (no heartbeat)``
(:func:`effective_status`).
"""
import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

FILE = 'run_meta.json'
HEARTBEAT_TIMEOUT_S = 120     # no heartbeat for this long and the pid is gone -> crashed


def zone_name(cfg=None):
    """IANA time-zone name used for local times."""
    return os.environ.get('TZ') or (cfg.assumptions.display_timezone if cfg is not None else 'Asia/Tokyo')


def stamps(epoch, tz_name):
    """``(local ISO, UTC ISO)`` of ``epoch`` with second precision."""
    from zoneinfo import ZoneInfo
    try:
        zone = ZoneInfo(tz_name)
    except Exception:              # unknown name: fall back to the machine's zone
        zone = datetime.now().astimezone().tzinfo
    local = datetime.fromtimestamp(epoch, zone).isoformat(timespec='seconds')
    utc = datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')
    return local, utc


def _write(path, data):
    """Atomic JSON write."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(tmp, path)


def read(directory):
    """``run_meta.json`` of a directory as a dict (None if missing / unreadable)."""
    try:
        return json.loads((Path(directory) / FILE).read_text())
    except (OSError, ValueError):
        return None


def write_start(directory, cfg=None, now=None):
    """Write the start record (status ``running``)."""
    now = time.time() if now is None else now
    tz = zone_name(cfg)
    local, utc = stamps(now, tz)
    data = dict(status='running', start_local=local, timezone=tz, start_utc=utc, start_epoch=now,
                pid=os.getpid(), host=socket.gethostname())
    _write(Path(directory) / FILE, data)
    return data


def write_end(directory, status, error=None, now=None):
    """Add the end time and final ``status`` (finished / stopped / crashed). Never raises."""
    try:
        data = read(directory) or {}
        now = time.time() if now is None else now
        local, utc = stamps(now, data.get('timezone') or zone_name())
        data.update(status=status, end_local=local, end_utc=utc, end_epoch=now,
                    elapsed_s=now - data['start_epoch'] if 'start_epoch' in data else None)
        if error:
            data['error'] = str(error)[:500]
        _write(Path(directory) / FILE, data)
        return data
    except Exception:
        return None


def pid_alive(pid):
    """Whether a process id exists on this machine."""
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError, OSError):
        return True


def effective_status(meta, heartbeat=None, now=None):
    """Status to display, plus the elapsed seconds (fixed once ended, live otherwise).

    Args:
        meta: Dict from :func:`read`.
        heartbeat: Epoch of the last heartbeat (``progress.json`` ``updated_at``), or None.

    Returns:
        ``(status, elapsed_s)``; status ``crashed (no heartbeat)`` when the file
        still says running but the heartbeat is older than ``HEARTBEAT_TIMEOUT_S``
        and the writing process is gone.
    """
    now = time.time() if now is None else now
    if not meta:
        return None, None
    if meta.get('end_epoch') is not None:
        return meta['status'], meta.get('elapsed_s', meta['end_epoch'] - meta['start_epoch'])
    last = heartbeat if heartbeat is not None else meta.get('start_epoch', now)
    if now - last > HEARTBEAT_TIMEOUT_S and not pid_alive(meta.get('pid')):
        return 'crashed (no heartbeat)', last - meta['start_epoch']
    return 'running', now - meta['start_epoch']
