"""DyCon v4 evaluation of one checkpoint: ``python3 -B -m dycon4.evaluate --checkpoint DIR --scenario_set S5 [...]``.

Exactly :mod:`dycon.evaluate` (including the stress flags ``--p_loss``, ``--delay``, ``--K``, ``--eps``) with
the v4 patches, so a v4 checkpoint builds the v4 agent. The configuration is the checkpoint's own.

v4-only flag (campaign 2026-11-26): ``--no_map_share`` sets ``v4.share_map = false`` at test time: messages,
psi and the plan averaging stay, but no agent merges the maps it receives (knockout of the shared
observations alone). It is recorded as ``v4_share_map`` in the output ``summary.json``.
"""
import json
import sys

from dycon4.install import install

install()

from dycon import evaluate as _base   # noqa: E402

NO_MAP_SHARE = '--no_map_share'


def split_flags(argv):
    """``(argv without the v4 flags, share_map)``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    share = NO_MAP_SHARE not in argv
    return [a for a in argv if a != NO_MAP_SHARE], share


def output_dir(argv):
    """The ``--output`` value of argv (None if not given)."""
    for i, a in enumerate(argv):
        if a == '--output' and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith('--output='):
            return a.split('=', 1)[1]
    return None


def main(argv=None):
    """Evaluate one checkpoint (``--no_map_share``: without merging received maps)."""
    argv, share = split_flags(argv)
    original = _base.load_checkpoint_config

    def load(checkpoint):
        cfg = original(checkpoint)
        if not share:
            if not (cfg.get('v4') or {}).get('enabled'):
                raise SystemExit('--no_map_share needs a DyCon v4 checkpoint')
            cfg.v4.share_map = False
        return cfg

    _base.load_checkpoint_config = load
    try:
        code = _base.main(argv)
    finally:
        _base.load_checkpoint_config = original
    out = output_dir(argv)
    if code == 0 and out is not None:
        from pathlib import Path
        f = Path(out) / 'summary.json'
        if f.exists():
            s = json.loads(f.read_text())
            s['v4_share_map'] = share
            f.write_text(json.dumps(s, indent=2) + '\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
