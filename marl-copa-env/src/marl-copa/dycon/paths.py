"""Make the unmodified COPA author code importable from the ``dycon`` package.

The COPA code base uses top-level imports such as ``from modules.attention
import MHA`` and ``from multiagent.core import World``. Those only resolve when
``copa/`` and ``copa/multiagent-particle-envs/`` are on ``sys.path``. The COPA
``env_wrappers`` module additionally imports two classes from OpenAI
Baselines; the project toolkit already provides a tiny in-memory stand-in for
them (``support.runtime.install_baselines_interface``), which we reuse so that
no system package has to be installed.

Call :func:`setup` once, before importing anything from COPA. It is idempotent.
"""
import os
import sys
from datetime import date
from pathlib import Path

# Project root = the directory that contains copa/, support/ and dycon/.
ROOT = Path(__file__).resolve().parents[1]
COPA = ROOT / 'copa'
MPE = COPA / 'multiagent-particle-envs'
RESULTS_ENV = 'DYCON_RESULTS_ROOT'   # root of new run folders, e.g. ablations/v4.2/noGRU/data (user 2026-12-17)
RUN_GLOBS = ('results/*/data', 'ablations/*/*/data', 'archive/*/data')   # where find_run looks, in this order

_DONE = False


def setup():
    """Put the COPA sources on ``sys.path`` and install the Baselines stand-in.

    Returns:
        The project root as a :class:`pathlib.Path`.
    """
    global _DONE
    if _DONE:
        return ROOT
    # Append after the project root so ``dycon`` / ``support`` keep priority,
    # but before site-packages-only names would be searched.
    for path in (str(COPA), str(MPE), str(ROOT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    # ``support.runtime`` imports torch/yaml only; it does not touch the author
    # code, so importing it here is side-effect free apart from the stand-in.
    from support.runtime import install_baselines_interface
    if 'baselines.common.vec_env' not in sys.modules:
        install_baselines_interface()
    _DONE = True
    return ROOT


def results_root(label):
    """Folder new runs ``<TAG>/`` go to: ``$DYCON_RESULTS_ROOT`` (absolute, or relative to :data:`ROOT`, e.g.
    ``ablations/v4.2/noGRU/data``), else ``results/<YYYY-MM-DD>_<label>/data`` of today (user 2026-12-17).

    A chain sets ``$DYCON_RESULTS_ROOT`` for all its steps (``scripts/chain_arm.sh``: its RESULTS_ROOT argument).
    """
    env = os.environ.get(RESULTS_ENV)
    return ROOT / env if env else ROOT / 'results' / ('%s_%s' % (date.today().isoformat(), label)) / 'data'


def run_roots():
    """Every ``data`` folder holding run folders, in :func:`find_run` order (layout of 2026-12-17)."""
    return [d for pattern in RUN_GLOBS for d in sorted(ROOT.glob(pattern))]


def find_run(tag):
    """Folder of the run ``tag``: the first of ``results/*/data/<tag>``, ``ablations/*/*/data/<tag>``,
    ``archive/*/data/<tag>`` (each group sorted), or None."""
    for data in run_roots():
        if (data / tag).is_dir():
            return data / tag
    return None


def moved(old):
    """Paths now holding what the pre-2026-12-17 path ``old`` (relative, e.g. ``r_evals/seeds12/12seeds_S5``) held,
    from ``archive/MOVES.tsv`` (``old<TAB>new|DELETED<TAB>bytes``): the new place of ``old`` or of a folder above it, or
    every folder its files went to (an ``r_evals`` folder was split into ``media/`` and ``data/``); ``[ROOT/old]`` if
    nothing of it is listed."""
    try:
        lines = (ROOT / 'archive' / 'MOVES.tsv').read_text().splitlines()
    except OSError:
        lines = []
    out = []
    for line in lines:
        src, dst = (line.split('\t') + ['', ''])[:2]
        if dst in ('', 'DELETED'):
            continue
        if old == src or old.startswith(src + '/'):                      # old itself, or a folder above it
            hit = dst + old[len(src):]
        elif src.startswith(old + '/') and dst.endswith(src[len(old):]):  # a file below old
            hit = dst[:len(dst) - len(src) + len(old)]
        else:
            continue
        if hit not in out:
            out.append(hit)
    return [ROOT / h for h in sorted(out)] or [ROOT / old]


def media_dir(label):
    """``results/<YYYY-MM-DD>_<label>/media`` of today: figures, tables, GIFs of an analysis (user 2026-12-17)."""
    return ROOT / 'results' / ('%s_%s' % (date.today().isoformat(), label)) / 'media'


if __name__ == '__main__':   # chains: RR=$(python3 -B -m dycon.paths TAG DEFAULT) -> data folder of TAG, else DEFAULT
    _found = find_run(sys.argv[1])
    print(_found.parent.relative_to(ROOT) if _found else sys.argv[2])
