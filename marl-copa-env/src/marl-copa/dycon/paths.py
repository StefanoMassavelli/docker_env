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
import sys
from pathlib import Path

# Project root = the directory that contains copa/, support/ and dycon/.
ROOT = Path(__file__).resolve().parents[1]
COPA = ROOT / 'copa'
MPE = COPA / 'multiagent-particle-envs'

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
