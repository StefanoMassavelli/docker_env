"""Plug DyCon v4.6 into the DyCon trainer / evaluator on top of :mod:`dycon45.install` (idempotent).

Adds the ``v46:`` config section (``enabled: false``), the v4.6 results root and ``-m dycon46.X`` child commands.
Agent factory, labels, losses and recorder are v4.5's (:mod:`dycon45.install`).
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
V46_DEFAULTS = PKG / 'config' / 'defaults.yaml'
V46_CONFIG = PKG / 'config' / 'v46.yaml'

_STATE = dict(done=False)


def with_v46_config(argv):
    """argv with ``--config dycon46/config/v46.yaml`` unless a config is given."""
    from dycon4.install import has_flag
    argv = list(sys.argv[1:] if argv is None else argv)
    return argv if has_flag(argv, '--config') else argv + ['--config', str(V46_CONFIG)]


def install():
    """Apply the patches once per process."""
    if _STATE['done']:
        return
    from dycon45 import install as v45_install
    v45_install.install()
    import yaml
    import dycon.config as C
    from dycon import final_eval, run_seeds, train
    from dycon.paths import results_root
    v45_install._STATE['package'] = 'dycon46'
    v45_install.LATER['v46'] = yaml.safe_load(V46_DEFAULTS.read_text())['v46']

    old_root, new_root = final_eval.RESULTS, results_root('v4.6')

    def results_dir(tag):
        """``<v4.6 results root>/<TAG>``."""
        return new_root / C.check_tag(tag)
    C.results_dir = run_seeds.results_dir = train.results_dir = results_dir
    final_eval.RESULTS = new_root
    for f in (final_eval.seed_runs, final_eval.latest_tag, final_eval.list_runs, final_eval.evaluate_launch):
        f.__defaults__ = tuple(new_root if d == old_root else d for d in f.__defaults__)

    _STATE['done'] = True
