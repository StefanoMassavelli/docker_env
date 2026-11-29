"""Baselines (A-QMIX, A-QMIX-full, COPA, COPA w/o VI) on the dynamic environment.

The networks and the learner are COPA's unmodified ``Agent``, ``Coach`` and
``QLearner`` (``copa/modules``); only the environment loop is DyCon's, so the
baselines see exactly the same scenarios, joins/leaves and metrics as DyCon.
The radio channel does not affect them: COPA's coach is omniscient by design
(it broadcasts from the full state every ``centralized_every`` steps) and
A-QMIX does not communicate.
"""
import torch

from dycon import paths
from dycon.learner import copa_namespace
from dycon.rollout import CopaPolicy

paths.setup()
from modules.agent import Agent           # noqa: E402  (unmodified COPA)
from modules.coach import Coach           # noqa: E402
from modules.q_learner import QLearner    # noqa: E402


class CopaMethod:
    """Training / evaluation interface around one COPA-family baseline.

    Args:
        cfg: DyCon configuration (``cfg.method`` selects the baseline).
        dims: Environment sizes.
        train: Build the learner (True) or only the networks for evaluation (False).
    """
    dycon = False

    def __init__(self, cfg, dims, train=True):
        """Build the COPA agent (+ learner or + coach for evaluation)."""
        self.cfg = cfg
        self.ns = copa_namespace(cfg, dims, cfg.method)
        self.device = torch.device(cfg.device)
        self.mac = Agent(self.ns)
        if train:
            self.learner = QLearner(self.mac, self.ns)
            if cfg.device == 'cuda':
                self.learner.cuda()
            coach = getattr(self.learner, 'coach', None)
        else:
            self.learner = None
            self.mac.to(self.device)
            coach = Coach(self.ns).to(self.device) if self.ns.has_coach else None
        self.coach = coach
        self.policy = CopaPolicy(self.mac, coach, self.ns, self.device)

    def push(self, window):
        """Store a window in COPA's buffer as the tuple ``(O, E, C, M, MS, A, R)``."""
        self.learner.buffer.push(window['o'], window['e'], window['c'], window['m'],
                                 window['ms'], window['a'], window['r'])

    def update(self, T_r, logger, step):
        """One COPA learner update (COPA logs its own scalars)."""
        if len(self.learner.buffer) < self.learner.args.batch_size:
            return None
        self.learner.update(logger, step)
        return {}

    def save(self, path):
        """COPA's own checkpoint files (mac.th, mixer.th, opt.th, coach.th, vi.th) + checkpoint_meta.json."""
        from dycon.methods import write_meta
        self.learner.save_models(str(path))
        write_meta(path, self.cfg)

    def save_eval(self, path):
        """Save only the execution weights (``mac.th`` [+ ``coach.th``]), atomically - live snapshot."""
        from dycon.methods import save_atomic
        save_atomic(self.mac.state_dict(), f'{path}/mac.th')
        if self.coach is not None:
            save_atomic(self.coach.state_dict(), f'{path}/coach.th')

    def load_for_eval(self, path):
        """Load ``mac.th`` (+ ``coach.th``) strictly for greedy evaluation (same observation mode only)."""
        from dycon.methods import check_obs_mode
        check_obs_mode(path, self.cfg)
        kw = dict(map_location=self.device)
        self.mac.load_state_dict(torch.load(f'{path}/mac.th', **kw), strict=True)
        self.mac.eval()
        if self.coach is not None:
            self.coach.load_state_dict(torch.load(f'{path}/coach.th', **kw), strict=True)
            self.coach.eval()
