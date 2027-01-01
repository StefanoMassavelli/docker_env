"""Baselines (A-QMIX, A-QMIX-full, COPA, COPA w/o VI) on the dynamic environment.

The networks and the learner are COPA's unmodified ``Agent``, ``Coach`` and
``QLearner`` (``copa/modules``); only the environment loop is DyCon's, so the
baselines see exactly the same scenarios, joins/leaves and metrics as DyCon.
The radio channel does not affect them: COPA's coach is omniscient by design
(it broadcasts from the full state every ``centralized_every`` steps) and
A-QMIX does not communicate. In observation mode B only the agent's input changes (:class:`AgentB`).
"""
import numpy as np
import torch
import torch.nn as nn

from dycon import paths
from dycon.env.sensing import TOKEN_DIM, self_dim
from dycon.learner import copa_namespace
from dycon.rollout import CopaPolicy

paths.setup()
from modules.agent import Agent           # noqa: E402  (unmodified COPA)
from modules.coach import Coach           # noqa: E402
from modules.q_learner import QLearner    # noqa: E402


class AgentB(Agent):
    """COPA's agent in observation mode B: own sensor token + own tracks instead of the disc view. Coach, mixer and learner
    are COPA's and still see the full state.

    COPA's learner hands the visibility mask ``m`` to the agent without reading it, so ``m`` carries everything the robot
    senses: ``[tracks' mask; own token; tracks]`` (:func:`pack_b`).
    """
    def __init__(self, ns, d_self):
        super().__init__(ns)
        self.d_self = d_self
        self.agent_encode = nn.Linear(d_self + ns.attribute_dim + self.na, ns.agent_hidden_dim)
        self.other_encode = nn.Linear(TOKEN_DIM, ns.agent_hidden_dim)

    def forward(self, o, e, c, m, ms, rnn_hidden, prev_a, a=None):
        B, N = c.shape[:2]
        n = (m.shape[-1] - self.d_self) // (1 + TOKEN_DIM)
        mask, own, tok = m.split([n, self.d_self, n * TOKEN_DIM], -1)
        alive = ms.sum(-1, keepdim=True).gt(0).float()
        x = torch.cat([self.agent_encode(torch.cat([own, c, self.action_embedding(prev_a)], -1)).unsqueeze(2),
                       self.other_encode(tok.reshape(B, N, n, TOKEN_DIM))], 2)
        vis = torch.cat([alive, mask * alive], -1)
        h = self.personal_hidden(x.reshape(B * N, n + 1, -1), vis.reshape(B * N, 1, n + 1)).view(B, N, -1)
        qa, rnn_hidden = self.q(h, rnn_hidden)
        if a is not None:
            qa = qa.gather(dim=-1, index=a.unsqueeze(-1)).squeeze(-1)
        return qa, h, None, rnn_hidden


def pack_b(obs):
    """Mode-B observation of every robot as one array ``[B, N, n + d_self + n * TOKEN_DIM]`` (see :class:`AgentB`)."""
    tok = np.asarray(obs['ob_tok'])
    return np.concatenate([obs['ob_mask'], obs['ob_self'], tok.reshape(*tok.shape[:2], -1)], -1).astype(np.float32)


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
        mode_b = cfg.obs.mode == 'B'
        self.mac = AgentB(self.ns, self_dim(bool(cfg.obs.get('ego', False)))) if mode_b else Agent(self.ns)
        if train:
            self.learner = QLearner(self.mac, self.ns)
            if mode_b and hasattr(self.learner, 'vi'):                 # VI reads the visibility mask itself: cut it out of ``m``
                self.learner.vi.register_forward_pre_hook(
                    lambda _, x: (*x[:3], x[3][..., :x[0].shape[2] + x[1].shape[2]], *x[4:]))
            if cfg.device == 'cuda':
                self.learner.cuda()
            coach = getattr(self.learner, 'coach', None)
        else:
            self.learner = None
            self.mac.to(self.device)
            coach = Coach(self.ns).to(self.device) if self.ns.has_coach else None
        self.coach = coach
        self.policy = CopaPolicy(self.mac, coach, self.ns, self.device, pack_b if mode_b else None)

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
