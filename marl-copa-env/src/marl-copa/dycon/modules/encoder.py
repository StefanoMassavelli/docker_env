"""Local attention encoder (brief, per-step algorithm, step 1: "Encode").

``e_i = MHA over the entities visible to agent i`` (mask ``M_i``). The
multi-head attention block is COPA's :class:`modules.attention.MHA` (same
parameters and math; the DyCon subclass :class:`MHA` below only drops COPA's
per-call NaN debug check, which forced a GPU sync);
only the input layers differ between observation modes:

* **Mode A** (nominal, identical to the COPA/A-QMIX agent encoder): agent
  tokens ``[o_l; c_l; onehot(a_prev_l)]`` for every agent slot and entity
  tokens ``e_k`` for the 8 landmarks, attended with agent i's own visibility
  mask ``m_i`` (radius rho_o). Hidden tokens get exactly zero attention weight
  in COPA's MHA (softmax * mask, renormalised), so ``e_i`` depends only on what
  agent i can see.
* **Mode B** (onboard sensing): each agent has its own egocentric token set.
  The own token is ``[ob_self_i; c_i; onehot(a_prev_i)]``, the others are the
  mode-B tracks ``ob_tok_i`` (mask ``ob_mask_i``). The token sets of all agents
  are processed as a batch of size B*N with a single query each, so the MHA
  module itself is untouched.

After attention, a small MLP (``personal``, as in COPA's agent) produces ``e_i``.

Reconnect ``obs`` option (``rc_dim > 0``): one extra **ghost-teammate token** per
agent, ``rc_i`` (:class:`dycon.reconnect.GhostTracker`), visible to agent i only.
Mode A appends N tokens with an identity visibility block; mode B appends one
token to each agent's own set.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon import paths

paths.setup()
from modules.attention import MHA as CopaMHA   # noqa: E402  (unmodified COPA module)


class MHA(CopaMHA):
    """COPA's :class:`modules.attention.MHA` with the same parameters and the same math, minus its debug check.

    COPA's forward runs ``if torch.isnan(QK_T).sum() > 0: pdb.set_trace()`` for every
    head of every call: a GPU -> CPU synchronisation that stops the CPU from queueing
    work ahead of the GPU (and would hang a background run in pdb). This subclass runs
    the identical operations in the identical order without that check, so outputs are
    bit-identical (tests/test_dycon_speed.py) and saved weights load unchanged (same
    parameter names). It also indexes the heads instead of iterating the
    ``ParameterList``, which ``torch.compile`` can trace (fast math, ``cfg.fast``).
    """
    def forward(self, x, m):
        """``x [batch, n, input_dim]``, ``m [batch, n_agents, n]`` -> ``[batch, n_agents, hidden_dim]``."""
        n_agents = m.shape[1]
        h = self.encode(x)
        ha = h[:, :n_agents].contiguous()
        outputs = []
        for k in range(len(self.WQs)):
            Q = (ha @ self.WQs[k].unsqueeze(0))
            K = (h @ self.WKs[k].unsqueeze(0))
            V = (h @ self.WVs[k].unsqueeze(0))
            QK_T = Q.bmm(K.transpose(1, 2)) * self.scale
            QK_T = F.softmax(QK_T, dim=-1)
            QK_T = QK_T * m
            prob = QK_T / (QK_T.sum(-1, keepdims=True) + 1e-12)
            z = prob.bmm(V)
            outputs.append(z.unsqueeze(1))
        output = torch.cat(outputs, dim=1)
        return output.mean(1)

from dycon.env.sensing import SELF_DIM, TOKEN_DIM   # noqa: E402,F401


class LocalEncoder(nn.Module):
    """Encode agent i's local observation into ``e_i`` ([B, N, hidden]).

    Args:
        mode: ``'A'`` or ``'B'``.
        observation_dim, attribute_dim, entity_dim: COPA input sizes (14, 4, 7).
        n_actions: Number of actions (one-hot previous action).
        hidden: Hidden size (brief: 128).
        n_head: Attention heads (brief: 4).
    """
    def __init__(self, mode, observation_dim, attribute_dim, entity_dim, n_actions, hidden, n_head, rc_dim=0,
                 self_dim=SELF_DIM):
        """Build the input projections, COPA's MHA and the output MLP (+ the ghost token if ``rc_dim``)."""
        super().__init__()
        self.mode = mode
        self.na = n_actions
        self.rc_dim = rc_dim
        if mode == 'A':
            self.agent_encode = nn.Linear(observation_dim + attribute_dim + n_actions, hidden)
            self.other_encode = nn.Linear(entity_dim, hidden)
        else:
            self.agent_encode = nn.Linear(self_dim + attribute_dim + n_actions, hidden)   # 12, or 18 with --ego
            self.other_encode = nn.Linear(TOKEN_DIM, hidden)
        self.mha = MHA(input_dim=hidden, hidden_dim=hidden, n_heads=n_head)
        self.personal = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        if rc_dim:
            self.ghost_encode = nn.Linear(rc_dim, hidden)

    def forward(self, obs, c, a_prev_onehot):
        """Compute ``e`` for all agents.

        Args:
            obs: Dict of local tensors. Mode A: ``o [B,N,do]``, ``e [B,L,de]``,
                ``m [B,N,N+L]``. Mode B: ``ob_self [B,N,12]``, ``ob_tok [B,N,N+L,10]``,
                ``ob_mask [B,N,N+L]``.
            c: Own characteristics, centred (c - 0.5), [B, N, dc].
            a_prev_onehot: [B, N, n_actions].

        Returns:
            ``e`` of shape [B, N, hidden].
        """
        if self.mode == 'A':
            ha = self.agent_encode(torch.cat([obs['o'], c, a_prev_onehot], -1))   # [B,N,h]
            he = self.other_encode(obs['e'])                                       # [B,L,h]
            x = torch.cat([ha, he], 1)                                             # [B,N+L,h]
            m = obs['m']
            if self.rc_dim:                                                        # ghost token i -> agent i only
                N = ha.shape[1]
                x = torch.cat([x, self.ghost_encode(obs['rc'])], 1)
                eye = torch.eye(N, device=m.device).expand(m.shape[0], N, N) * obs['alive'].unsqueeze(-1)
                m = torch.cat([m, eye], -1)
            return self.personal(self.mha(x, m))
        B, N = c.shape[:2]
        own = self.agent_encode(torch.cat([obs['ob_self'], c, a_prev_onehot], -1)).view(B * N, 1, -1)
        tok = self.other_encode(obs['ob_tok']).view(B * N, obs['ob_tok'].shape[2], -1)
        x = torch.cat([own, tok], 1)                                               # [B*N,1+N+L,h]
        mask = torch.cat([torch.ones(B * N, 1, 1, device=c.device),
                          obs['ob_mask'].reshape(B * N, 1, -1)], -1)               # own token always visible
        if self.rc_dim:                                                            # own ghost token, always visible
            x = torch.cat([x, self.ghost_encode(obs['rc']).view(B * N, 1, -1)], 1)
            mask = torch.cat([mask, torch.ones(B * N, 1, 1, device=c.device)], -1)
        return self.personal(self.mha(x, mask)).view(B, N, -1)
