"""DyCon v4 plan consensus: explicit psi, a per-job proposal scorer and a masked plan.

Everything else is the v2 consensus of :class:`dycon.modules.consensus.PlanConsensus`, unchanged
(join / relay / age bookkeeping, the alpha-EMA initial plan, the K rounds of logit averaging with the
attention key ``[c_l; psi_l]``, the local term f_loc, row expiry).

* psi_i is the explicit vector of :func:`dycon4.tasks.psi_from_map` (own position, held colour, map);
  there is no learned ``W_psi`` (replaced by :class:`NoPsi`, no parameters).
* Proposal (replaces the MLP g_theta), one scorer shared by every job type t, agent i and row j:

      s_ijt = w2^T ReLU(W_e e_i + W_c c_j + W_f f_ijt + b1) + b2

  with ``f_ijt`` of :func:`dycon4.tasks.proposal_features`. The characteristics c_j enter here (and in the
  attention keys): this is where c reaches the action (user, 2026-11-25).
* Plan: ``P_i[j] = softmax((L_i[j] - inf * (1 - a_ij)) / T_r)`` with the availability a of
  :func:`dycon4.tasks.availability`; ``z_i = P_i[i, :]``.
* Joiners: ``h^0 = 0`` unless ``v4.joiner_from_psi`` (then v2's ``phi_w(sum_l w_l psi_l)``).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dycon.modules.consensus import NEG, PlanConsensus
from dycon4.tasks import D_PSI, N_FEAT


class NoPsi(nn.Module):
    """Stand-in for ``W_psi``: an empty output, so the base ``prepare(.., extra=psi)`` sends the explicit psi."""
    def forward(self, e):
        """``[B, N, 0]``."""
        return e[..., :0]


class V4Consensus(PlanConsensus):
    """v2 consensus with the explicit psi, the per-job scorer and the availability mask.

    Args: as :class:`PlanConsensus` (``d_psi`` is fixed to :data:`dycon4.tasks.D_PSI`), plus
        ``joiner_from_psi`` (keep ``phi_w``).
    """
    def __init__(self, hidden, d_c, m, n_head, K, alpha, eps, tau_exp, eps_loc, age_increment, joiner_from_psi=False):
        """Base modules, minus W_psi / g_theta (and phi_w unless joiner_from_psi), plus the scorer."""
        super().__init__(hidden, d_c, D_PSI, m, n_head, K, alpha, eps, tau_exp, eps_loc, age_increment)
        del self.g_theta
        self.W_psi = NoPsi()
        self.joiner_from_psi = bool(joiner_from_psi)
        if not self.joiner_from_psi:
            del self.phi_w
        self.prop_e = nn.Linear(hidden, hidden)                 # W_e e_i + b1
        self.prop_c = nn.Linear(d_c, hidden, bias=False)        # W_c c_j
        self.prop_f = nn.Linear(N_FEAT, hidden, bias=False)     # W_f f_ijt
        self.prop_out = nn.Linear(hidden, 1)                    # w2, b2

    def proposal(self, e, cc, feats):
        """``g [B, i, j, m]`` from e_i, the cached c_j and the features f_ijt."""
        pre = self.prop_e(e)[:, :, None, None, :] + self.prop_c(cc)[:, :, :, None, :] + self.prop_f(feats)
        return self.prop_out(F.relu(pre)).squeeze(-1)

    def initial_plan(self, state, e, feats):
        """``L^(0) = alpha L^(K,prev) + (1 - alpha) g`` on rows with a cached (c_j, psi_j), as in v2."""
        g = self.proposal(e, state['cc'], feats)
        use = (state['known'] * state['hc']).unsqueeze(-1)
        L0 = use * (self.alpha * state['L'] + (1 - self.alpha) * g) + (1 - use) * state['L']
        return L0 * state['known'].unsqueeze(-1)

    def join_hidden(self, e, inbox0, link0, alive, join, h_prev):
        """``h^0 = 0`` for joiners (v4 default); v2's rule with ``joiner_from_psi``."""
        if self.joiner_from_psi:
            return super().join_hidden(e, inbox0, link0, alive, join, h_prev)
        j = join.unsqueeze(-1)
        return (1 - j) * h_prev * alive.unsqueeze(-1)

    def plan(self, state, T_r, avail):
        """Masked plan: unavailable jobs get probability 0; ``z_i = P_i[i, :]``."""
        logits = torch.where(avail > 0, state['L'] / T_r, torch.full_like(state['L'], NEG))
        P = F.softmax(logits, dim=-1) * state['known'].unsqueeze(-1)
        idx = torch.arange(P.shape[1], device=P.device)
        return P, P[:, idx, idx]
