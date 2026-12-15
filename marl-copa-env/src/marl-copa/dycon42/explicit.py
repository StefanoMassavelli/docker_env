"""DyCon v4.2: the v42 belief-row consensus (softmax certainty, max fusion, dynamic rounds) on v4's EXPLICIT jobs
(user, 2026-12-13: "a 6 seeds DyCon6 run using explicit jobs like DyCon4, but still with a dynamic number of rounds";
aim: learn to differentiate in a complementary way and so get more reward).

What changes against :class:`dycon42.agent.V42LatentAgent` (``v42.jobs: explicit``); everything else is v42:

* **jobs** = v4's five named jobs (``dycon4.tasks.JOBS``: harvest red / green / blue, intercept, scout), not latent;
* **availability** = v4's mask (:func:`dycon4.tasks.availability`): a harvest job needs a known present resource of
  that colour (or the agent carries that colour), intercept needs a known invader, scout is always allowed. Proposals,
  responses, exploration and the value target pi* only use allowed jobs;
* **own decoding** = v4's deterministic rule (:func:`dycon4.tasks.decode_targets`) on the CLAIM table: the claimed jobs
  of the teammates enter v4's greedy matching (two harvesters of one colour take different resources; scouts spread
  on the guard ring), once per candidate own job (so tau_t and the entry of every job are known for the response);
* **teammates' targets** in the context tokens: holder i decodes j's claimed job from its own map and j's cached
  position / held item (nearest present resource of the colour, home if j carries, the invader, the ring for scout);
* **entries**: 0-7 = map entries, 8 = none (scout ring point, or no target). ``L_int``: the own job's entry vs the
  entry reached 12 steps later (scout never matches an entry).

No public decoder (the decoding is fixed, as in v4), so no parameter of v42's pointer exists here.
"""
import torch
import torch.nn.functional as F

from dycon4 import tasks
from dycon5 import jobs
from dycon42 import belief
from dycon42.agent import V42LatentAgent

NONE = tasks.N_LM                         # entry index "no map entry" (scout ring point / no target)


class V42Agent(V42LatentAgent):
    """v42 with v4's explicit jobs (``cfg.v42.jobs: explicit``); see the module docstring."""
    N_SLOT = tasks.N_LM + 1
    explicit = True

    def __init__(self, cfg, dims):
        super().__init__(cfg, dims)
        if self.m != tasks.N_JOBS:
            raise ValueError('DyCon v4.2 needs model.n_roles = %d (v4 jobs)' % tasks.N_JOBS)
        del self.pub                                                       # the decoding is v4's fixed rule

    # ------------------------------------------------------------------ jobs
    def job_mask(self, M, st, own, hold):
        """v4's availability ``[B, i, j, 5]``; the own row uses the agent's own held item."""
        B, N = own.shape[:2]
        av = tasks.availability(M, st['cpsi'])                                          # [B,i,j,5]
        av_own = tasks.availability(M, torch.cat([own, hold], -1).unsqueeze(2))[:, :, 0]  # [B,i,5]
        idx = torch.arange(N, device=own.device)
        av = av.clone()
        av[:, idx, idx] = av_own
        return av

    def own_decode(self, M, own, hold, C=None, st=None):
        """v4's decoding of every candidate own job against the claimed jobs of the teammates.

        Returns ``(tau [B,N,5,5], w [B,N,5,8], w, entry [B,N,5], target [B,N,5,2])``; ``w`` = one-hot of the entry
        (no gradient: the decoding has no parameters).
        """
        B, N = own.shape[:2]
        m = self.m
        dev = own.device
        idx = torch.arange(N, device=dev)
        a, p, src, ver, valid = belief.decode(C, m)
        P = F.one_hot(a, m).float() * valid.unsqueeze(-1).float()
        known = valid.float().clone()
        known[:, idx, idx] = 1.0
        inp = dict(own=own, hold=hold)
        taus, tgts = [], []
        for t in range(m):
            forced = torch.full((B, N), t, dtype=torch.long, device=dev)
            tau, tgt, _ = tasks.decode_targets(P, known, st['hc'], st['cpsi'], M, inp, self.prm, own_job=forced)
            taus.append(tau)
            tgts.append(tgt)
        tau_all = torch.stack(taus, 2)                                                  # [B,N,5,5]
        target = torch.stack(tgts, 2)                                                   # [B,N,5,2]
        entry = self._entries(M, target, tau_all[..., 3])
        w = F.one_hot(entry, NONE + 1)[..., :NONE].float()
        return tau_all, w, w, entry, target

    @staticmethod
    def _entries(M, target, has):
        """Map entry of each candidate target ``[B,N,5]``: harvest = the matched resource (or home when carrying),
        intercept = 7, scout / no target = NONE."""
        pos = M[..., tasks.F_X:tasks.F_Y + 1]                                           # [B,N,8,2]
        pres = jobs.slot_present(M)                                                     # [B,N,8]
        d = (target.unsqueeze(3) - pos.unsqueeze(2)).norm(dim=-1)                      # [B,N,5,8]
        d = torch.where(pres.unsqueeze(2) > 0, d, torch.full_like(d, tasks.BIG))
        d[..., tasks.INVADER] = tasks.BIG                                               # intercept aims one step ahead
        dmin, arg = d.min(-1)
        entry = torch.where(dmin < 1e-4, arg, torch.full_like(arg, NONE))
        entry[:, :, tasks.INTERCEPT] = tasks.INVADER
        entry[:, :, tasks.SCOUT] = NONE
        return torch.where(has > 0, entry, torch.full_like(entry, NONE))

    def mate_targets(self, a, st, M):
        """Holder i's decoding of j's claimed v4 job ``a [B,i,j]`` (no matching: nearest instance from p_j)."""
        B, N = a.shape[:2]
        dev = a.device
        p_j = st['cpsi'][..., :2]                                                       # [B,i,j,2]
        hold_j = st['cpsi'][..., 2:2 + tasks.N_HOLD]
        carry = hold_j[..., 0] < 0.5
        pos = M[..., tasks.F_X:tasks.F_Y + 1]                                           # [B,i,8,2]
        pres = jobs.slot_present(M)                                                     # [B,i,8]
        lm = torch.tensor(tasks.HARVEST_LM, device=dev)[a.clamp(max=2)]                 # [B,i,j,2]
        pos_e = pos.unsqueeze(2).expand(B, N, N, tasks.N_LM, 2)
        inst = torch.gather(pos_e, 3, lm.unsqueeze(-1).expand(B, N, N, 2, 2))           # [B,i,j,2,2]
        ok = torch.gather(pres.unsqueeze(2).expand(B, N, N, tasks.N_LM), 3, lm)         # [B,i,j,2]
        d = torch.where(ok > 0, (inst - p_j.unsqueeze(3)).norm(dim=-1), torch.full_like(ok, tasks.BIG))
        k = d.argmin(-1, keepdim=True)
        h_slot = torch.where(ok.amax(-1) > 0, lm.gather(-1, k).squeeze(-1), torch.full_like(a, NONE))
        h_slot = torch.where(carry, torch.full_like(a, tasks.HOME), h_slot)
        i_slot = torch.where(pres[..., tasks.INVADER].unsqueeze(-1).expand(B, N, N) > 0,
                             torch.full_like(a, tasks.INVADER), torch.full_like(a, NONE))
        sl = torch.where(a < tasks.INTERCEPT, h_slot, torch.where(a == tasks.INTERCEPT, i_slot, torch.full_like(a, NONE)))
        g = sl.clamp(max=NONE - 1)
        tgt = torch.gather(pos_e, 3, g.view(B, N, N, 1, 1).expand(B, N, N, 1, 2)).squeeze(3)
        ring = self.prm.scout_r * p_j / p_j.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scout = (a == tasks.SCOUT).unsqueeze(-1)
        tgt = torch.where(scout, ring, tgt)
        has = sl < NONE
        tgt = torch.where(has.unsqueeze(-1) | scout, tgt, torch.zeros_like(tgt))
        known = torch.where(has, torch.ones_like(p_j[..., 0]), (a == tasks.SCOUT).float())
        age = torch.where(has, M[..., tasks.F_AGE].gather(-1, g.view(B, N, N)), torch.zeros_like(known))
        return sl, tgt, known, age


__all__ = ['V42Agent', 'NONE']
