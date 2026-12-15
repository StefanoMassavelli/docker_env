"""DyCon v4.2 claim tables: encoding, max fusion and change detection (pure torch, no parameters).

A **claim** of holder i about agent j is ``(a, p, src, ver)`` with an age (steps, kept in the carried ``age``):

* ``a``   latent job claimed for j (argmax of the claimant's logits);
* ``p``   its certainty = the claimant's softmax probability of ``a`` at T = 1 (the weight in the fusion);
* ``src`` the claimant (the agent whose proposal it is), -1 = no claim;
* ``ver`` the round of the step in which the claimant made it (0 = round-0 proposal, k + 1 = response in round k),
  so a claimant's newer claim replaces its older one within a step.

Encoded in the carried / sent tensor ``C [..., m + 2] = [p * onehot(a) (m); src + 1; ver]`` (all zeros = no claim), so
the message keys of the recorder and the learner (``L``, ``known``, ``age``, ``c``, ``psi``, ``alive``) are unchanged.

Fusion (docs/DYCON42_FEASIBILITY.md section 3.3): among the candidate claims about j (the one held and those received),
each claimant counts only with its freshest claim (smaller age, then higher ver); the winner is the largest
``p * gamma**age``; ties go to the higher priority of the agent the candidate came through.
"""
import torch
import torch.nn.functional as F

TIE = 1e-6          # weight of the priority in the score: only decides exact ties


def encode(a, p, src, ver, valid, m):
    """Claim fields ``[...]`` -> ``C [..., m + 2]`` (zeros where not valid)."""
    v = valid.to(p.dtype)
    oh = F.one_hot(a.clamp(0, m - 1).long(), m).to(p.dtype) * p.unsqueeze(-1)
    return torch.cat([oh, (src.to(p.dtype) + 1).unsqueeze(-1), ver.to(p.dtype).unsqueeze(-1)], -1) * v.unsqueeze(-1)


def decode(C, m):
    """``C [..., m + 2]`` -> ``(a long, p, src long, ver, valid bool)``; a claim is valid when its src is set."""
    p, a = C[..., :m].max(-1)
    src = (C[..., m] - 1).round().long()
    valid = src >= 0
    return a, p * valid, torch.where(valid, src, torch.full_like(src, -1)), C[..., m + 1] * valid, valid


def fuse(p, a, src, ver, age, valid, tieb, gamma):
    """Max fusion over the last dimension (candidates).

    Args:
        p, a, src, ver, age, valid, tieb: ``[..., Cand]`` candidate fields (``tieb`` = tie-break priority).
        gamma: Age discount of the score.

    Returns:
        ``(a, p, src, ver, age, valid)`` of the winner ``[...]`` (invalid where no candidate is valid).
    """
    same = (src.unsqueeze(-1) == src.unsqueeze(-2)) & valid.unsqueeze(-1) & valid.unsqueeze(-2)      # [.., c, c']
    a_c, a_o = age.unsqueeze(-1), age.unsqueeze(-2)
    newer = (a_o < a_c) | ((a_o == a_c) & (ver.unsqueeze(-2) > ver.unsqueeze(-1)))                  # c' fresher than c
    dominated = (same & newer).any(-1)
    ok = valid & ~dominated
    score = torch.where(ok, p * torch.pow(torch.full_like(age, float(gamma)), age) + TIE * tieb,
                        torch.full_like(p, -1.0))
    w = score.argmax(-1, keepdim=True)
    pick = lambda x: x.gather(-1, w).squeeze(-1)   # noqa: E731
    any_ok = ok.any(-1)
    return (pick(a), pick(p) * any_ok, torch.where(any_ok, pick(src), torch.full_like(pick(src), -1)),
            pick(ver) * any_ok, pick(age) * any_ok, any_ok)


def changed(C_new, age_new, C_old, age_old):
    """``[B, N]``: holder i's row changed (any claim, source, version or age)."""
    diff = (C_new != C_old).any(-1) | (age_new != age_old)
    return diff.any(-1)
