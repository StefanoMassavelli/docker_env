"""DyCon_Umbra1 one-round claim protocol (docs/UMBRA_IMPLEMENTATION.md section 8; deterministic, pure torch).

1. Each agent broadcasts its choice ``e_i`` and its value ``u~_i(e_i)``.
2. Contested candidates: resources and the invader (1..7). Scout anchors and home are never contested.
3. On a conflict heard on the claim round's links, the higher value keeps the target (ties: lower agent index).
4. A loser takes its best valid candidate that no heard claimant holds (contested ones only); one round only, so a
   second-choice clash stays a duplicate, and claims lost to the channel are not heard (duplicates possible, measured).

The claim round uses the LAST consensus round's links (the environment draws K rounds; deviation from the design's
extra K + 1 round, which would change the environment / channel code).
"""
import torch

NEG = -1e9


def contested(choice):
    """1 where the candidate is a resource or the invader."""
    return ((choice >= 1) & (choice <= 7))


def resolve(choice, util, valid, link, alive):
    """Post-claim choices ``[B,N]``.

    Args:
        choice ``[B,N]`` long, util ``[B,N,12]`` (price-adjusted utilities), valid ``[B,N,12]``,
        link ``[B,i,l]`` (1 where i hears l in the claim round), alive ``[B,N]``.
    """
    B, N, E = util.shape
    val = util.gather(-1, choice.unsqueeze(-1)).squeeze(-1)                              # [B,N]
    heard = link * alive.unsqueeze(1) * alive.unsqueeze(2)                               # [B,i,l]
    eye = torch.eye(N, device=util.device).unsqueeze(0)
    heard = heard * (1 - eye)
    same = (choice.unsqueeze(2) == choice.unsqueeze(1)).float() * contested(choice).float().unsqueeze(2)   # [B,i,l]
    idx = torch.arange(N, device=util.device)
    beats = (val.unsqueeze(1) > val.unsqueeze(2)) | ((val.unsqueeze(1) == val.unsqueeze(2)) & (idx.view(1, 1, N) < idx.view(1, N, 1)))
    lose = ((heard * same * beats.float()).sum(-1) > 0) & (alive > 0)                    # [B,i]
    # candidates held by heard claimants (contested only)
    taken = torch.zeros(B, N, E, device=util.device)
    oh = torch.nn.functional.one_hot(choice, E).float() * contested(choice).float().unsqueeze(-1)      # [B,l,E]
    taken = (torch.einsum('bil,ble->bie', heard, oh) > 0).float()
    alt = torch.where((valid > 0) & (taken == 0), util, torch.full_like(util, NEG)).argmax(-1)
    has_alt = ((valid > 0) & (taken == 0)).any(-1)
    return torch.where(lose & has_alt, alt, choice)
