"""DyCon v4.3 consensus rule: max-consensus of the claim tables under a fixed total order (pure torch, no parameters).

User 2026-12-17: the consensus is a set rule, not learned, with a proven convergence.

**Order (freshness first, user decision 2026-12-18).** A claim ``(a, p, src, ver, age)`` (encoding of
:mod:`dycon42.belief`; in v4.3 ``ver`` carries the claimant's priority of the step it made the claim) is ranked by the
lexicographic key, most significant first (larger wins):

    ``(-age, p, priority of the claimant, claimant index, job)``.

A younger claim always wins; among claims of the same age the larger certainty p wins; the last three fields only break
exact ties. The key holds every field of a claim, so it is injective on claims: it is a total order and ``max`` is
associative, commutative and idempotent (a semilattice). Unlike :func:`dycon42.belief.fuse` there is no tie-break by
the agent a claim came through (it would make the result depend on the order of fusion), and the freshness dominance
is global (over every claimant), not per claimant. There is no age discount (no ``gamma``) in the key.

*Why freshness first.* The first key, ``(p * gamma**age, priority of the claimant, claimant index, -age, job, p)``,
let an old claim with a high certainty beat a fresh one. Reviewer finding (2026-12-18): the teammates relay an agent's
OLD own claim back to it (for example an explored job, claimed with p = 1, now one step old: score 1 * 0.9 = 0.9) and
it beats the agent's fresh round-0 proposal (any p below 0.9), so the agent commits to a job it no longer proposes.
With freshness first a claim made in this step (age 0) beats every older claim about the same agent, whatever its p
(in the rounds 1..K; round 0 still merges the held table with the fresh proposals by v4.2's ``fuse_with``, which
ranks claims of different claimants by p * gamma**age, so a step-old TEAMMATE claim about the agent, e.g. p 0.99 ->
0.891, still beats a fresh own proposal with p 0.85 there; report Part 4.6 "residual stale-claim case", Part 7.4
item 1);
p only decides among claims of the same age (the teammates' predictions made in this step against the own claim).

**Theorem.** If during a step's rounds every agent sends its whole table in every round, the receive graph is fixed
and undirected and there is no delay (ages do not change while a claim is relayed), then after r rounds agent i holds,
for every column j, the maximum under the order above of the post-round-0 claims about j held by the agents within r
hops of i: the youngest of them, the most certain among the youngest, ties broken by the claimant's priority, then its
index, then the job. Proof: by induction on r, since one round replaces i's table with the max over i and its
neighbours, and max under a total order is associative, commutative and idempotent. Hence after D rounds (D = diameter
of i's connected component) every agent of the component holds the same table, the component's maximum; requirement
D <= K (= 3). :func:`comm_stats` measures how often this is met (``diam_gt_K``) and how often a component still
disagrees (``cons_disagree``; also caused by packet loss in a later round or by delay, outside the theorem's
assumptions). The theorem holds for any total order; the order only decides WHICH claim the component agrees on.
"""
import torch

from dycon42 import belief


def order_keys(p, a, src, ver, age):
    """The lexicographic key of a claim, most significant first (larger = wins): freshness, certainty, the claimant's
    priority, the claimant's index, the job. Every field of the claim is in the key, so the order is total."""
    return -age, p, ver, src.to(p.dtype), a.to(p.dtype)


def fuse(p, a, src, ver, age, valid):
    """Max over the last dimension (candidates) under the total order of :func:`order_keys`.

    Args:
        p, a, src, ver, age, valid: ``[..., Cand]`` candidate fields.

    Returns:
        ``(a, p, src, ver, age, valid)`` of the winner ``[...]`` (invalid where no candidate is valid).
    """
    ok = valid
    for k in order_keys(p, a, src, ver, age):
        kk = torch.where(ok, k, torch.full_like(k, -float('inf')))
        ok = ok & (kk == kk.amax(-1, keepdim=True))
    w = ok.float().argmax(-1, keepdim=True)                    # every remaining candidate is the same claim
    pick = lambda x: x.gather(-1, w).squeeze(-1)   # noqa: E731
    any_ok = valid.any(-1)
    return (pick(a), pick(p) * any_ok, torch.where(any_ok, pick(src), torch.full_like(pick(src), -1)),
            pick(ver) * any_ok, pick(age) * any_ok, any_ok)


def reach(A, r):
    """``[B, N, N]`` bool: l is within r hops of i in the undirected graph ``A`` (i itself included)."""
    N = A.shape[-1]
    eye = torch.eye(N, dtype=torch.bool, device=A.device).expand_as(A)
    step = (A | A.transpose(1, 2) | eye).float()
    R = eye.float()
    for _ in range(r):
        R = (R @ step).clamp(max=1.0)
    return R > 0


def comm_stats(heard, alive, C, m, K):
    """``(cons_disagree [B], diam_gt_K [B])`` of one step, as floats in {0, 1}.

    Args:
        heard: ``[B, i, l]`` i received l's message in round 0 (the step's graph, made undirected).
        alive: ``[B, N]``.
        C: ``[B, i, j, m + 2]`` the claim tables after the rounds.
        m: Number of jobs.
        K: Rounds per step.

    ``cons_disagree`` = two alive agents of one connected component hold different ``(job, claimant)`` tables;
    ``diam_gt_K`` = some component has a diameter larger than K.
    """
    al = alive > 0
    pair = al.unsqueeze(-1) & al.unsqueeze(-2)
    A = (heard > 0) & pair
    comp = reach(A, A.shape[-1] - 1) & pair
    diam = (comp & ~reach(A, K)).flatten(1).any(-1)
    a, p, src, ver, valid = belief.decode(C, m)
    tab = torch.stack([torch.where(valid, a, torch.full_like(a, -1)), src], -1)          # [B,i,j,2]
    differ = (tab.unsqueeze(2) != tab.unsqueeze(1)).flatten(3).any(-1)                  # [B,i,l]
    return (comp & differ).flatten(1).any(-1).float(), diam.float()
