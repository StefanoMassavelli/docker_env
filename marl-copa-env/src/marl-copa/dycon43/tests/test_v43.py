"""DyCon v4.3 tests (user 2026-12-17): the set consensus rule (dycon43/consensus.py) and the v4.3 agent.

Run inside the container, from /root/marl-copa:  python3 -B -m unittest dycon43.tests.test_v43
"""
import csv
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch   # noqa: E402

from dycon43.install import install   # noqa: E402
install()
from dycon42 import belief   # noqa: E402
from dycon42.tests.common import DIMS, N, env_obs, run   # noqa: E402
from dycon43 import consensus as c43   # noqa: E402

CONFIG = ROOT / 'dycon43' / 'config' / 'v43.yaml'
M_JOBS = 5


def old_order_keys(gamma):
    """The first v4.3 key (2026-12-17, replaced 2026-12-18): ``(p * gamma**age, priority, claimant, -age, job, p)``."""
    def keys(p, a, src, ver, age):
        return p * torch.pow(torch.full_like(age, float(gamma)), age), ver, src.to(p.dtype), -age, a.to(p.dtype), p
    return keys


def cfg_of(**over):
    from dycon.config import load
    return load(CONFIG, dict(dict(device='cpu'), **over))


def random_tables(n, g):
    """``C [1, n, n, m + 2]``: random claims (job, p, claimant, priority, valid) and their ages ``[1, n, n]``."""
    a = torch.randint(0, M_JOBS, (1, n, n), generator=g)
    p = torch.rand(1, n, n, generator=g)
    src = torch.randint(0, n, (1, n, n), generator=g)
    ver = torch.rand(1, n, n, generator=g)
    valid = torch.rand(1, n, n, generator=g) > 0.3
    age = torch.randint(0, 3, (1, n, n), generator=g).float() * valid
    return belief.encode(a, p, src, ver, valid, M_JOBS), age


def rounds(C, age, A, K):
    """K synchronous rounds of the rule on the fixed undirected graph A ``[1, n, n]`` (no delay)."""
    n = A.shape[-1]
    nb = (A | A.transpose(1, 2) | torch.eye(n, dtype=torch.bool)).squeeze(0)      # i fuses its own + neighbours'
    for _ in range(K):
        a, p, s, v, val = belief.decode(C, M_JOBS)                                    # [1, l, j]
        cand = lambda x: x.squeeze(0).T.unsqueeze(0).expand(n, n, n)   # noqa: E731  [i, j, l]
        ok = val.squeeze(0).T.unsqueeze(0) & nb.unsqueeze(1)
        fa, fp, fs, fv, fage, fval = c43.fuse(cand(p), cand(a), cand(s), cand(v), cand(age), ok)
        C, age = belief.encode(fa, fp, fs, fv, fval, M_JOBS).unsqueeze(0), torch.where(fval, fage, 0 * fage).unsqueeze(0)
    return C, age


def diameter(A):
    n = A.shape[-1]
    for r in range(n):
        if c43.reach(A, r).all():
            return r
    return None


def random_connected(n, g):
    """Random connected undirected graph (a random spanning tree + random extra edges) ``[1, n, n]`` bool."""
    A = torch.zeros(n, n, dtype=torch.bool)
    order = torch.randperm(n, generator=g)
    for k in range(1, n):
        u, v = int(order[k]), int(order[int(torch.randint(0, k, (1,), generator=g))])
        A[u, v] = A[v, u] = True
    A |= (torch.rand(n, n, generator=g) > 0.6)
    A = A | A.T
    A.fill_diagonal_(False)
    return A.unsqueeze(0)


class TestRule(unittest.TestCase):

    def test_agreement_on_the_global_max_when_diameter_le_3(self):
        """(a) Theorem: connected graph with D <= 3 -> after 3 rounds every agent holds the global max of each column."""
        g = torch.Generator().manual_seed(0)
        tested = 0
        for n in range(2, 7):
            for _ in range(40):
                A = random_connected(n, g)
                if diameter(A) > 3:
                    continue
                C, age = random_tables(n, g)
                Cf, _ = rounds(C, age, A, 3)
                # global max per column: fuse every holder's claim about j at once
                a, p, s, v, val = belief.decode(C, M_JOBS)
                ga, gp, gs, gv, gage, gval = c43.fuse(p.transpose(1, 2), a.transpose(1, 2), s.transpose(1, 2),
                                                      v.transpose(1, 2), age.transpose(1, 2), val.transpose(1, 2))
                want = belief.encode(ga, gp, gs, gv, gval, M_JOBS)                    # [1, j, m + 2]
                self.assertTrue(torch.equal(Cf, want.unsqueeze(1).expand_as(Cf)), (n, A))
                dis, diam = c43.comm_stats(A.float(), torch.ones(1, n), Cf, M_JOBS, 3)
                self.assertEqual((float(dis), float(diam)), (0.0, 0.0))
                tested += 1
        self.assertGreater(tested, 100)

    def test_path_of_5_disagrees_after_3_rounds_and_is_flagged(self):
        """(b) Path 0-1-2-3-4 (D = 4): agent 4's claim about column 0 is the max but cannot reach agent 0 in 3 rounds."""
        n = 5
        A = torch.zeros(1, n, n, dtype=torch.bool)
        for k in range(n - 1):
            A[0, k, k + 1] = A[0, k + 1, k] = True
        a = torch.zeros(1, n, n, dtype=torch.long)
        p = torch.full((1, n, n), 0.5)
        p[0, 4, 0] = 0.9
        a[0, 4, 0] = 3
        src = torch.arange(n).view(1, n, 1).expand(1, n, n)
        C = belief.encode(a, p, src, torch.zeros(1, n, n), torch.ones(1, n, n, dtype=torch.bool), M_JOBS)
        Cf, _ = rounds(C, torch.zeros(1, n, n), A, 3)
        fa, _, fs, _, _ = belief.decode(Cf, M_JOBS)
        self.assertEqual((int(fa[0, 0, 0]), int(fs[0, 0, 0])), (0, 3))              # max of 0..3 (tie -> claimant 3)
        self.assertEqual((int(fa[0, 1, 0]), int(fs[0, 1, 0])), (3, 4))              # agent 1 has agent 4's
        dis, diam = c43.comm_stats(A.float(), torch.ones(1, n), Cf, M_JOBS, 3)
        self.assertEqual((float(dis), float(diam)), (1.0, 1.0))
        Cf4, _ = rounds(C, torch.zeros(1, n, n), A, 4)                                # D rounds suffice
        self.assertEqual(float(c43.comm_stats(A.float(), torch.ones(1, n), Cf4, M_JOBS, 4)[0]), 0.0)

    def test_semilattice(self):
        """(c) The fuse is idempotent, commutative and associative (random claims, many ties on p)."""
        g = torch.Generator().manual_seed(1)
        S = 400
        p = (torch.randint(0, 3, (S, 3), generator=g).float() + 1) / 4                # ties on p are frequent
        a = torch.randint(0, M_JOBS, (S, 3), generator=g)
        src = torch.randint(0, 4, (S, 3), generator=g)
        ver = torch.randint(0, 2, (S, 3), generator=g).float()
        age = torch.randint(0, 2, (S, 3), generator=g).float()
        valid = torch.rand(S, 3, generator=g) > 0.2
        f = lambda ix: c43.fuse(p[:, ix], a[:, ix], src[:, ix], ver[:, ix], age[:, ix], valid[:, ix])   # noqa: E731

        def same(x, y):                                                                # the winner's claim + age
            enc = lambda r: torch.cat([belief.encode(r[0], r[1], r[2], r[3], r[5], M_JOBS), r[4].unsqueeze(-1)], -1)   # noqa: E731
            return torch.equal(enc(x), enc(y))
        self.assertTrue(same(f([0, 0]), f([0])))                                       # idempotent (x v x = x)
        self.assertTrue(same(f([0, 1]), f([1, 0])))                                    # commutative
        self.assertTrue(same(f([0, 1, 2]), f([2, 0, 1])))
        ab = f([0, 1])                                                                 # (x v y) v z = x v (y v z)
        st2 = lambda r, k: torch.stack([r, k], -1)   # noqa: E731
        left = c43.fuse(st2(ab[1], p[:, 2]), st2(ab[0], a[:, 2]), st2(ab[2], src[:, 2]), st2(ab[3], ver[:, 2]),
                        st2(ab[4], age[:, 2]), st2(ab[5], valid[:, 2]))
        self.assertTrue(same(left, f([0, 1, 2])))

    def test_freshness_first(self):
        """User 2026-12-18: a younger claim beats an older one whatever the certainties (p = 0.1 at age 0 beats p = 1 at
        age 1, the case the first key p * gamma**age lost); same age -> the larger p; then priority, index, job."""
        one = torch.ones(1, 2, dtype=torch.bool)
        out = c43.fuse(torch.tensor([[1.0, 0.1]]), torch.tensor([[3, 1]]), torch.tensor([[0, 0]]),
                       torch.tensor([[0.9, 0.2]]), torch.tensor([[1.0, 0.0]]), one)
        self.assertEqual((int(out[0]), float(out[4])), (1, 0.0))
        out = c43.fuse(torch.tensor([[0.4, 0.6]]), torch.tensor([[3, 1]]), torch.tensor([[0, 1]]),
                       torch.tensor([[0.9, 0.2]]), torch.tensor([[2.0, 2.0]]), one)
        self.assertEqual(int(out[0]), 1)

    def test_key_is_injective(self):
        """Distinct claims (job, p, claimant, priority, age) never share a key: the order is total, so the max is unique
        (also under ties on every field but one)."""
        g = torch.Generator().manual_seed(2)
        S = 300
        fields = [torch.randint(0, 2, (S,), generator=g),                               # a
                  torch.randint(0, 2, (S,), generator=g).float() / 2 + 0.5,             # p
                  torch.randint(0, 2, (S,), generator=g),                               # src
                  torch.randint(0, 2, (S,), generator=g).float(),                       # ver
                  torch.randint(0, 2, (S,), generator=g).float()]                       # age
        a, p, src, ver, age = fields
        claims = torch.stack([a.float(), p, src.float(), ver, age], -1)
        keys = torch.stack(c43.order_keys(p, a, src, ver, age), -1)
        same_claim = (claims.unsqueeze(0) == claims.unsqueeze(1)).all(-1)
        same_key = (keys.unsqueeze(0) == keys.unsqueeze(1)).all(-1)
        self.assertTrue(torch.equal(same_claim, same_key))

    def test_claimant_priority_breaks_ties_not_the_route(self):
        """Equal score: the claimant with the higher priority (carried in ver) wins, wherever it comes from."""
        p = torch.tensor([[0.5, 0.5]])
        out = c43.fuse(p, torch.tensor([[1, 2]]), torch.tensor([[0, 1]]), torch.tensor([[0.2, 0.7]]),
                       torch.zeros(1, 2), torch.ones(1, 2, dtype=torch.bool))
        self.assertEqual(int(out[0]), 2)


class TestV43Agent(unittest.TestCase):

    def test_build_and_step_without_delta(self):
        """(d) Factory builds V43Agent, no Delta_self parameter, one forward_step on a small batch."""
        from dycon import learner
        from dycon43.agent import V43Agent
        cfg = cfg_of()
        torch.manual_seed(0)
        ag = learner.DyConAgent(cfg, DIMS)
        self.assertIsInstance(ag, V43Agent)
        self.assertFalse(any(k.startswith('delta.') for k, _ in ag.named_parameters()))
        self.assertFalse(hasattr(ag, 'delta'))
        obs = env_obs(cfg)
        q, st, aux = run(ag, obs, steps=1)
        B = obs['alive'].shape[0]
        self.assertEqual(q.shape, (B, N, 5))
        self.assertTrue(torch.isfinite(q).all())
        self.assertEqual(aux['cons_disagree'].shape, (B,))
        self.assertTrue(bool((aux['rounds'] == 3).all()))

    def test_round0_fresh_proposal_beats_held_stale_claim(self):
        """Round 0 is freshness first too: a held teammate claim (p 0.99, age 1) loses to the fresh own proposal (p 0.85)."""
        from dycon import learner
        ag = learner.DyConAgent(cfg_of(), DIMS)
        m = ag.m
        one = lambda v, dt=torch.float: torch.tensor([v], dtype=dt)   # noqa: E731
        held = belief.encode(one(2, torch.long), one(0.99), one(1, torch.long), one(0.5), one(True, torch.bool), m)
        new = belief.encode(one(4, torch.long), one(0.85), one(0, torch.long), one(0.2), one(True, torch.bool), m)
        C, age = ag.fuse_with(held, one(1.0), new, one(True, torch.bool), one(0.2))
        a, p, src, _, _ = belief.decode(C, m)
        self.assertEqual((int(a), int(src), float(age)), (4, 0, 0.0))
        self.assertAlmostEqual(float(p), 0.85, places=5)

    def test_same_init_as_v42_for_shared_modules(self):
        """Delta_self is built and deleted, so every other module starts as a seeded v4.2 agent (paired comparison)."""
        from dycon42.explicit import V42Agent
        from dycon43.agent import V43Agent
        torch.manual_seed(0)
        sd43 = V43Agent(cfg_of(), DIMS).state_dict()
        torch.manual_seed(0)
        sd42 = {k: v for k, v in V42Agent(cfg_of(), DIMS).state_dict().items() if not k.startswith('delta.')}
        self.assertEqual(set(sd43), set(sd42))
        self.assertTrue(all(torch.equal(sd43[k], sd42[k]) for k in sd42))

    def test_counter_on_the_agent(self):
        """The environment's round-0 graph, made undirected and fixed over the rounds, no delay: every alive agent of a
        component ends with the same table (here D <= 3). A path over the agents: the diameter flag is set."""
        from dycon43.agent import V43Agent
        cfg = cfg_of()
        torch.manual_seed(0)
        ag = V43Agent(cfg, DIMS)
        obs = env_obs(cfg, steps=6)
        g0 = obs['links'][:, :1]
        g0 = ((g0 + g0.transpose(-1, -2)) > 0).float()
        obs = dict(obs, links=g0.expand_as(obs['links']).clone(), delay=torch.zeros_like(obs['delay']))
        st, hist = ag.init_state(obs['alive']), []
        for _ in range(4):
            q, st, msgs, aux = ag.forward_step(obs, st, hist, 0.5)
            hist = (hist + [msgs])[-2:]
            self.assertEqual(float(aux['cons_disagree'].max()), 0.0)
            self.assertEqual(float(aux['diam_gt_K'].max()), 0.0)
        path = torch.zeros_like(obs['links'])
        for k in range(N - 1):
            path[..., k, k + 1] = path[..., k + 1, k] = 1
        po = dict(obs, links=path, alive=torch.ones_like(obs['alive']))
        _, _, _, aux = ag.forward_step(po, ag.init_state(po['alive']), [], 0.5)
        self.assertEqual(aux['diam_gt_K'].tolist(), [1.0] * po['alive'].shape[0])

    def test_relay_on_the_agent_matches_the_theorem(self):
        """Theorem on forward_step itself: fixed sparse graph of diameter 3 (path 0-1-2-3, 4 on 1, 5 on 2), no delay ->
        every final claim (i, j) is the max of the post-round-0 claims about j held within K hops of i (multi-hop relay)."""
        from dycon43.agent import V43Agent
        cfg = cfg_of()
        torch.manual_seed(0)
        ag = V43Agent(cfg, DIMS)
        obs = env_obs(cfg)
        B = obs['alive'].shape[0]
        A = torch.zeros(N, N)
        for u, v in ((0, 1), (1, 2), (2, 3), (1, 4), (2, 5)):
            A[u, v] = A[v, u] = 1
        obs = dict(obs, links=A.expand_as(obs['links']).clone(), delay=torch.zeros_like(obs['delay']),
                   alive=torch.ones_like(obs['alive']))
        R = c43.reach(A.bool().unsqueeze(0), ag.K).expand(B, N, N)
        self.assertFalse(c43.reach(A.bool().unsqueeze(0), ag.K - 1).all())            # 3 hops are really needed
        real, calls = c43.fuse, []

        def spy(*a):
            calls.append((a, real(*a)))
            return calls[-1][1]
        enc = lambda r: belief.encode(r[0], r[1], r[2], r[3], r[5], M_JOBS)   # noqa: E731
        st, hist = ag.init_state(obs['alive']), []
        with mock.patch.object(c43, 'fuse', spy):
            for _ in range(3):
                calls.clear()
                _, st, msgs, _ = ag.forward_step(obs, st, hist, 0.5)
                hist = (hist + [msgs])[-2:]
                held = [x[..., 0] for x in calls[-ag.K][0][:6]]                       # post-round-0 tables [B, l, j]
                cand = lambda x: x.transpose(1, 2).unsqueeze(1).expand(B, N, N, N)   # noqa: E731  [B, i, j, l]
                p, a, s, v, age, val = (cand(x) for x in held)
                want = real(p, a, s, v, age, val & R.unsqueeze(2))
                self.assertEqual(len(calls), ag.K + 1)                                  # round 0 + K rounds
                self.assertTrue(torch.equal(enc(calls[-1][1]), enc(want)))

    def test_relayed_old_own_claim_does_not_beat_the_fresh_proposal(self):
        """Reviewer finding 2026-12-18 on forward_step: agent w holds agent u's claim of the previous step (an explored
        job, p = 1) and relays it to agent u in round 1. Freshness first: u keeps and commits to its fresh round-0
        proposal (p < 0.9 = 1 * gamma), and w adopts it; under the first key (p * gamma**age) the old claim won (checked).
        Every job is made available (the job mask is all ones): an agent with one available job proposes it with
        p = 1, and then both keys keep the fresh claim; u is the first agent whose fresh p < 0.9 in every environment."""
        from dycon43.agent import V43Agent
        cfg = cfg_of()
        torch.manual_seed(0)
        ag = V43Agent(cfg, DIMS)
        ag.job_mask = lambda M, st, own, hold: torch.ones(*own.shape[:2], own.shape[1], M_JOBS)   # every job available
        obs_env = env_obs(cfg)
        B = obs_env['alive'].shape[0]
        real, calls = c43.fuse, []

        def spy(*a):
            calls.append((a, real(*a)))
            return calls[-1][1]

        def scenario(u, w):
            """``step(job_old, keys)``: one step after planting, in w's table, u's old claim ``(job_old, p = 1)`` (age 1
            at the step); w does not predict u (hc = 0), so the old claim survives w's round 0. Only u and w talk."""
            A = torch.zeros(N, N)
            A[u, w] = A[w, u] = 1
            obs = dict(obs_env, links=A.expand_as(obs_env['links']).clone(), delay=torch.zeros_like(obs_env['delay']),
                       alive=torch.ones_like(obs_env['alive']))
            _, st0, msgs, _ = ag.forward_step(obs, ag.init_state(obs['alive']), [], 0.5)

            def step(job_old, keys=None):
                st = {k: v.clone() for k, v in st0.items()}
                st['jeps'] = torch.zeros(B, N)                                         # no exploration in this step
                st['L'][:, w, u] = belief.encode(torch.as_tensor(job_old).long().expand(B), torch.ones(B),
                                                 torch.full((B,), u, dtype=torch.long), torch.full((B,), 0.99),
                                                 torch.ones(B, dtype=torch.bool), M_JOBS)
                st['age'][:, w, u], st['known'][:, w, u], st['hc'][:, w, u] = 0.0, 1.0, 0.0
                calls.clear()
                with mock.patch.object(c43, 'fuse', spy), \
                        mock.patch.object(c43, 'order_keys', keys or c43.order_keys):
                    _, _, _, aux = ag.forward_step(obs, st, [msgs], 0.5)
                held = [x[..., 0] for x in calls[-ag.K][0][:6]]                           # post-round-0 tables [B, l, j]
                return held, calls[-1][1], aux
            return step

        for u in range(N):
            w = (u + 1) % N
            step = scenario(u, w)
            held, _, _ = step(0)
            if bool((held[0][:, u, u] < 0.9).all()):
                break
        else:
            self.fail('no agent with a fresh proposal p < 0.9 in every environment: the case cannot be built')
        fresh_job = held[1][:, u, u].long()
        old_job = (fresh_job + 1) % M_JOBS                                             # a job u no longer proposes
        held, fin, aux = step(old_job)
        p, a, s, v, age, val = held
        # set-up: u holds its fresh proposal (age 0, p < 0.9), w the old claim about u (age 1, p = 1)
        self.assertTrue(bool((s[:, u, u] == u).all() and (age[:, u, u] == 0).all() and (p[:, u, u] < 0.9).all()))
        self.assertTrue(torch.equal(a[:, u, u], fresh_job))
        self.assertTrue(bool((s[:, w, u] == u).all() and (age[:, w, u] == 1).all() and (p[:, w, u] == 1).all()))
        self.assertTrue(torch.equal(a[:, w, u], old_job))
        fa, fp, fs, fv, fage, fval = fin                                               # final tables [B, i, j]
        for i in (u, w):                                                               # both agree on the fresh claim
            self.assertTrue(torch.equal(fa[:, i, u], fresh_job))
            self.assertTrue(torch.equal(fp[:, i, u], p[:, u, u]))
            self.assertEqual(float(fage[:, i, u].abs().max()), 0.0)
        self.assertTrue(torch.equal(aux['job'][:, u], fresh_job))                      # and u commits to it
        _, fin_old, aux_old = step(old_job, old_order_keys(ag.gamma_age))              # the first key: the old claim won
        self.assertTrue(torch.equal(fin_old[0][:, u, u], old_job))
        self.assertTrue(torch.equal(aux_old['job'][:, u], old_job))

    def test_refusals(self):
        from dycon43.agent import V43Agent
        with self.assertRaisesRegex(ValueError, 'fixed_rounds'):
            V43Agent(cfg_of(v42=dict(fixed_rounds=False)), DIMS)
        for over in (dict(v42=dict(predict_teammates=False)), dict(v42=dict(certainty='flat')),
                     dict(v42=dict(q_reads_ctx=False)), dict(v4=dict(gru_reset_every=1))):
            with self.assertRaisesRegex(ValueError, 'not implemented in v4.3'):
                V43Agent(cfg_of(**over), DIMS)

    def test_child_rewrite(self):
        from dycon43.install import rewrite_cmd
        for pre in ('dycon', 'dycon4', 'dycon5', 'dycon42'):
            self.assertEqual(rewrite_cmd(['py', '-m', pre + '.train']), ['py', '-m', 'dycon43.train'])
        self.assertEqual(rewrite_cmd(['py', '-m', 'dycon42.viz']), ['py', '-m', 'dycon42.viz'])


class TestV43Smoke(unittest.TestCase):

    def test_train_smoke(self):
        """(e) dycon43.train end to end, CPU, 1500 env steps, output in a temporary folder."""
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load(CONFIG.read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            conf['strategy_matrix'] = False
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon43.train', '--tag', 'v43_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1500', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1500,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            want = {'q_loss', 'job_loss', 'pred_loss', 'int_loss', 'rounds_used', 'cons_disagree', 'diam_gt_K'}
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in want]
            self.assertEqual({r['tag'] for r in rows}, want)
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))


if __name__ == '__main__':
    unittest.main()
