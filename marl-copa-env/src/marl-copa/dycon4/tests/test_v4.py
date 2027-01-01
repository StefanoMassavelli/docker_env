"""DyCon v4 (user, 2026-11-25): map, plan decoding, agent, patch layer, end to end.

Run inside the container, from /root/marl-copa:  python3 -B -m unittest discover -s dycon4/tests -t .
"""
import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    HAS_TORCH = True
except ImportError:      # pragma: no cover - host without torch
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[2]
DATA = Path('results') / '2026-12-07_v4' / 'data'   # a main-run data folder of the 2026-12-17 layout
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if HAS_TORCH:
    from dycon4.install import V4_CONFIG, install
    install()
    from dycon4 import tasks
    from dycon4.tasks import F_AGE, F_INFO, F_PRES, HARVEST_LM, INTERCEPT, INVADER, SCOUT

N = 6
DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)


def v4_cfg(**over):
    """v4 configuration on the CPU (+ nested overrides)."""
    from dycon.config import load
    return load(V4_CONFIG, dict(dict(device='cpu'), **over))


def prm_A():
    return tasks.MapParams.from_cfg(v4_cfg())


def inputs(B=1, own=None, hold=None, seen=None, pos=None, age=None):
    """Hand-made :func:`tasks.local_inputs` (mode A frame)."""
    z = torch.zeros
    h = z(B, N, 4)
    h[..., 0] = 1
    return dict(own=z(B, N, 2) if own is None else own, hold=h if hold is None else hold, home=z(B, N, 2),
                seen=z(B, N, 8) if seen is None else seen, pos=z(B, N, 8, 2) if pos is None else pos,
                age=z(B, N, 8) if age is None else age)


def sight(k, xy, agents=(0,)):
    """Agents in ``agents`` see landmark k at ``xy``."""
    seen, pos = torch.zeros(1, N, 8), torch.zeros(1, N, 8, 2)
    for i in agents:
        seen[0, i, k] = 1
        pos[0, i, k] = torch.tensor(xy)
    return seen, pos


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestMap(unittest.TestCase):
    """Map memory: sighting, ageing / expiry, invader prediction, seen-empty, merge."""

    def setUp(self):
        self.prm = prm_A()
        self.alive = torch.ones(1, N)

    def test_sighting_and_home(self):
        seen, pos = sight(2, (0.5, 0.2))
        M = tasks.observe(tasks.init_map(1, N, 'cpu'), inputs(seen=seen, pos=pos, own=torch.full((1, N, 2), -0.8)),
                          self.prm, self.alive)
        self.assertEqual(M[0, 0, 2].tolist(), [1.0, 1.0, 0.5, 0.20000000298023224, 0.0])
        self.assertEqual(M[0, 1, 2, F_INFO].item(), 0.0)                 # another agent saw nothing
        self.assertTrue(torch.all(M[0, :, 0, F_INFO] == 1))              # home always known

    def test_ageing_and_expiry(self):
        seen, pos = sight(2, (0.5, 0.2))
        far = torch.full((1, N, 2), -0.8)
        M = tasks.observe(tasks.init_map(1, N, 'cpu'), inputs(seen=seen, pos=pos, own=far), self.prm, self.alive)
        for _ in range(60):
            M = tasks.observe(M, inputs(own=far), self.prm, self.alive)
        self.assertEqual((M[0, 0, 2, F_INFO].item(), M[0, 0, 2, F_AGE].item()), (1.0, 60.0))
        M = tasks.observe(M, inputs(own=far), self.prm, self.alive)
        self.assertEqual(M[0, 0, 2].abs().sum().item(), 0.0)              # expired: unknown

    def test_invader_prediction_and_breach(self):
        seen, pos = sight(INVADER, (0.6, 0.0))
        far = torch.full((1, N, 2), -0.8)
        M = tasks.observe(tasks.init_map(1, N, 'cpu'), inputs(seen=seen, pos=pos, own=far), self.prm, self.alive)
        M = tasks.observe(M, inputs(own=far), self.prm, self.alive)
        self.assertAlmostEqual(M[0, 0, INVADER, 2].item(), 0.55, places=5)   # moved 0.05 towards home
        for _ in range(8):                                                   # 0.15 after 9 moves: still present
            M = tasks.observe(M, inputs(own=far), self.prm, self.alive)
        self.assertEqual(M[0, 0, INVADER, F_PRES].item(), 1.0)
        M = tasks.observe(M, inputs(own=far), self.prm, self.alive)          # 0.10 <= 0.12
        self.assertEqual(M[0, 0, INVADER, F_INFO].item(), 1.0)
        self.assertEqual(M[0, 0, INVADER, F_PRES].item(), 0.0)              # at the breach radius: absent

    def test_seen_empty_mode_A(self):
        seen, pos = sight(3, (0.5, 0.5))
        own = torch.zeros(1, N, 2)
        own[0, 0] = torch.tensor([-0.5, -0.5])
        M = tasks.observe(tasks.init_map(1, N, 'cpu'), inputs(seen=seen, pos=pos, own=own), self.prm, self.alive)
        own[0, 0] = torch.tensor([0.45, 0.5])                                # back there; nothing seen
        M = tasks.observe(M, inputs(own=own), self.prm, self.alive)
        self.assertEqual(M[0, 0, 3, :2].tolist(), [1.0, 0.0])                # known absent
        self.assertEqual(M[0, 0, 3, F_AGE].item(), 0.0)                      # a fresh fact

    def test_merge_freshest_wins_with_delay(self):
        far = torch.full((1, N, 2), -0.8)
        M = tasks.init_map(1, N, 'cpu')
        s0, p0 = sight(2, (0.5, 0.2), agents=(0,))
        M = tasks.observe(M, inputs(seen=s0, pos=p0, own=far), self.prm, self.alive)
        for _ in range(5):                                                   # agent 0's report: 5 steps old
            M = tasks.observe(M, inputs(own=far), self.prm, self.alive)
        s1, p1 = sight(2, (0.6, 0.3), agents=(1,))
        M = tasks.observe(M, inputs(seen=s1, pos=p1, own=far), self.prm, self.alive)   # agent 1: age 0 (agent 0: 6)
        psi = tasks.psi_from_map(far[0], inputs()['hold'][0], M[0], self.prm).unsqueeze(0)
        direct = torch.zeros(1, N, N)
        direct[0, 0, 1] = direct[0, 1, 0] = direct[0, 2, 0] = 1
        out = tasks.merge(M, psi, direct, torch.tensor([2]), self.prm, self.alive)
        self.assertAlmostEqual(out[0, 0, 2, 2].item(), 0.6, places=5)        # 0 takes 1's fresher entry
        self.assertEqual(out[0, 0, 2, F_AGE].item(), 2.0)                    # age 0 + delay 2
        self.assertAlmostEqual(out[0, 1, 2, 2].item(), 0.6, places=5)        # 1 keeps its own (0's is older)
        self.assertEqual(out[0, 2, 2, F_AGE].item(), 8.0)                    # 2 learns 0's entry: 6 + 2


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestDecode(unittest.TestCase):
    """Plan decoding: interchangeable instances, carrying, scouts; targets are never means of positions."""

    def setUp(self):
        self.prm = prm_A()

    def world(self, jobs, own, hold_colour=None, invader=None):
        """Agent 0's view: all N rows known and cached; plan = one-hot ``jobs``; reds at (0.5, 0) and (-0.5, 0)."""
        P = torch.zeros(1, N, N, 5)
        for j, t in enumerate(jobs):
            P[0, :, j, t] = 1
        known = torch.ones(1, N, N)
        hold = torch.zeros(1, N, 4)
        hold[..., 0] = 1
        for j, colour in (hold_colour or {}).items():
            hold[0, j] = 0
            hold[0, j, colour] = 1
        own_t = torch.tensor(own, dtype=torch.float).view(1, N, 2)
        cpsi = torch.zeros(1, N, N, tasks.D_PSI)
        cpsi[..., :2] = own_t.unsqueeze(1)
        cpsi[..., 2:6] = hold.unsqueeze(1)
        M = torch.zeros(1, N, 8, 5)
        M[..., 0, :2] = 1                                                        # home at the origin
        for k, xy in ((HARVEST_LM[0][0], (0.5, 0.0)), (HARVEST_LM[0][1], (-0.5, 0.0))):
            M[..., k, :4] = torch.tensor([1.0, 1.0, *xy])
        if invader is not None:
            M[..., INVADER, :4] = torch.tensor([1.0, 1.0, *invader])
        inp = dict(own=own_t, hold=hold)
        return tasks.decode_targets(P, known, known, cpsi, M, inp, self.prm), M

    def test_two_reds_two_agents(self):
        own = [(0.4, 0.0), (0.45, 0.0)] + [(0.0, 0.9)] * 4                       # both nearer to the red at +0.5
        (tau, target, job), _ = self.world([0, 0, SCOUT, SCOUT, SCOUT, SCOUT], own)
        self.assertEqual(job[0, :2].tolist(), [0, 0])
        self.assertEqual(target[0, 1].tolist(), [0.5, 0.0])                     # closest pair first: agent 1
        self.assertEqual(target[0, 0].tolist(), [-0.5, 0.0])                    # agent 0 gets the other red
        self.assertEqual(tau[0, 0, 3].item(), 1.0)

    def test_carrying(self):
        own = [(0.4, 0.0), (0.3, 0.3)] + [(0.0, 0.9)] * 4
        jobs = [0, INTERCEPT, SCOUT, SCOUT, SCOUT, SCOUT]
        (tau, target, _), M = self.world(jobs, own, hold_colour={0: 2, 1: 1}, invader=(0.6, 0.6))
        self.assertEqual(target[0, 0].tolist(), [0.0, 0.0])                     # harvest while carrying: home
        exp = 0.6 - 0.05 / math.sqrt(2)
        self.assertAlmostEqual(target[0, 1, 0].item(), exp, places=5)          # intercept while carrying: invader
        cpsi = torch.zeros(1, N, N, tasks.D_PSI)
        cpsi[..., 2] = 1
        cpsi[0, :, 1, 2], cpsi[0, :, 1, 3] = 0, 1                               # row 1 carries red
        avail = tasks.availability(M, cpsi)
        self.assertEqual(avail[0, 0, 1, INTERCEPT].item(), 1.0)                 # intercept stays open while carrying

    def test_scouts_distinct_and_targets_never_means(self):
        own = [(0.1 * j, -0.2) for j in range(N)]
        (_, target, job), M = self.world([SCOUT, SCOUT, SCOUT, 0, 0, 0], own)
        pts = {tuple(round(v, 4) for v in target[0, i].tolist()) for i in range(3)}
        self.assertEqual(len(pts), 3)
        for i in range(3):
            self.assertAlmostEqual(target[0, i].norm().item(), self.prm.scout_r, places=5)
        legal = {tuple(round(v, 4) for v in M[0, 0, k, 2:4].tolist()) for k in range(8)}
        for i in range(3, N):                                                    # harvest targets: a map position
            self.assertIn(tuple(round(v, 4) for v in target[0, i].tolist()), legal)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestAgent(unittest.TestCase):
    """V4Agent on real environment observations."""

    @staticmethod
    def env_obs(cfg, steps=5, B=2):
        from dycon.env.vec_env import VecEnv
        from dycon.rollout import local_view, to_torch
        venv = VecEnv(cfg, B, 0, in_process=True)
        obs = venv.reset()
        for _ in range(steps):
            obs, _, _, _ = venv.step(torch.randint(0, 5, (B, N)).numpy())
        venv.close()
        return local_view(to_torch(obs, 'cpu'), cfg.obs.mode)

    def run_agent(self, cfg, obs, state=None, c=None):
        from dycon4.agent import V4Agent
        torch.manual_seed(0)
        ag = V4Agent(cfg, DIMS)
        obs = dict(obs, c=obs['c'] if c is None else c)
        state = ag.init_state(obs['alive']) if state is None else state
        return ag, ag.forward_step(obs, state, [], 0.7)

    def test_shapes_modes_and_K(self):
        for mode, extra in (('A', {}), ('B', {'ego': True})):
            for K in (3, 0):
                cfg = v4_cfg(obs=dict(mode=mode, **extra), consensus={'K': K})
                obs = self.env_obs(cfg)
                ag, (q, st, msgs, aux) = self.run_agent(cfg, obs)
                with self.subTest(mode=mode, K=K):
                    B = obs['alive'].shape[0]
                    self.assertEqual(tuple(q.shape), (B, N, 5))
                    self.assertEqual(len(msgs), K)
                    self.assertEqual(tuple(st['map'].shape), (B, N, 8, 5))
                    sums = aux['P'].sum(-1)
                    self.assertTrue(torch.allclose(sums, aux['known'], atol=1e-5))
                    avail = tasks.availability(st['map'], st['cpsi'])
                    self.assertEqual(float((aux['P'] * (1 - avail)).abs().max()), 0.0)   # masked jobs: P = 0
                    self.assertTrue(torch.isfinite(q).all())

    def test_refusals(self):
        from dycon4.agent import V4Agent
        cfg = v4_cfg()
        obs = self.env_obs(cfg, steps=0)
        ag = V4Agent(cfg, DIMS)
        with self.assertRaises(ValueError):
            ag.forward_step(dict(obs, ms=obs['m']), ag.init_state(obs['alive']), [], 0.7)   # global mask refused
        with self.assertRaises(ValueError):
            V4Agent(v4_cfg(obs=dict(mode='B')), DIMS)                                   # mode B without --ego
        with self.assertRaises(ValueError):
            V4Agent(v4_cfg(model=dict(n_roles=3)), DIMS)

    def test_c_reaches_action_only_through_the_plan(self):
        cfg = v4_cfg()
        obs = self.env_obs(cfg)
        c2 = obs['c'].clone()
        c2[:, :, :3] = 1 - c2[:, :, :3]
        ag, (q1, s1, _, a1) = self.run_agent(cfg, obs)
        _, (q2, s2, _, a2) = self.run_agent(cfg, obs, c=c2)
        self.assertTrue(torch.equal(a1['e'], a2['e']))                   # encoder never sees c
        self.assertTrue(torch.equal(a1['h'], a2['h']))                   # neither does the memory
        self.assertFalse(torch.allclose(a1['own_logits'], a2['own_logits']))   # the plan does
        self.assertEqual(ag.q_head[0].in_features, 128 + 5 + tasks.TAU_DIM)    # Q-head input [h; z; tau], no c

    def test_map_share_switch(self):
        """share_map false: messages and averaging stay, but the map is only the agent's own sightings."""
        base = v4_cfg()
        obs = self.env_obs(base, steps=10)
        obs = dict(obs, delay=torch.zeros_like(obs['delay']))             # no history: delayed messages would not arrive
        _, (_, s_on, m_on, a_on) = self.run_agent(base, obs)
        off = v4_cfg(v4=dict(share_map=False))
        _, (_, s_off, m_off, a_off) = self.run_agent(off, obs)
        _, (_, s_k0, _, _) = self.run_agent(v4_cfg(consensus={'K': 0}), obs)
        self.assertTrue(torch.equal(s_off['map'], s_k0['map']))           # nothing merged: own sightings only
        self.assertEqual(len(m_off), len(m_on))                           # messages still sent
        self.assertTrue(torch.equal(a_off['known'], a_on['known']))       # the same teammates' rows are held
        self.assertGreater(float(a_off['known'].sum()), float(obs['alive'].sum()))   # rows beyond the own one
        if not torch.equal(s_on['map'], s_k0['map']):                     # some agent learnt something from a teammate
            self.assertFalse(torch.equal(s_on['map'], s_off['map']))

    def test_job_exploration_and_replay(self):
        """eps 0 -> argmax job; eps 1 -> sampled available jobs; the same stored state replays the same jobs."""
        from dycon4.agent import V4Agent
        cfg = v4_cfg()
        obs = self.env_obs(cfg, steps=10)
        obs = dict(obs, delay=torch.zeros_like(obs['delay']))
        torch.manual_seed(0)
        ag = V4Agent(cfg, DIMS)
        idx = torch.arange(N)
        st0 = ag.init_state(obs['alive'])
        with torch.no_grad():
            _, s1, _, a0 = ag.forward_step(obs, st0, [], 1.0)                    # jeps = 0 (init)
            P0 = a0['P'][:, idx, idx]
            greedy = torch.where(P0 > 0, P0, torch.full_like(P0, -1.0)).argmax(-1)
            alive = obs['alive'] > 0
            self.assertTrue(torch.equal(a0['job'][alive], greedy[alive]))
            self.assertFalse(torch.equal(s1['jseed'], st0['jseed']))           # the seed advances
            hot = dict(st0, jeps=torch.ones_like(st0['jeps']))
            jobs = []
            for k in range(20):
                seed = torch.full_like(st0['jseed'], float(1000 + 37 * k))
                _, _, _, a = ag.forward_step(obs, dict(hot, jseed=seed), [], 1.0)
                jobs.append(a['job'][alive])
                again = ag.forward_step(obs, dict(hot, jseed=seed.clone()), [], 1.0)[3]['job']
                self.assertTrue(torch.equal(again, a['job']))                    # replay from the stored state
            self.assertGreater(len(set(torch.cat(jobs).tolist())), 1)           # exploration varies the job
            scout_only = all(set(j.tolist()) <= {4} for j in jobs)
            self.assertFalse(scout_only)

    def test_candidate_targets_and_job_loss(self):
        from dycon4.agent import V4Agent
        cfg = v4_cfg()
        obs = self.env_obs(cfg, steps=10)
        obs = dict(obs, delay=torch.zeros_like(obs['delay']))
        torch.manual_seed(0)
        ag = V4Agent(cfg, DIMS)
        ag._job_losses.clear()
        q, st, _, aux = ag.forward_step(obs, ag.init_state(obs['alive']), [], 1.0)    # grad enabled: L_job collected
        self.assertEqual(len(ag._job_losses), 1)
        l_job = ag._job_losses.pop()
        self.assertTrue(torch.isfinite(l_job))
        l_job.backward()
        self.assertIsNone(ag.q_head[0].weight.grad)                             # the critic is not trained by L_job
        self.assertGreater(float(ag.consensus.prop_f.weight.grad.abs().sum()), 0.0)   # the plan is
        inp = tasks.local_inputs(obs, 'A', obs['alive'])
        with torch.no_grad():
            M = st['map']
            cand = tasks.candidate_taus(aux['P'], aux['known'], st['hc'], st['cpsi'], M, inp, ag.prm)
            tau = tasks.decode_targets(aux['P'], aux['known'], st['hc'], st['cpsi'], M, inp, ag.prm)[0]
        idx = torch.arange(N)
        own = aux['job']
        pick = cand[torch.arange(cand.shape[0]).view(-1, 1), idx.view(1, -1), own.clamp_min(0)]
        alive = obs['alive'] > 0
        self.assertTrue(torch.allclose(pick[alive], tau[alive], atol=1e-6))   # candidate of the own job = decoded target

    def test_gru_reset_every(self):
        """v4.gru_reset_every = 5: h is ignored at steps 5, 10, ... (memory window 1..5), carried otherwise."""
        cfg = v4_cfg(v4=dict(gru_reset_every=5))
        obs = self.env_obs(cfg)
        from dycon4.agent import V4Agent
        torch.manual_seed(0)
        ag = V4Agent(cfg, DIMS)
        st = ag.init_state(obs['alive'])
        with torch.no_grad():
            def h_after(tstep, h):
                s = dict(st, tstep=torch.full_like(st['tstep'], float(tstep)), h=h)
                return ag.forward_step(obs, s, [], 0.7)[3]['h'], ag.forward_step(obs, s, [], 0.7)[1]['tstep']
            hot, cold = torch.randn_like(st['h']), torch.zeros_like(st['h'])
            a, t5 = h_after(5, hot)
            b, _ = h_after(5, cold)
            self.assertTrue(torch.allclose(a, b))                        # step 5: previous memory dropped
            c, _ = h_after(4, hot)
            d, _ = h_after(4, cold)
            self.assertFalse(torch.allclose(c, d))                       # step 4: memory carried
            self.assertTrue(torch.equal(t5, torch.full_like(t5, 6.0)))  # the counter advances (replayed by the learner)

    def test_map_tracks_nearest_of_several_invaders(self):
        """With extra invader entities the map's invader slot holds the nearest seen invader."""
        B = 1
        o = torch.zeros(B, N, 14)
        o[0, 0, 2:4] = torch.tensor([0.5, 0.0])                          # agent 0 at (0.5, 0)
        e = torch.zeros(B, 10, 7)
        e[0, 7, :2] = torch.tensor([0.9, 0.0])                           # invader 1: 0.4 away
        e[0, 8, :2] = torch.tensor([0.6, 0.0])                           # invader 2: 0.1 away (nearest)
        e[0, 9, :2] = torch.tensor([0.5, 0.05])                          # invader 3: nearer, but not seen
        m = torch.zeros(B, N, N + 10)
        m[0, 0, N + 7] = m[0, 0, N + 8] = 1
        alive = torch.ones(B, N)
        inp = tasks.local_inputs(dict(o=o, e=e, m=m), 'A', alive)
        self.assertEqual(float(inp['seen'][0, 0, INVADER]), 1.0)
        self.assertTrue(torch.allclose(inp['pos'][0, 0, INVADER], torch.tensor([0.6, 0.0])))
        self.assertEqual(tuple(inp['pos'].shape), (B, N, 8, 2))

    def test_joiner_starts_from_zero(self):
        cfg = v4_cfg()
        obs = self.env_obs(cfg)
        from dycon4.agent import V4Agent
        torch.manual_seed(0)
        ag = V4Agent(cfg, DIMS)
        st = ag.init_state(obs['alive'])
        st['alive'] = st['alive'].clone()
        st['alive'][:, 0] = 0                                             # agent 0 joins now
        hot = dict(st, h=torch.randn_like(st['h']))
        cold = dict(st, h=st['h'].clone())
        cold['h'][:, 1:] = hot['h'][:, 1:]
        h_hot = ag.forward_step(obs, hot, [], 0.7)[3]['h']
        h_cold = ag.forward_step(obs, cold, [], 0.7)[3]['h']
        self.assertTrue(torch.allclose(h_hot[:, 0], h_cold[:, 0]))       # joiner: previous memory ignored


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestConsensusTiming(unittest.TestCase):
    """Consensus timing ablation (2026-12-07): v4.replan_every / v4.replan_on_events."""

    def agent(self, **v4):
        from dycon4.agent import V4Agent
        cfg = v4_cfg(v4=v4) if v4 else v4_cfg()
        torch.manual_seed(0)
        return cfg, V4Agent(cfg, DIMS)

    def test_all_replanning_equals_v4(self):
        """When every agent replans, the gated path gives exactly the v4 step (same outputs, same messages)."""
        cfg0, ag0 = self.agent()
        _, ag1 = self.agent(replan_every=1, replan_on_events=True)   # gated, but r = alive at every step
        self.assertFalse(ag0.gated)
        self.assertTrue(ag1.gated)
        obs = TestAgent.env_obs(cfg0)
        with torch.no_grad():
            s0, s1 = ag0.init_state(obs['alive']), ag1.init_state(obs['alive'])
            for t in range(3):
                q0, s0, m0, a0 = ag0.forward_step(obs, s0, [], 0.7)
                q1, s1, m1, a1 = ag1.forward_step(obs, s1, [], 0.7)
                self.assertTrue(torch.equal(a1['replan'], obs['alive']))
                self.assertTrue(torch.allclose(q0, q1, atol=1e-6))
                self.assertTrue(torch.allclose(a0['L'], a1['L'], atol=1e-6))
                self.assertTrue(all(torch.equal(x['alive'], y['alive']) for x, y in zip(m0, m1)))

    def test_every_4_holds_plan_and_sends_nothing(self):
        """replan_every = 4: step 0 replans; at steps 1-3 nobody sends and the plan logits are held; step 4 replans."""
        cfg, ag = self.agent(replan_every=4)
        obs = TestAgent.env_obs(cfg)
        alive = obs['alive']
        with torch.no_grad():
            st = ag.init_state(alive)
            _, st, msgs, aux = ag.forward_step(obs, st, [], 0.7)            # tstep 0
            self.assertTrue(torch.equal(aux['replan'], alive))
            self.assertGreater(float(msgs[0]['alive'].sum()), 0)
            L1 = st['L'].clone()
            _, st2, msgs2, aux2 = ag.forward_step(obs, st, [], 0.7)         # tstep 1: held
            self.assertEqual(float(aux2['replan'].sum()), 0.0)
            self.assertTrue(all(float(m['alive'].sum()) == 0.0 for m in msgs2))
            both = (st['known'] * st2['known']).unsqueeze(-1)
            self.assertTrue(torch.allclose(st2['L'] * both, L1 * both))
            s4 = dict(st2, tstep=torch.full_like(st2['tstep'], 4.0))
            _, _, msgs4, aux4 = ag.forward_step(obs, s4, [], 0.7)           # tstep 4: replans again
            self.assertTrue(torch.equal(aux4['replan'], alive))

    def test_event_trigger_and_one_hop(self):
        """replan_on_events only: with an unchanged view nobody replans; an agent that sees something new to its map
        replans, and so does every agent that hears it over a round-0 link."""
        cfg, ag = self.agent(replan_every=0, replan_on_events=True)
        obs = TestAgent.env_obs(cfg)
        alive = obs['alive']
        with torch.no_grad():
            st = ag.init_state(alive)
            _, st, _, _ = ag.forward_step(obs, st, [], 0.7)                 # tstep 0: everybody replans
            _, _, _, aux = ag.forward_step(obs, st, [], 0.7)                # same view: nothing new
            self.assertEqual(float(aux['replan'].sum()), 0.0)
            inp = tasks.local_inputs(obs, cfg.obs.mode, alive)
            seen_any = (inp['seen'][..., 1:].sum(-1) > 0).float() * alive  # landmarks other than home in view
            b, i = [int(x) for x in torch.nonzero(seen_any)[0]] if seen_any.sum() > 0 else (None, None)
            if b is None:
                self.skipTest('no agent sees a landmark in this sample')
            forgot = st['map'].clone()
            forgot[b, i] = 0                                                # agent i forgets its map: its sightings are new
            _, _, _, aux2 = ag.forward_step(obs, dict(st, map=forgot), [], 0.7)
            r = aux2['replan'][b]
            self.assertEqual(float(r[i]), 1.0)
            heard = obs['links'][b, 0][:, i] * alive[b]                    # agents receiving i's round-0 message
            for j in range(N):
                if j != i:
                    self.assertEqual(float(r[j]), float(heard[j] > 0), j)

    def test_refusal(self):
        from dycon4.agent import check_config
        with self.assertRaises(ValueError):
            check_config(v4_cfg(v4=dict(replan_every=0)))                  # never replanning is not a policy


class TestAQBaselines(unittest.TestCase):
    """Fair baselines: A-QMIX network + carried memory (+ own map, + v4 radio, + full mask) in the DyCon learner."""

    ARMS = ('aq_gru', 'aq_mem', 'aq_comm', 'aqf_mem', 'aqf_comm')

    @staticmethod
    def cfg(arm):
        from dycon.config import load
        return load(V4_CONFIG.parent / ('%s.yaml' % arm), {'device': 'cpu'})

    def obs(self, cfg, full):
        o = TestAgent.env_obs(cfg, steps=10)
        o = dict(o, delay=torch.zeros_like(o['delay']))
        if full:
            from dycon.env.vec_env import VecEnv
            from dycon.rollout import to_torch
            venv = VecEnv(cfg, 2, 0, in_process=True)
            raw = venv.reset()
            for _ in range(10):
                raw, _, _, _ = venv.step(torch.randint(0, 5, (2, N)).numpy())
            venv.close()
            full_obs = to_torch(raw, 'cpu')
            from dycon.rollout import local_view
            o = dict(local_view(full_obs, 'A'), ms=full_obs['ms'], delay=torch.zeros_like(full_obs['delay']))
        return o

    def build(self, arm):
        from dycon import learner
        torch.manual_seed(0)
        cfg = self.cfg(arm)
        return cfg, learner.DyConAgent(cfg, DIMS)

    def test_variants(self):
        from dycon4.aqmix_comm import AQAgent
        for arm in self.ARMS:
            cfg, ag = self.build(arm)
            with self.subTest(arm=arm):
                self.assertIsInstance(ag, AQAgent)
                o = self.obs(cfg, ag.full)
                st = ag.init_state(o['alive'])
                q, s1, msgs, aux = ag.forward_step(o, st, [], 1.0)
                B = o['alive'].shape[0]
                self.assertEqual(tuple(q.shape), (B, N, 5))
                self.assertTrue(torch.isfinite(q).all())
                self.assertEqual(len(msgs), 3 if 'comm' in arm else 0)           # gru / mem send nothing
                self.assertEqual(hasattr(ag, 'map_encode'), arm != 'aq_gru')
                self.assertEqual(hasattr(ag, 'mate_encode'), 'comm' in arm)
                self.assertGreater(float(s1['h'].abs().sum()), 0.0)              # carried memory
                q2 = ag.forward_step(o, {k: v.clone() for k, v in st.items()}, [], 1.0)[0]
                self.assertTrue(torch.equal(q, q2))                              # replay from the stored state
                if 'comm' in arm:
                    self.assertGreater(float(aux['heard'].sum()), 0.0)
                    self.assertTrue(all(float(m['known'].sum()) == 0.0 for m in msgs))   # no plan rows sent

    def test_map_own_vs_shared(self):
        _, mem = self.build('aq_mem')
        cfg, comm = self.build('aq_comm')
        o = self.obs(cfg, False)
        s_mem = mem.forward_step(o, mem.init_state(o['alive']), [], 1.0)[1]
        s_comm = comm.forward_step(o, comm.init_state(o['alive']), [], 1.0)[1]
        own = tasks.observe(tasks.init_map(*o['alive'].shape, o['alive'].device),
                            tasks.local_inputs(o, 'A', o['alive']), mem.prm, o['alive'])
        self.assertTrue(torch.equal(s_mem['map'], own))                         # mem: own sightings only
        self.assertFalse(torch.equal(s_comm['map'], own))                       # comm: merged maps

    def test_ladder_steps(self):
        """Paper ladder 2-4 (2027-01-01): 6 numbers + skills on the radio; no map shared; memory only from step 3, map from step 4."""
        for arm, carry, mp in (('ladder2_radio', False, False), ('ladder3_gru', True, False), ('ladder4_map', True, True)):
            with self.subTest(arm=arm):
                cfg, ag = self.build(arm)
                o = self.obs(cfg, False)
                st = ag.init_state(o['alive'])
                q, s1, msgs, aux = ag.forward_step(o, st, [], 1.0)
                self.assertEqual([tuple(m['psi'].shape[1:]) for m in msgs], [(N, 6)] * 3)
                self.assertGreater(float(aux['heard'].sum()), 0.0)
                own = tasks.observe(st['map'], tasks.local_inputs(o, 'A', o['alive'], True), ag.prm, o['alive'])
                self.assertTrue(torch.equal(s1['map'], own))                                  # never merged
                self.assertEqual(torch.equal(s1['h'], aux['e']), not carry)                   # stock one-step memory or GRU
                other = dict(st, map=own.flip(1))
                self.assertEqual(torch.equal(ag.forward_step(o, other, [], 1.0)[0], q), not mp)
                deaf = dict(o, links=torch.zeros_like(o['links']))
                self.assertFalse(torch.equal(ag.forward_step(deaf, st, [], 1.0)[0], q))      # the radio is used

    def test_full_mask_and_locality(self):
        cfg_l, loc = self.build('aq_mem')
        cfg_f, full = self.build('aqf_mem')
        o = self.obs(cfg_f, True)
        o_loc = {k: v for k, v in o.items() if k != 'ms'}
        with self.assertRaises(ValueError):
            loc.forward_step(o, loc.init_state(o['alive']), [], 1.0)            # ms refused by the local agent
        # a landmark agent 0 does not see but that exists: only the full agent's e_0 changes when it moves
        k = next(k for k in range(8) if o['m'][0, 0, N + k] == 0 and o['ms'][0, 0, N + k] > 0)
        moved = o['e'].clone()
        moved[0, k, :2] += 0.3
        e_l = [loc.forward_step(dict(o_loc, e=ee), loc.init_state(o['alive']), [], 1.0)[3]['e'][0, 0]
               for ee in (o['e'], moved)]
        e_f = [full.forward_step(dict(o, e=ee), full.init_state(o['alive']), [], 1.0)[3]['e'][0, 0]
               for ee in (o['e'], moved)]
        self.assertTrue(torch.allclose(e_l[0], e_l[1], atol=1e-5))                 # equal up to float rounding
        self.assertFalse(torch.allclose(e_f[0], e_f[1], atol=1e-3))

    def test_train_and_evaluate_comm(self):
        import csv
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load((V4_CONFIG.parent / 'aq_comm.yaml').read_text())
            conf['training'] = dict(conf['training'], batch_size=16, buffer_size=2000)
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon4.train', '--tag', 'aq_unittest', '--device', 'cpu', '--seed', '1001',
                   '--total_steps', '1200', '--n_envs', '2', '--checkpoint-every', '1000', '--train-only',
                   '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in ('q_loss', 'total_loss')]
            self.assertTrue(rows and all(math.isfinite(float(r['value'])) for r in rows))
            ckpt = sorted((out / 'checkpoints').iterdir())[-1]
            from dycon4 import evaluate
            got = {}
            for name, extra in (('base', []), ('K0', ['--K', '0'])):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(evaluate.main(['--checkpoint', str(ckpt), '--scenario_set', 'S5', '--episodes', '1',
                                                    '--n_envs', '1', '--device', 'cpu', '--output', str(tmp / name)] + extra), 0)
                got[name] = json.loads((tmp / name / 'summary.json').read_text())['sets']['S5']['M7_bytes_per_step']['mean']
            self.assertGreater(got['base'], 0.0)
            self.assertEqual(got['K0'], 0.0)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestNoPlanQ(unittest.TestCase):
    """noplanQ arm (2026-12-10): the plan has no path to the action; the own map enters the encoder as tokens."""

    @staticmethod
    def cfg(**over):
        from dycon.config import load
        return load(V4_CONFIG.parent / 'v4_noplanq.yaml', dict(dict(device='cpu'), **over))

    def build(self, cfg=None):
        from dycon4.agent_noplan import V4NoPlanQAgent
        torch.manual_seed(0)
        return V4NoPlanQAgent(cfg or self.cfg(), DIMS)

    def test_factory_and_shapes(self):
        from dycon import learner
        from dycon4.agent import V4_STATE_KEYS
        from dycon4.agent_noplan import V4NoPlanQAgent
        cfg = self.cfg()
        ag = learner.DyConAgent(cfg, DIMS)
        self.assertIsInstance(ag, V4NoPlanQAgent)
        self.assertEqual(learner.STATE_KEYS, V4_STATE_KEYS)
        self.assertEqual(ag.q_head[0].in_features, 128)                     # Q reads only h
        self.assertEqual(ag.rnn.input_size, 128 + 5)                        # GRU reads [e; a_prev]
        self.assertTrue(ag.c_in_encoder)
        self.assertNotIsInstance(learner.DyConAgent(v4_cfg(), DIMS), V4NoPlanQAgent)   # default v4 unchanged
        obs = TestAgent.env_obs(cfg)
        q, st, msgs, aux = ag.forward_step(obs, ag.init_state(obs['alive']), [], 0.7)
        B = obs['alive'].shape[0]
        self.assertEqual(tuple(q.shape), (B, N, 5))
        self.assertEqual(len(msgs), cfg.consensus.K)
        self.assertTrue(torch.isfinite(q).all())

    def test_q_independent_of_the_plan(self):
        """Other consensus weights (and a random carried z) change the plan but not Q (no plan -> action path)."""
        cfg = self.cfg()
        obs = TestAgent.env_obs(cfg)
        ag = self.build(cfg)
        st0 = ag.init_state(obs['alive'])
        with torch.no_grad():
            _, st1, _, _ = ag.forward_step(obs, st0, [], 0.7)
            q_a, _, _, aux_a = ag.forward_step(obs, st1, [], 0.7)
            for p in ag.consensus.parameters():                                 # a different plan
                p.add_(0.5 * torch.randn_like(p))
            q_b, _, _, aux_b = ag.forward_step(obs, dict(st1, z=torch.rand_like(st1['z'])), [], 0.7)
        self.assertGreater(float((aux_a['L'] - aux_b['L']).abs().max()), 1e-3)      # plan logits differ
        self.assertTrue(torch.equal(q_a, q_b))

    def test_own_map_reaches_the_encoder_only_of_its_owner(self):
        cfg = self.cfg()
        obs = TestAgent.env_obs(cfg)
        ag = self.build(cfg)
        st = ag.init_state(obs['alive'])
        with torch.no_grad():
            _, _, _, aux_a = ag.forward_step(obs, st, [], 0.7)
            M = st['map'].clone()
            M[:, 0, 3, tasks.F_INFO] = 1
            M[:, 0, 3, tasks.F_PRES] = 1
            M[:, 0, 3, tasks.F_X:tasks.F_Y + 1] = torch.tensor([0.9, -0.9])
            _, _, _, aux_b = ag.forward_step(obs, dict(st, map=M), [], 0.7)
        d = (aux_a['e'] - aux_b['e']).abs().amax(-1)                        # [B, N]
        self.assertGreater(float(d[:, 0].max()), 1e-6)
        self.assertEqual(float(d[:, 1:].max()), 0.0)                        # other agents: not this step

    def test_plan_gradient_reaches_the_shared_encoder(self):
        """The plan losses can shape the encoder that the Q path uses (the point of the arm)."""
        cfg = self.cfg()
        obs = TestAgent.env_obs(cfg)
        ag = self.build(cfg)
        _, _, _, aux = ag.forward_step(obs, ag.init_state(obs['alive']), [], 0.7)
        aux['own_logits'].pow(2).sum().backward()
        self.assertGreater(float(ag.encoder.agent_encode.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(ag.encoder.map_encode.weight.grad.abs().sum()), 0.0)
        self.assertIsNone(ag.q_head[0].weight.grad)                         # the plan loss does not touch Q

    def test_refusals(self):
        from dycon4.agent_noplan import check_config
        with self.assertRaises(ValueError):
            check_config(self.cfg(v4={'lambda_job': 0.1}))
        with self.assertRaises(ValueError):
            check_config(self.cfg(obs={'mode': 'B', 'ego': True}))

    def test_train_smoke(self):
        import csv
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load((V4_CONFIG.parent / 'v4_noplanq.yaml').read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon4.train', '--tag', 'noplanq_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1200', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in ('q_loss', 'acc_loss', 'mi_loss')]
            self.assertEqual({r['tag'] for r in rows}, {'q_loss', 'acc_loss', 'mi_loss'})
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))
            ckpt = sorted((out / 'checkpoints').iterdir())[-1]
            sd = torch.load(ckpt / 'agent.th', map_location='cpu')
            self.assertIn('encoder.map_encode.weight', sd)


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestAuxQ(unittest.TestCase):
    """auxQ arm (2026-12-11): noplanQ acting path + a plan-aware critic q_aux trained by TD and L_job, never acting."""

    @staticmethod
    def cfg(**over):
        from dycon.config import load
        return load(V4_CONFIG.parent / 'v4_auxq.yaml', dict(dict(device='cpu'), **over))

    def test_factory_and_acting_path(self):
        from dycon import learner
        from dycon4.agent_auxq import V4AuxQAgent
        from dycon4.agent_noplan import V4NoPlanQAgent
        cfg = self.cfg()
        ag = learner.DyConAgent(cfg, DIMS)
        self.assertIsInstance(ag, V4AuxQAgent)
        self.assertEqual(ag.q_head[0].in_features, 128)                     # acting Q reads only h
        self.assertEqual(ag.q_aux[0].in_features, 128 + 5 + tasks.TAU_DIM)   # critic reads [h; z; tau]
        self.assertGreater(ag.lambda_job, 0.0)
        self.assertTrue(any(k.startswith('aux_mixer.') for k in ag.state_dict()))
        self.assertNotIsInstance(learner.DyConAgent(TestNoPlanQ.cfg(), DIMS), V4AuxQAgent)   # noplanQ unchanged
        self.assertIsInstance(learner.DyConAgent(TestNoPlanQ.cfg(), DIMS), V4NoPlanQAgent)

    def test_q_independent_of_the_plan_and_no_stash_when_acting(self):
        cfg = self.cfg()
        obs = TestAgent.env_obs(cfg)
        torch.manual_seed(0)
        from dycon4.agent_auxq import V4AuxQAgent
        ag = V4AuxQAgent(cfg, DIMS)
        st0 = ag.init_state(obs['alive'])
        with torch.no_grad():
            _, st1, _, _ = ag.forward_step(obs, st0, [], 0.7)
            q_a, _, _, _ = ag.forward_step(obs, st1, [], 0.7)
            for p in ag.consensus.parameters():
                p.add_(0.5 * torch.randn_like(p))
            q_b, _, _, _ = ag.forward_step(obs, dict(st1, z=torch.rand_like(st1['z'])), [], 0.7)
        self.assertTrue(torch.equal(q_a, q_b))
        self.assertEqual(len(ag._aux_q), 0)                                  # nothing collected while acting
        ag.collect_aux = True
        q, st, _, aux = ag.forward_step(obs, st0, [], 0.7)
        self.assertEqual(len(ag._aux_q), 1)
        self.assertEqual(len(ag._job_losses), 1)
        self.assertTrue(torch.isfinite(ag._job_losses[0]))
        if ag._job_losses[0].requires_grad:      # (no gradient when a single job is available, e.g. only scout)
            ag._job_losses[0].backward()
        self.assertIsNone(ag.q_head[0].weight.grad)                          # L_job never trains the acting head
        self.assertIsNone(ag.q_aux[0].weight.grad)                           # ... nor the critic (detached)

    def test_train_smoke(self):
        import csv
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load((V4_CONFIG.parent / 'v4_auxq.yaml').read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon4.train', '--tag', 'auxq_unittest', '--device', 'cpu',
                   '--seed', '1001', '--total_steps', '1200', '--n_envs', '2', '--checkpoint-every', '1000',
                   '--train-only', '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            want = {'q_loss', 'aux_q_loss', 'job_loss', 'acc_loss'}
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in want]
            self.assertEqual({r['tag'] for r in rows}, want)
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))
            ckpt = sorted((out / 'checkpoints').iterdir())[-1]
            sd = torch.load(ckpt / 'agent.th', map_location='cpu')
            self.assertIn('aux_mixer.hyper_w_1.0.weight', sd) if any(k.startswith('aux_mixer.hyper') for k in sd) \
                else self.assertTrue(any(k.startswith('aux_mixer.') for k in sd))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestInstall(unittest.TestCase):
    """The patch layer: v2 stays v2, v4 builds V4Agent, results go to the v4 results root, children run dycon4."""

    def test_agent_factory(self):
        from dycon import learner
        from dycon.config import load
        from dycon.modules.agent import STATE_KEYS
        from dycon4.agent import V4_STATE_KEYS, V4Agent
        v2 = load(None, {'device': 'cpu'})
        self.assertFalse(v2.v4.enabled)
        from dycon.modules.agent import DyConAgent
        self.assertIs(type(learner.DyConAgent(v2, DIMS)), DyConAgent)
        self.assertEqual(learner.STATE_KEYS, STATE_KEYS)
        self.assertIsInstance(learner.DyConAgent(v4_cfg(), DIMS), V4Agent)
        self.assertEqual(learner.STATE_KEYS, V4_STATE_KEYS)

    def test_saved_v2_config_loads_as_v2(self):
        from dycon.paths import find_run
        run = find_run('tr_A_abl_noplan')
        saved = run / 'dycon' / 'seed1001' / 'effective_config.yaml' if run else None
        if saved is None or not saved.exists():
            self.skipTest('no v2 run to read')
        from dycon.config import load_run_config
        cfg = load_run_config(saved)
        self.assertFalse(cfg.v4.enabled)
        self.assertEqual(cfg.model.n_roles, 3)

    def test_results_root_and_dry_run(self):
        from dycon.config import results_dir
        from dycon.paths import results_root
        self.assertEqual(results_dir('x').parent, results_root('v4'))
        from dycon4 import run_seeds
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(run_seeds.main(['--tag', 'v4_dry', '--seeds', '1001', '--dry_run', '--device', 'cpu']), 0)
        text = buf.getvalue()
        self.assertIn('-m dycon4.train', text)
        self.assertIn(str(V4_CONFIG), text)
        self.assertIn(str(results_root('v4') / 'v4_dry'), text)
        self.assertFalse((results_root('v4') / 'v4_dry').exists())

    def test_campaign_configs(self):
        from dycon.config import load, validate
        from dycon4.evaluate import output_dir, split_flags
        eps0 = load(V4_CONFIG.parent / 'v4_eps0.yaml', {'device': 'cpu'})
        validate(eps0)
        self.assertTrue(eps0.v4.enabled)
        self.assertEqual(eps0.consensus.eps, 0.0)
        self.assertFalse(eps0.loss.use_acc)
        self.assertTrue(eps0.v4.share_map)
        full = v4_cfg()
        self.assertEqual(full.consensus.eps, 0.5)
        self.assertTrue(full.loss.use_acc)
        self.assertEqual(split_flags(['--K', '0', '--no_map_share']), (['--K', '0'], False))
        self.assertEqual(split_flags(['--K', '0']), (['--K', '0'], True))
        self.assertEqual(output_dir(['--output', 'x/y']), 'x/y')

    def test_dashboard_points_to_v4_root(self):
        from dycon import dashboard, launch_dashboards
        from dycon4 import dashboard as v4dash, launch_dashboards as v4launch
        from dycon4.install import v4_root
        self.assertEqual(dashboard.RESULTS, v4_root())
        for f in (dashboard.latest_launch, dashboard.train_only_launches, dashboard.Target.__init__, dashboard.serve):
            self.assertIn(v4_root(), f.__defaults__)
        self.assertIn('dycon4.dashboard', launch_dashboards.dashboard_cmd(8088, 'T'))
        self.assertIs(launch_dashboards.Launcher, v4launch.Launcher)
        self.assertEqual(v4dash.v4_argv(['--run', 'T']), ['--run', 'T', '--no_gifs'])
        self.assertEqual(v4dash.v4_argv(['--gifs']), [])

    def test_rewrite_and_gif_flag(self):
        from dycon4.final_eval import v4_argv
        from dycon4.install import rewrite_cmd
        self.assertEqual(rewrite_cmd(['py', '-m', 'dycon.final_eval', '--one']), ['py', '-m', 'dycon4.final_eval', '--one'])
        self.assertEqual(rewrite_cmd(['py', '-m', 'dycon.dashboard']), ['py', '-m', 'dycon.dashboard'])
        self.assertEqual(v4_argv(['--run', 'T']), ['--run', 'T'])                     # GIF on by default (2026-12-07)
        self.assertEqual(v4_argv(['--run', 'T', '--gif']), ['--run', 'T'])
        self.assertEqual(v4_argv(['--run', 'T', '--no_gif']), ['--run', 'T', '--no_gif'])


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed; run inside the container')
class TestEndToEnd(unittest.TestCase):
    """A tiny CPU training through dycon4.train, then dycon4.evaluate with --eps 0 and --K 0."""

    def test_train_and_evaluate(self):
        import csv
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            conf = yaml.safe_load(V4_CONFIG.read_text())
            conf['training'] = dict(batch_size=16, buffer_size=2000)
            (tmp / 'small.yaml').write_text(yaml.safe_dump(conf))
            out = tmp / 'run'
            cmd = [sys.executable, '-B', '-m', 'dycon4.train', '--tag', 'v4_unittest', '--device', 'cpu', '--seed', '1001',
                   '--total_steps', '1200', '--n_envs', '2', '--checkpoint-every', '1000', '--train-only',
                   '--config', str(tmp / 'small.yaml'), '--output', str(out)]
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
            self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-3000:])
            self.assertIn('TRAINING_COMPLETE', res.stdout)
            with (out / 'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['tag'] in ('q_loss', 'total_loss', 'acc_loss', 'mi_loss', 'coh_loss')]
            self.assertTrue(rows, 'no learner update happened')
            with (out / 'metrics.csv').open() as f:
                jl = [float(r['value']) for r in csv.DictReader(f) if r['tag'] == 'job_loss']
            self.assertTrue(jl and all(math.isfinite(v) for v in jl), 'v4.2 job_loss not logged')
            self.assertTrue(all(math.isfinite(float(r['value'])) for r in rows))
            ckpt = sorted((out / 'checkpoints').iterdir())[-1]
            from dycon4 import evaluate
            got = {}
            for name, extra in (('eps0', ['--eps', '0']), ('K0', ['--K', '0']), ('nomap', ['--no_map_share'])):
                dest = tmp / name
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(evaluate.main(['--checkpoint', str(ckpt), '--scenario_set', 'S5', '--episodes', '1',
                                                    '--n_envs', '1', '--device', 'cpu', '--output', str(dest)] + extra), 0)
                got[name] = json.loads((dest / 'summary.json').read_text())
            self.assertGreater(got['eps0']['sets']['S5']['M7_bytes_per_step']['mean'], 0.0)
            self.assertEqual(got['K0']['sets']['S5']['M7_bytes_per_step']['mean'], 0.0)
            self.assertGreater(got['nomap']['sets']['S5']['M7_bytes_per_step']['mean'], 0.0)   # messages still sent
            self.assertIs(got['nomap']['v4_share_map'], False)
            self.assertIs(got['eps0']['v4_share_map'], True)



class TestReports(unittest.TestCase):
    """dycon4.robustness and dycon4.attribution on a hand-made results tree (no torch needed)."""

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def tree(self, root):
        """results/<date>_v4/data/{full, eps0, K0} with 3 seeds each; full has knockouts. Full >> no consensus ~ no messages."""
        rewards = dict(t_full=(130, 131, 129), t_eps0=(110, 111, 109), t_k0=(108, 109, 107))
        for tag, rs in rewards.items():
            for s, r in zip((1001, 1003, 1005), rs):
                metrics = {k: {'mean': v} for k, v in dict(reward=r, defenses_succeeded=4, defenses_failed=2,
                                                           resources_collected=17, deliveries=15).items()}
                self.write(root / DATA / tag / 'dycon' / ('seed%d' % s) / 'evals' / 'S5_best_1' / 'eval.json',
                           dict(method='dycon', seed=s, metrics=metrics))
                if tag == 't_full':
                    for test, d in (('eps0', -15), ('K0', -30), ('p0.9', -2)):
                        self.write(root / DATA / tag / 'robust' / ('seed%d_%s' % (s, test)) / 'summary.json',
                                   dict(method='dycon', sets={'S5': {'M1_reward': {'mean': r + d}}}))

    def test_tables_and_verdict(self):
        from unittest import mock
        from dycon import paths
        from dycon4 import attribution, robustness
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            with mock.patch.object(paths, 'ROOT', root):
                d = robustness.drops('t_full')['dycon']
                self.assertEqual(robustness.mean_drop(d, 'eps0'), (-15, 3))
                self.assertEqual(robustness.mean_drop(d, 'nomap'), (None, 0))
                self.assertEqual(attribution.rewards('t_eps0'), [110, 111, 109])
                text = '\n'.join(attribution.report('t_full', 't_eps0', 't_k0', 'missing', ['t_full']))
                table = '\n'.join(robustness.table(['t_full', 'missing']))
        self.assertIn('-15.0 (3)', text)
        self.assertIn('50%', text)                                        # consensus share 15 / 30
        self.assertIn('no S5 best_val evaluation found', table)
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.assertIn('no p-values', text)
        else:
            self.assertIn('VERDICT: the gain is now due to CONSENSUS', text)

    def test_compare_tier_list(self):
        """dycon4.compare: rows sorted by mean reward (rank 1 = best); --order input keeps the given order."""
        from unittest import mock
        from dycon import paths
        from dycon4 import compare
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            with mock.patch.object(paths, 'ROOT', root):
                ranked = [l for l in compare.table(['t_k0', 't_full', 't_eps0'], 't_k0') if l[:4].strip().isdigit()]
                given = [l for l in compare.table(['t_k0', 't_full', 't_eps0'], 't_k0', order='input')
                         if l.split() and l.split()[0].startswith('t_')]
        self.assertEqual([l.split()[1] for l in ranked], ['t_full', 't_eps0', 't_k0'])
        with tempfile.TemporaryDirectory() as tmp:                     # regression: a tag with fewer seeds must not
            root = Path(tmp)                                           # filter the tags after it (2026-12-01 bug)
            self.tree(root)
            for f in (root / DATA / 't_eps0' / 'dycon' / 'seed1003').rglob('eval.json'):
                f.unlink()
            with mock.patch.object(paths, 'ROOT', root):
                rows = [l for l in compare.table(['t_eps0', 't_full'], 't_full', order='input')
                        if l.split() and l.split()[0] in ('t_eps0', 't_full')]
        self.assertEqual([int(l.split()[1]) for l in rows], [2, 3])
        self.assertEqual([l.split()[0] for l in given], ['t_k0', 't_full', 't_eps0'])

    def test_verdict_rules(self):
        from dycon4.attribution import verdict
        self.assertIn('CONSENSUS', verdict((10, 0.01), (2, 0.5), 5))
        self.assertIn('CONSENSUS', verdict((10, 0.01), (12, 0.2), 5))      # communication not significant
        self.assertIn('still due to COMMUNICATION', verdict((1, 0.6), (20, 0.001), 5))
        self.assertIn('BOTH', verdict((5, 0.01), (20, 0.001), 5))
        self.assertIn('NOT SEPARABLE', verdict((5, 0.2), (6, 0.3), 5))
        self.assertIn('not available', verdict((None, None), (3, 0.1), 5))


if __name__ == '__main__':
    unittest.main()
