"""DyCon v4.3 agent (user 2026-12-17): v4.2 on explicit jobs with the LEARNED RESPONSE removed and a set consensus rule.

Learned (as v4.2): the encoder, the GRU, the round-0 proposals (own claim ``l_self = pi_self(e, h_prev, z_prev)`` and
the predictions of the teammates ``pi_pred``, with their softmax certainties p), the context attention and the Q head.
Not learned: the consensus. After round 0 (as v4.2: the held claims fused with the new proposals, the holder's own
older claims replaced by its fresh ones) every agent sends its whole claim table in each of the ``consensus.K``
rounds and fuses the received tables by the maximum under a fixed total order (:mod:`dycon43.consensus`); no
response, no dynamic stop. The committed job is the diagonal claim, acted on through v4's decoding rule.
The order is freshness first (user decision 2026-12-18): a claim made in this step beats every older claim, so an
agent's own older claim relayed back by its teammates never replaces its fresh round-0 proposal. This holds in the
rounds and, since 2026-12-18, in round 0 too (:meth:`fuse_with` below), so a held step-old teammate claim can no longer
beat the agent's fresh proposal (report Part 4.6, Part 7.4 item 1). ``v42.gamma_age`` is not used by v4.3.

``L_job`` is v4.2's loss on the round-0 proposal only (the stash's ``l_final`` is ``l_self``, so v4.2's
``(CE(l_self) + CE(l_final)) / 2`` is exactly ``CE(l_self)``); ``L_pred`` and ``L_int`` as v4.2.
Per step: ``cons_disagree`` and ``diam_gt_K`` (:func:`dycon43.consensus.comm_stats`) in ``aux`` and, averaged over
the replayed steps, in the training metrics.
"""
import torch
import torch.nn.functional as F

from dycon.modules.agent import LOCAL_KEYS
from dycon.modules.consensus import empty_message
from dycon4 import tasks
from dycon42 import belief, jobs
from dycon42.agent import D_CTX, D_PSI_V42, PRIO_SALT
from dycon42.explicit import V42Agent
from dycon43 import consensus as cons43


class V43Agent(V42Agent):
    """v4.3: v4.2 with a non-learned max-consensus (see the module docstring)."""
    v43 = True

    def __init__(self, cfg, dims):
        check_config(cfg)
        super().__init__(cfg, dims)
        del self.delta     # built then deleted: its draw keeps every other module at v4.2's seeded initialisation
        self._cons = []    # (cons_disagree, diam_gt_K) of the online unroll, read by the learner patch

    def fuse_with(self, C, age, new_C, new_valid, prio_self):
        """Round 0 under the same freshness-first order as the rounds (user 2026-12-18): a fresh proposal beats every
        held older claim about the same agent; v4.2's ``p * gamma**age`` let a stale claim win (report 7.8 #3)."""
        m = self.m
        ha, hp, hs, hv, hval = belief.decode(C, m)
        na, np_, ns, nv, nval = belief.decode(new_C, m)
        nval = nval & new_valid
        st_ = lambda x, y: torch.stack([x, y], -1)   # noqa: E731
        a, p, src, ver, ag, val = cons43.fuse(st_(hp, np_ * nval), st_(ha, na), st_(hs, torch.where(nval, ns, -1)),
                                              st_(hv, nv), st_(age, torch.zeros_like(age)), st_(hval, nval))
        return belief.encode(a, p, src, ver, val, m), torch.where(val, ag, age * 0)

    def forward_step(self, obs, state, hist, T_r):
        """One decision step: :meth:`dycon42.agent.V42LatentAgent.forward_step` without the responses, with
        :func:`dycon43.consensus.fuse` in the rounds, every agent sending in every round, and the counters."""
        extra = set(obs) - LOCAL_KEYS[self.mode]
        if extra:
            raise ValueError('Non-local inputs passed to the DyCon v4.3 agent: ' + ', '.join(sorted(extra)))
        alive = obs['alive']
        a1 = alive.unsqueeze(-1)
        c = (obs['c'] - 0.5) * a1
        a_oh = F.one_hot(state['a'], self.na).float()
        enc_in = dict(obs, o=obs['o'] * a1)
        e = self.encoder(enc_in, c if self.c_in_encoder else torch.zeros_like(c), a_oh) * a1
        cons, prm, m = self.consensus, self.prm, self.m
        B, N = alive.shape
        dev = e.device
        idx = torch.arange(N, device=dev)
        eye = torch.eye(N, device=dev).view(1, N, N)
        inp = tasks.local_inputs(obs, self.mode, alive)
        own, hold = inp['own'], inp['hold']
        M = tasks.observe(state['map'], inp, prm, alive)
        jseed = state.get('jseed', torch.zeros(B, N, device=dev))
        jeps = state.get('jeps', torch.zeros(B, N, device=dev))
        tstep = state.get('tstep', torch.zeros(B, N, device=dev))
        prio = tasks.hash_uniform(jseed, PRIO_SALT) * alive
        psi = torch.cat([tasks.psi_from_map(own, hold, M, prm), prio.unsqueeze(-1)], -1)
        st, psi, join = cons.prepare(state, e, c, alive, extra=psi)
        keep = (1 - ((1 - alive) + join)).clamp(0, 1)
        st['age'] = (state['age'] + 1) * state['known'] * keep.unsqueeze(-1) * st['known']
        h_prev, z_prev = state['h'], state['z']
        # ---- round 0 (learned, as v4.2): own proposal + predictions of the teammates
        C = st['L']
        jm = self.job_mask(M, st, own, hold)
        l_self = self._masked(self.pi_self(torch.cat([e, h_prev, z_prev], -1)), jm[:, idx, idx])
        l_pred = self._masked(self.pi_pred(self.pred_features(e, st, own, C)), jm)
        ell0 = torch.where(eye.unsqueeze(-1) > 0, l_self.unsqueeze(2).expand(B, N, N, m), l_pred)
        prob0 = F.softmax(ell0.detach(), -1)
        p0, a0 = prob0.max(-1)
        explored = torch.zeros(B, N, dtype=torch.bool, device=dev)
        if self.job_explore:
            a_own = jobs.explore(jm[:, idx, idx], a0[:, idx, idx], jseed, jeps)
            explored = (tasks.hash_uniform(jseed, 0) < jeps) & (alive > 0)
            a0 = torch.where(eye > 0, a_own.unsqueeze(-1).expand(B, N, N), a0)
            p0 = torch.where((eye > 0) & explored.unsqueeze(-1), torch.ones_like(p0), p0)
        prop_valid = ((eye > 0) | ((st['hc'] * st['known']) > 0)) & (alive.unsqueeze(-1) > 0)
        src_i = idx.view(1, N, 1).expand(B, N, N)
        ver_i = prio.unsqueeze(-1).expand(B, N, N)              # the claimant's priority travels with its claims
        new_C = belief.encode(a0, p0, src_i, ver_i, prop_valid, m)
        C, st['age'] = self.fuse_with(C, st['age'], new_C, prop_valid, prio)
        C0 = C
        own_p0 = p0[:, idx, idx]
        l_final = l_self
        # ---- rounds (set rule): send the table, fuse by the total-order maximum
        msgs, h0, heard0 = [], None, None
        rounds_used = torch.zeros(B, device=dev)
        delay = obs['delay'].view(B, 1, 1).float()
        heard = torch.zeros(B, N, N, device=dev)
        for k in range(self.K):
            msg = dict(L=C, known=st['known'], age=st['age'], c=c, psi=psi, alive=alive)
            past = [hist[-d][k] if len(hist) >= d else None for d in (1, 2)]
            inbox = cons.select_inbox(msg, past, obs['delay'])
            link = obs['links'][:, k]
            if k == 0:
                h0 = cons.join_hidden(e, inbox, obs['links'][:, 0], alive, join, h_prev)
            rounds_used = rounds_used + (msg['alive'].sum(-1) > 0).float()
            direct = link * inbox['alive'].unsqueeze(1) * a1
            heard0 = direct if k == 0 else heard0
            heard = torch.maximum(heard, direct)
            ha, hp, hs, hv, hval = belief.decode(C, m)
            ra, rp, rs, rv, rval = belief.decode(inbox['L'], m)
            rval = rval.unsqueeze(1) & (direct.unsqueeze(-1) > 0)
            if not self.exchange_claims:
                rval = torch.zeros_like(rval)
            rage = inbox['age'].unsqueeze(1) + delay.unsqueeze(-1)
            cat = lambda h_, r_: torch.cat([h_.unsqueeze(-1), r_.transpose(2, 3)], -1)   # noqa: E731
            exp = lambda x: x.unsqueeze(1).expand(B, N, N, N)   # noqa: E731
            fa, fp, fs, fv, fage, fval = cons43.fuse(
                cat(hp, exp(rp) * rval), cat(ha, exp(ra)), cat(hs, torch.where(rval, exp(rs), -1)), cat(hv, exp(rv)),
                cat(st['age'], rage.expand(B, N, N, N)), cat(hval, rval))
            C = belief.encode(fa, fp, fs, fv, fval, m)
            st['age'] = torch.where(fval, fage, torch.zeros_like(fage))
            d4 = direct.unsqueeze(-1)
            st['cc'] = d4 * inbox['c'].unsqueeze(1) + (1 - d4) * st['cc']
            st['cpsi'] = d4 * inbox['psi'].unsqueeze(1) + (1 - d4) * st['cpsi']
            st['hc'] = torch.clamp(st['hc'] + direct, 0, 1)
            st['known'] = torch.clamp(st['known'] + direct + fval.float(), 0, 1)
            if self.share_map:
                M = (self.lmerge or tasks.merge)(M, inbox['psi'][..., :tasks.D_PSI], direct, obs['delay'], prm, alive)
                psi = torch.cat([tasks.psi_from_map(own, hold, M, prm), prio.unsqueeze(-1)], -1)
            msgs.append(msg)
        if h0 is None:
            nobody = empty_message(B, N, m, self.d_c, D_PSI_V42, dev)
            h0 = cons.join_hidden(e, nobody, torch.zeros(B, N, N, device=dev), alive, join, h_prev)
            heard0 = torch.zeros(B, N, N, device=dev)
        with torch.no_grad():
            disagree, diam_gt = cons43.comm_stats(heard0, alive, C, m, self.K)
        st['L'] = C
        st = cons.expire(st)
        C = st['L']
        # ---- the committed job: the diagonal claim
        fa, fp, fs, fv, fval = belief.decode(C, m)
        own_ok = fval[:, idx, idx]
        job = torch.where(own_ok, fa[:, idx, idx], l_final.argmax(-1))
        h = self.rnn(torch.cat([e, a_oh, z_prev], -1).view(B * N, -1), h0.reshape(B * N, -1)).view(B, N, -1) * a1
        z = F.one_hot(job, m).float() * a1
        tau_all, w_st, w_soft, slot_own, targets = self.own_decode(M, own, hold, C, st)
        tok, tmask, _ = self.mate_tokens(C, st, M, own, prio)
        ctx = self.context(e, slot_own, tok, tmask)
        pick = job.view(B, N, 1, 1)
        tau = tau_all.gather(2, pick.expand(B, N, 1, tau_all.shape[-1])).squeeze(2) * a1
        ctx_a = ctx.gather(2, pick.expand(B, N, 1, D_CTX)).squeeze(2)
        q = self.q_head(torch.cat([h, z, tau, ctx_a], -1))
        target = targets.gather(2, pick.expand(B, N, 1, 2)).squeeze(2)
        if self.collect and torch.is_grad_enabled():
            with torch.no_grad():
                eyem = torch.eye(m, device=dev).view(1, 1, m, m).expand(B, N, m, m)
                xin = torch.cat([h.unsqueeze(2).expand(B, N, m, h.shape[-1]), eyem, tau_all * a1.unsqueeze(-1), ctx], -1)
                V = self._masked(self.q_head(xin).max(-1)[0], self.job_mask(M, st, own, hold)[:, idx, idx])
                pi_star = F.softmax(V / self.beta, -1)
            pred_mask = (prop_valid & (eye == 0)).float() * heard * alive.unsqueeze(1) * alive.unsqueeze(-1)
            self._stash.append(dict(l_self=l_self, l_final=l_final, l_pred=l_pred, pred_mask=pred_mask,
                                    pi_star=pi_star, w_soft=w_soft, alive=alive,
                                    rounds_mean=rounds_used.mean().detach(),
                                    map_soft=self.lmerge.soft if self.lmerge is not None and self.share_map else None))
            self._cons.append(torch.stack([disagree.mean(), diam_gt.mean()]))
        # ---- aux (learner compatibility + v42 recording)
        P = F.one_hot(fa, m).float() * (fp * fval).unsqueeze(-1)
        aux = dict(P=P, z=z, own_logits=l_final, known=st['known'], e=e, h=h, target_logits=self.target_head(h, z, c),
                   L=P, target=target * a1, job=torch.where(alive > 0, job, torch.full_like(job, -1)), replan=alive,
                   rounds=rounds_used, explored=explored.float(), cons_disagree=disagree, diam_gt_K=diam_gt)
        with torch.no_grad():
            tables = []
            for CC in (C0, C):
                ta, tp, ts, tv, tval = belief.decode(CC, m)
                _, _, sl = self.mate_tokens(CC, st, M, own, prio)
                sl = torch.where(eye > 0, slot_own.gather(-1, ta[:, idx, idx].unsqueeze(-1)).expand(B, N, N), sl)
                sl = torch.where(sl >= tasks.N_LM, torch.full_like(sl, -1), sl)
                tables.append((torch.where(tval, ta, -1), torch.where(eye > 0, torch.ones_like(tp), tp) * tval,
                               ts, torch.where(tval, sl, -1)))
            aux.update(claim_job=torch.stack([t[0] for t in tables], 1), claim_p=torch.stack([t[1] for t in tables], 1),
                       claim_src=torch.stack([t[2] for t in tables], 1), claim_slot=torch.stack([t[3] for t in tables], 1),
                       own_soft=torch.stack([own_p0, fp[:, idx, idx]], 1))
        new_state = dict(st, h=h, z=z, alive=alive, a=state['a'], map=M, jseed=tasks.next_seed(jseed), jeps=jeps,
                         tstep=tstep + 1)
        return q, new_state, msgs, aux


def check_config(cfg):
    """Refuse settings v4.3 does not implement (the rest is checked by :func:`dycon42.agent.check_config`)."""
    if not (cfg.get('v42') or {}).get('enabled'):
        raise ValueError('DyCon v4.3 builds on v4.2: v42.enabled must be true (see dycon43/config/v43.yaml)')
    if not bool(cfg.v42.fixed_rounds):
        raise ValueError('DyCon v4.3 always runs consensus.K rounds: v42.fixed_rounds must be true')
    g = cfg.v42
    # the v4.2 ablation switches (user 2026-12-17) are not in v4.3's copy of forward_step: refuse, never run plain v4.3
    if (not g.get('predict_teammates', True) or str(g.get('certainty', 'softmax')) != 'softmax'
            or not g.get('q_reads_ctx', True) or int((cfg.get('v4') or {}).get('gru_reset_every', 0)) > 0):
        raise ValueError('not implemented in v4.3: v42.predict_teammates / certainty / q_reads_ctx, v4.gru_reset_every')
