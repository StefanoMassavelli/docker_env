"""DyCon v4.4 agents (user 2026-12-19): observation-only messages and one encoder for map + observation.

One step of :class:`ShareObs`, in front of the unchanged step of v4.3 (rule) or v4.2 (learned response):

1. own map: memory + own sightings (:func:`dycon4.tasks.observe`: lifetimes, invader motion, seen-empty);
2. observation round (radio round 0): every agent sends its position, held colour, c and THIS step's sightings; the
   receiver writes them into its own map (:func:`observe_reported`). Nothing learned, no map sent, no relay;
3. the encoder reads the map entries as its landmark tokens (a visible object is an entry of age 0);
4. the base version's step: claims from that encoding, then ``consensus.K - 1`` = 3 claim rounds. Claim messages carry
   position, held colour, c and the claims, and no sightings.

The observation message has the usual message fields (psi = a map holding only this step's sightings, no claims), so the
recorder and the replay need no change. Mode B (with --ego): the cone's landmark tracks enter only through the map.
"""
import torch

from dycon.env.sensing import self_dim
from dycon4 import tasks
from dycon4.agent_noplan import MapTokenEncoder, map_tokens
from dycon42.agent import PRIO_SALT
from dycon42.explicit import V42Agent
from dycon43.agent import V43Agent


def observe_reported(M, psi_in, direct, delay, prm, alive):
    """Write the teammates' reported observations into the receivers' maps, as if seen ``delay`` steps ago.

    An entry changes only if it is unknown or older than the report (on equal age the own fact stays). A sighting beats
    a teammate's seen-empty of the same step.

    Args:
        M: Receiver maps after their own sightings ``[B, i, 8, 5]``.
        psi_in: Senders' observation psi as received ``[B, l, >= 46]``.
        direct: ``[B, i, l]`` 1 where the message of l reached i.
        delay: ``[B]`` message delay (steps).
    """
    B, N = alive.shape
    R = tasks.map_from_psi(psi_in[..., :tasks.D_PSI], prm)                            # [B,l,8,5]
    info, pres = M[..., tasks.F_INFO], M[..., tasks.F_PRES]
    pos, age = M[..., tasks.F_X:tasks.F_Y + 1], M[..., tasks.F_AGE]
    d = delay.to(M.dtype).view(B, 1, 1)
    older = (torch.where(info > 0, age, torch.full_like(age, tasks.BIG)) > d).float()

    def shift_invader(p, steps):
        inv = tasks.advance_invader(p[..., tasks.INVADER, :], steps.view(B, 1).expand(B, N), prm.speed)
        return torch.cat([p[..., :tasks.INVADER, :], inv.unsqueeze(-2)], -2)

    heard = direct.unsqueeze(-1)                                                       # [B,i,l,1]
    saw_l = R[..., tasks.F_INFO].unsqueeze(1)                                          # [B,1,l,8]
    saw, who = (heard * saw_l).max(2)                                                  # [B,i,8]
    rpos = R[..., tasks.F_X:tasks.F_Y + 1].unsqueeze(1).expand(B, N, N, tasks.N_LM, 2)
    rpos = rpos.gather(2, who.view(B, N, 1, tasks.N_LM, 1).expand(-1, -1, -1, -1, 2)).squeeze(2)
    take = saw * older
    # seen-empty: the entry, where it was when the sender looked, is inside the sender's view, and the sender saw nothing
    then = shift_invader(pos, -d)
    if prm.view is None:                                                               # mode B: a cone cannot say "empty"
        gone = torch.zeros_like(info)
    else:
        near = ((then.unsqueeze(2) - psi_in[..., :2].view(B, 1, N, 1, 2)).norm(dim=-1) <= prm.view).float()
        gone = (heard * near * (1 - saw_l)).amax(2) * info * pres * older * (1 - saw)
    gone = torch.cat([torch.zeros_like(gone[..., :1]), gone[..., 1:]], -1)             # never home
    info = torch.maximum(info, take)
    pres = torch.maximum(pres, take) * (1 - gone)
    pos = torch.where(take.unsqueeze(-1) > 0, shift_invader(rpos, d), pos)
    age = torch.where(take + gone > 0, d.expand_as(age), age)
    return tasks.pack(info, pres, pos, age, alive)


class ShareObs:
    """The v4.4 part, in front of a v4.2 / v4.3 agent (see the module docstring)."""
    v44 = True

    def __init__(self, cfg, dims):
        check_config(cfg)
        super().__init__(cfg, dims)
        self.K = int(cfg.consensus.K) - 1              # claim rounds; radio round 0 carries the observations
        self.encoder = MapTokenEncoder(dims['observation_dim'], self.d_c, dims['entity_dim'], self.na, self.hidden,
                                       cfg.model.n_head, mode=self.mode, self_dim=self_dim(bool(cfg.obs.get('ego', False))))
        if self.mode == 'A':
            del self.encoder.other_encode              # the landmarks enter only as map entries
        self._map = None                               # this step's map, set before the base step

    def encode(self, enc_in, c, a_oh):
        tok, vis = map_tokens(self._map, self.prm.age_scale)
        return self.encoder(dict(enc_in, e=None), c, a_oh, tok, vis)

    def own_map(self, state, inp, alive):
        return self._map

    def own_psi(self, own, hold, M, prio):
        return super().own_psi(own, hold, torch.zeros_like(M), prio)

    def forward_step(self, obs, state, hist, T_r):
        alive = obs['alive']
        B, N = alive.shape
        prm = self.prm
        inp = tasks.local_inputs(obs, self.mode, alive)
        M = tasks.observe(state['map'], inp, prm, alive)
        seen = torch.cat([torch.zeros_like(inp['seen'][..., :1]), inp['seen'][..., 1:]], -1)      # home: known to all
        now = tasks.pack(seen, seen, inp['pos'], inp['age'], alive)
        prio = tasks.hash_uniform(state['jseed'], PRIO_SALT) * alive
        msg = dict(L=torch.zeros_like(state['L']), known=torch.zeros_like(state['known']),
                   age=torch.zeros_like(state['age']), c=(obs['c'] - 0.5) * alive.unsqueeze(-1),
                   psi=super().own_psi(inp['own'], inp['hold'], now, prio), alive=alive)
        past = [hist[-d][0] if len(hist) >= d else None for d in (1, 2)]
        inbox = self.consensus.select_inbox(msg, past, obs['delay'])
        direct = obs['links'][:, 0] * inbox['alive'].unsqueeze(1) * alive.unsqueeze(-1)
        self._map = observe_reported(M, inbox['psi'], direct, obs['delay'], prm, alive)
        d4 = direct.unsqueeze(-1)                      # what the round-0 predictions of the teammates read
        state = dict(state, cc=d4 * inbox['c'].unsqueeze(1) + (1 - d4) * state['cc'],
                     cpsi=d4 * inbox['psi'].unsqueeze(1) + (1 - d4) * state['cpsi'],
                     hc=torch.maximum(state['hc'], direct), known=torch.maximum(state['known'], direct))
        q, new_state, msgs, aux = super().forward_step(dict(obs, links=obs['links'][:, 1:]), state,
                                                       [h[1:] for h in hist], T_r)
        return q, new_state, [msg] + msgs, aux


class V44RuleAgent(ShareObs, V43Agent):
    """v4.4 with v4.3's set consensus rule (``v44.consensus: rule``)."""


class V44LearnedAgent(ShareObs, V42Agent):
    """v4.4 with v4.2's learned response (``v44.consensus: learned``)."""


def check_config(cfg):
    """Refuse settings v4.4 does not implement (the rest is checked by the base version)."""
    if str(cfg.v44.consensus) not in ('rule', 'learned'):
        raise ValueError('v44.consensus must be rule or learned')
    if bool(cfg.v4.get('share_map', True)) or str(cfg.v42.get('map_merge', 'freshest')) != 'freshest':
        raise ValueError('DyCon v4.4 never sends or merges maps: v4.share_map must be false, v42.map_merge freshest')
    if int(cfg.consensus.K) < 1:
        raise ValueError('DyCon v4.4 needs consensus.K >= 1 (1 observation round + K - 1 claim rounds)')
