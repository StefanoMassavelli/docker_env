"""Several invaders at the same time, and scarce resources (evaluation only; user requests 2026-11-30 and 2027-01-01).

COPA's ``mpe84`` task has exactly one invader (landmark 7) and its code is not edited. :class:`MultiInvaderScenario`
extends :class:`dycon.env.dynamic_env.DynamicScenario` with extra invader landmarks 8, 9, ... that behave exactly
like COPA's invader: size 0.03, spawn on the radius-1.42 circle, walk 0.05 sim per step straight to home, respawn
1-10 steps after a catch or a breach. The reward is COPA's rule generalised to a list of invaders, in COPA's order:

1. every invader touching home: -4 to the first agent evaluated in the step (the invader dies);
2. the first invader touching the agent: +4, the invader dies, ``agent.at = 4``, return;
3. pick-up, 4. delivery: unchanged.

With a single invader every line is COPA's, in the same order, with the same random draws. Each invader has its own
respawn timer. The stored scenario carries the extra start positions in ``extra_invaders`` (sets ``S5_inv2`` /
``S5_inv3``, :mod:`dycon.scenarios_multi_invader`).

Scarce resources (sets ``S5_scarce*``, :mod:`dycon.scenarios_scarce`): only the landmarks in ``resources_on`` exist, and a
taken resource reappears ``return_delay`` steps after the pick-up (COPA: all six, 0 steps).
"""
import numpy as np

from dycon.env.dynamic_env import DynamicScenario, INVADER_LANDMARK


class MultiInvaderScenario(DynamicScenario):
    """:class:`DynamicScenario` with ``n_invaders`` invaders (landmarks 7, 8, ...) and optional scarce resources."""

    def __init__(self, n_slots, n_invaders):
        """``n_invaders >= 1`` (with 1 and six resources: the same episodes as :class:`DynamicScenario`)."""
        super().__init__(n_slots)
        if int(n_invaders) < 1:
            raise ValueError('MultiInvaderScenario needs n_invaders >= 1')
        self.wait = [0] * INVADER_LANDMARK       # steps until resource landmark i reappears
        self.n_invaders = int(n_invaders)
        self.invader_ids = list(range(INVADER_LANDMARK, INVADER_LANDMARK + self.n_invaders))
        self.respawn = [0] * self.n_invaders

    def make_world(self):
        """COPA's world plus the extra invader landmarks (copies of landmark 7), masks sized for all of them."""
        from multiagent.core import Landmark
        world = super().make_world()
        template = world.landmarks[INVADER_LANDMARK]
        for k in range(1, self.n_invaders):
            lm = Landmark()
            lm.i = template.i + k
            lm.name = 'invader%d' % (k + 1)
            lm.alive, lm.collide, lm.movable, lm.boundary = True, True, False, False
            lm.size, lm.color = template.size, template.color.copy()
            lm.state.p_pos = np.zeros(2)
            lm.type = 4
            world.landmarks.append(lm)
        world.observability_mask = np.zeros((self.n_slots, 2 * (self.n_slots + len(world.landmarks))))
        return world

    def reset_world(self, world):
        """The stored scenario, then the extra invaders at their stored start positions (all alive at step 0)."""
        super().reset_world(world)                       # seeds np.random; sets every invader-type landmark to sc['invader']
        extra = list(self.episode.get('extra_invaders') or [])
        while len(extra) < self.n_invaders - 1:          # a scenario without stored extras (e.g. the initial reset with a
            extra.append(self.get_new_invader_position())   # sampled training scenario): COPA's sampler, seeded above
        self.respawn = [0] * self.n_invaders
        for k, idx in enumerate(self.invader_ids[1:]):
            world.landmarks[idx].state.p_pos = np.array(extra[k], dtype=float)
            world.other_entities[idx][:2] = world.landmarks[idx].state.p_pos
        self.resources_on = set(self.episode.get('resources_on') or range(1, INVADER_LANDMARK))
        self.return_delay = int(self.episode.get('return_delay') or 0)
        self.wait = [0] * INVADER_LANDMARK
        for idx in range(1, INVADER_LANDMARK):
            if idx not in self.resources_on:
                world.landmarks[idx].alive = False
                world.landmarks[idx].state.p_pos = np.zeros(2)
                world.other_entities[idx][:2] = 0.0
        self.fill_observability_mask(world)

    # ----------------------------------------------------------------- reward
    def _kill(self, world, k):
        """Invader k dies; its own respawn timer starts (COPA: 1-10 steps)."""
        lm = world.landmarks[self.invader_ids[k]]
        lm.alive = False
        lm.state.p_pos = np.zeros((2,))
        self.respawn[k] = np.random.randint(10) + 1

    def reward(self, agent, world):
        """COPA's reward with a list of invaders (see the module docstring)."""
        if not agent.alive:
            return 0
        reward = 0.
        home = world.landmarks[0]
        for k, idx in enumerate(self.invader_ids):       # 1. breaches
            inv = world.landmarks[idx]
            if inv.alive and self.is_collision(home, inv):
                reward -= 4
                self._kill(world, k)
        for k, idx in enumerate(self.invader_ids):       # 2. catch (one per agent and step)
            inv = world.landmarks[idx]
            if inv.alive and self.is_collision(agent, inv):
                reward += 4
                self._kill(world, k)
                agent.at = 4
                return reward
        for lm in world.landmarks[1:7]:                  # 3. pick-up (COPA)
            if lm.alive and self.is_collision(agent, lm) and agent.hold == 0:
                lm.alive = False
                self.wait[world.landmarks.index(lm)] = self.return_delay
                agent.hold = lm.type
                reward += agent.attribute[agent.hold - 1] * 10
                agent.at = lm.type
                return reward
        if self.is_collision(agent, world.landmarks[0]) and agent.hold > 0:   # 4. delivery (COPA)
            reward += 1.
            agent.hold = 0
            agent.at = 0
            return reward
        agent.at = -1
        return reward

    # -------------------------------------------------------------- post step
    def post_step(self, world):
        """COPA's post_step for every invader (own timers), then DynamicScenario's composition events."""
        for i, lm in enumerate(world.landmarks):
            if i == 0:
                continue
            if i < INVADER_LANDMARK:
                if not lm.alive and i in self.resources_on and self.wait[i] > 0:
                    self.wait[i] -= 1
                elif not lm.alive and i in self.resources_on:      # resource respawn: COPA's rule
                    lm.alive = True
                    flag, pos = False, None
                    while not flag:
                        flag = True
                        pos = self.get_new_respawn_position()
                        for j in range(1, INVADER_LANDMARK):
                            if not world.landmarks[j].alive:
                                continue
                            if np.sqrt(np.square(pos - world.landmarks[j].state.p_pos).sum()) < 0.1:
                                flag = False
                                break
                    lm.state.p_pos = pos
                continue
            k = i - INVADER_LANDMARK
            if not lm.alive:
                if self.respawn[k] <= 0:
                    lm.alive = True
                    lm.state.p_pos = self.get_new_invader_position()
                else:
                    self.respawn[k] -= 1
            else:                                        # straight to home, 0.05 per step
                lm.state.p_pos = lm.state.p_pos - lm.state.p_pos / np.sqrt(np.square(lm.state.p_pos).sum()) * 0.05
        for agent in world.agents:                       # COPA: agents show the colour they carry
            if not agent.alive:
                continue
            if agent.hold > 0:
                c = np.zeros((3,))
                c[agent.hold - 1] = 1
                agent.color = c
            else:
                agent.color = agent.attribute[:3]
        for i, lm in enumerate(world.landmarks):
            world.other_entities[i][:2] = lm.state.p_pos
        self.fill_observability_mask(world)
        self._composition_step(world)
