"""Dynamic-team resource collection: the COPA ``mpe84`` task with joins, leaves and stored scenarios.

Relation to COPA
----------------
:class:`DynamicScenario` subclasses the unmodified ``copa/environment/mpe84.py``
``Scenario``. The task rules are inherited unchanged, including ``reward()``,
which is exactly the global reward of the brief:

    r_t = sum_a [10 c_a^x 1(a collects x) + 1(a delivers)]
          + 4 * 1(invader caught) - 4 * 1(invader at center)

Only two callbacks are overridden:

* ``reset_world`` applies a stored :mod:`dycon.env.scenario` (team, characteristics,
  start positions) instead of COPA's 2->3->4 cycle, and seeds numpy's global
  RNG with ``env_seed`` so that the inherited respawn / invader code is
  reproducible scenario by scenario;
* ``post_step`` runs COPA's ``post_step`` and then applies the composition
  events (join / leave) scheduled for this step.

:class:`DynamicResourceEnv` is the object used by the vector env. It adds the
radio :class:`~dycon.comm.Channel`, the mode-B sensor and an event log, and
returns one dict of numpy arrays per step (see :meth:`DynamicResourceEnv.observe`).

Global vs local information
---------------------------
The returned dict contains both. ``o, e, c, m, ms`` are COPA's arrays; the
*full* mask ``ms`` (= M*) and the global entity list are meant for the mixer
only. The DyCon agent receives local information exclusively (own row of
``o``/``c``, entities selected by its own mask ``m`` or the mode-B tokens) plus
messages filtered by ``links``. This separation is checked by
``tests/test_dycon_leak.py``.
"""
import numpy as np

from dycon import paths
from dycon.comm import Channel
from dycon.env.scenario import sample_scenario
from dycon.env.sensing import OnboardSensing

paths.setup()
from environment.mpe84 import Scenario as CopaScenario   # noqa: E402  (needs paths.setup)
from multiagent.environment import MultiAgentEnv          # noqa: E402

COLORS = {1: 'red', 2: 'green', 3: 'blue'}
INVADER_LANDMARK = 7       # landmark order: home, 6 resources, invader (COPA mpe84); mask column = n_slots + 7
NO_EVENT = 10 ** 6    # "steps since last composition event" when there was none


class DynamicScenario(CopaScenario):
    """COPA mpe84 scenario driven by a stored scenario dict; reward inherited unchanged.

    Args:
        n_slots: Number of agent slots. COPA's world has 6; larger values (used by
            the dashboard's "large team" view) add agents with exactly the same
            fields. Every inherited callback (mask, observation, reward,
            post_step) loops over ``world.agents`` and is therefore size-generic.
    """
    COPA_SLOTS = 6

    def __init__(self, n_slots=COPA_SLOTS):
        """Remember the number of agent slots used by :meth:`make_world`."""
        super().__init__()
        self.n_slots = int(n_slots)

    def make_world(self):
        """COPA's world, extended to ``n_slots`` agents if more than 6 are needed."""
        from multiagent.core import Agent
        world = super().make_world()
        if self.n_slots < self.COPA_SLOTS:
            raise ValueError('n_slots must be at least %d (COPA world size)' % self.COPA_SLOTS)
        template = world.agents[0]
        for i in range(self.COPA_SLOTS, self.n_slots):
            agent = Agent()
            # Same fields as COPA's make_world gives each agent slot.
            agent.i, agent.alive, agent.name = i, True, 'agent %d' % i
            agent.collide, agent.silent, agent.movable = True, True, True
            agent.at, agent.hold = -1, 0
            agent.state.p_pos, agent.state.p_vel = np.zeros(2), np.zeros(2)
            agent.attribute, agent.size = np.zeros(5), template.size
            world.agents.append(agent)
        n_entities = self.n_slots + len(world.landmarks)
        world.observability_mask = np.zeros((self.n_slots, 2 * n_entities))
        return world

    def set_episode(self, scenario):
        """Select the scenario applied by the next ``reset_world``."""
        self.episode = scenario

    def reset_world(self, world):
        """Apply ``self.episode``: active slots, characteristics, positions, RNG seed."""
        sc = self.episode
        if sc.get('resources_on') and not hasattr(self, 'wait'):
            raise ValueError('a scarce-resource scenario needs env.scarce = true')
        # Reproducible respawns / invader delays inside the inherited COPA code.
        np.random.seed(sc['env_seed'])
        self.t = 0
        self.invader_respawn_time = 0
        self.num_agents = sc['start_n']
        self.composition = []          # composition events applied in this episode
        self.since_event = NO_EVENT
        world.agent_attributes = []
        for i, agent in enumerate(world.agents):
            agent.i = i
            agent.state.p_pos = np.zeros(2)
            agent.state.p_vel = np.zeros(2)
            agent.state.c = np.zeros(world.dim_c)
            agent.at = -1
            agent.hold = 0
            alive = i < sc['start_n']
            self._set_agent(agent, alive, np.array(sc['chars'][i], dtype=float),
                            np.array(sc['init_pos'][i]) if alive else np.zeros(2))
            world.agent_attributes.append(agent.attribute)
        world.other_entities = []
        for i, landmark in enumerate(world.landmarks):
            entity_type = np.zeros(5)
            landmark.alive = True
            if i == 0:
                landmark.type = 0
                entity_type[0] = 1
            elif i < 7:
                ty = (i - 1) % 3 + 1        # colours 1,2,3,1,2,3 as in COPA
                landmark.type = ty
                entity_type[ty] = 1
                landmark.state.p_pos = np.array(sc['resources'][i - 1], dtype=float)
                color = np.zeros(3); color[ty - 1] = 1
                landmark.color = color
            else:
                landmark.type = 4
                entity_type[-1] = 1
                landmark.state.p_pos = np.array(sc['invader'], dtype=float)
            # Entity features exactly as COPA: position (x, y) + one-hot type.
            world.other_entities.append(np.concatenate([landmark.state.p_pos, entity_type]))
        self.fill_observability_mask(world)

    @staticmethod
    def _set_agent(agent, alive, attribute, pos):
        """Activate or deactivate one agent slot (same fields as COPA's reset)."""
        agent.alive = bool(alive)
        agent.movable = bool(alive)
        agent.at = -1
        agent.hold = 0
        agent.state.p_vel = np.zeros(2)
        if alive:
            agent.attribute = attribute.copy()
            agent.state.p_pos = pos.astype(float).copy()
            agent.accel = attribute[-1] * 5      # COPA: speed attribute sets acceleration ...
            agent.max_speed = attribute[-1]      # ... and maximum speed
            agent.color = attribute[:3].copy()
        else:
            # Inactive slot: zero characteristics (masked everywhere anyway).
            agent.attribute = np.zeros(4)
            agent.state.p_pos = np.zeros(2)
            agent.color = np.zeros(3)

    def post_step(self, world):
        """COPA's post_step (respawns, invader motion, mask), then this step's composition events."""
        super().post_step(world)
        self._composition_step(world)

    def _composition_step(self, world):
        """Advance the step counter and apply this step's joins / leaves (shared with the multi-invader scenario)."""
        self.t += 1
        self.since_event = self.since_event + 1 if self.since_event < NO_EVENT else NO_EVENT
        changed = False
        for ev in self.episode['events']:
            if ev['step'] != self.t:
                continue
            agent = world.agents[ev['slot']]
            if ev['kind'] == 'join':
                self._set_agent(agent, True, np.array(ev['chars'], dtype=float), np.array(ev['pos'], dtype=float))
                self.num_agents += 1
                record = dict(step=self.t, event='join', agent_id=ev['slot'], chars=list(ev['chars']))
            else:
                dropped = int(agent.hold)
                self._set_agent(agent, False, np.zeros(4), np.zeros(2))
                self.num_agents -= 1
                record = dict(step=self.t, event='leave', agent_id=ev['slot'],
                              dropped_resource=COLORS.get(dropped))
            world.agent_attributes[ev['slot']] = agent.attribute
            self.composition.append(record)
            changed = True
        if changed:
            self.since_event = 0
            self.fill_observability_mask(world)


def separate_agents(world, passes=100, tol=1e-9):
    """Push overlapping active agents apart, half each, until every pair is at least in contact distance."""
    agents = [a for a in world.agents if a.alive]
    for _ in range(passes):
        moved = False
        for i, a in enumerate(agents):
            for b in agents[i + 1:]:
                delta = a.state.p_pos - b.state.p_pos
                dist, need = float(np.hypot(*delta)), a.size + b.size
                if dist >= need - tol:
                    continue
                unit = delta / dist if dist > 1e-9 else np.array([1.0, 0.0])
                push = unit * (need - dist) / 2
                a.state.p_pos = a.state.p_pos + push
                b.state.p_pos = b.state.p_pos - push
                moved = True
        if not moved:
            return


class DynamicResourceEnv:
    """One dynamic-team environment with channel, sensing and event log.

    Args:
        cfg: DyCon configuration.
        worker_seed: Seed of this worker's RNG used to sample *training*
            scenarios online (``seed + 1000 * rank`` as in COPA).
    """
    def __init__(self, cfg, worker_seed=0):
        """Build the MPE world exactly like ``mpe84.make_env`` and the side models."""
        from dycon.config import derived
        self.cfg = cfg
        geo = derived(cfg)
        self.n = cfg.env.n_slots
        self.max_steps = cfg.env.max_steps
        self.n_invaders = int(cfg.env.get('n_invaders', 1))
        self.multi = self.n_invaders > 1 or bool(cfg.env.get('scarce', False))
        if self.multi:                            # test sets S5_inv* / S5_scarce* (dycon/env/multi_invader.py)
            from dycon.env.multi_invader import MultiInvaderScenario
            self.scenario = MultiInvaderScenario(self.n, self.n_invaders)
        else:
            self.scenario = DynamicScenario(self.n)
        world = self.scenario.make_world()
        world.observable_range = geo.rho_o    # = 0.2, COPA's value, derived from the brief
        if cfg.env.get('solid_agents', False):    # test only: bodies cannot overlap (off = COPA's soft contact)
            physics = world.step

            def solid_step():
                """COPA's physics step, then the remaining overlaps removed."""
                physics()
                separate_agents(world)
            world.step = solid_step
        self.env = MultiAgentEnv(world, reset_callback=self.scenario.reset_world,
                                 reward_callback=self._observe_reward,
                                 observation_callback=self.scenario.observation,
                                 post_step_callback=self.scenario.post_step,
                                 done_callback=self.scenario.done)
        self.world = world
        self.channel = Channel(geo.r_c, cfg.consensus.K, self.n)
        self.mode = cfg.obs.mode
        # Mode B: cone of aperture fov_deg and length fov_range_m (converted with L, never hard-coded).
        # --ego: global-frame features with the agent's own pose (pose noise stubs in metres / degrees).
        self.sensing = OnboardSensing(geo.fov_range, geo.fov_rad, cfg.assumptions.modeB_track_ttl,
                                      self.n, len(world.landmarks), cfg.assumptions.modeB_heading_min_speed,
                                      ego=bool(cfg.obs.get('ego', False)), L=geo.L,
                                      pose_sigma=float(cfg.obs.get('pose_sigma_m', 0)) / geo.metres_per_unit,
                                      heading_sigma=np.radians(float(cfg.obs.get('heading_sigma_deg', 0))))
        self.metres_per_unit = geo.metres_per_unit
        self.rng = np.random.default_rng(int(worker_seed))
        self.train_spec = cfg.train_scenarios
        self.events = []
        self.t = 0
        # Reconnect `obs` option: ghost-teammate features from each agent's own local information.
        self.ghost = None
        if cfg.reconnect.mode == 'obs':
            from dycon.reconnect import GhostTracker
            self.ghost = GhostTracker(self.n, cfg.assumptions.reconnect_ghost_decay, cfg.env.max_steps)

    # ------------------------------------------------------------------ events
    def _observe_reward(self, agent, world):
        """Reward callback wrapper: calls COPA's ``reward`` ONCE and logs the task event.

        Classification mirrors ``support/event_metrics.py``: compare inventory and
        invader state before/after the original callback.
        """
        held_before = int(agent.hold)
        home = world.landmarks[0]                 # an invader that touches home is a breach, never a catch
        active = [lm.alive and not (k >= INVADER_LANDMARK and self.scenario.is_collision(home, lm))
                  for k, lm in enumerate(world.landmarks)]
        if self.multi:
            reward = self._observe_reward_multi(agent, world, held_before)
            self._record_touch(agent, world, active)
            return reward
        invader_alive = bool(world.landmarks[7].alive)
        reward = float(self.scenario.reward(agent, world))
        self._record_touch(agent, world, active)
        if not agent.alive:
            return reward
        step = self.t + 1          # the environment step being computed
        if invader_alive and not world.landmarks[7].alive:
            if agent.at == 4:
                self.events.append(dict(step=step, event='catch', agent_id=int(agent.i), reward=4.0))
            else:
                self.events.append(dict(step=step, event='breach', agent_id=None, reward=-4.0))
        self._log_task_events(agent, held_before, step)
        return reward

    def _record_touch(self, agent, world, active):
        """Landmark this agent used in this step (before a resource reappears elsewhere): label of the v4.5 intent loss."""
        if not agent.alive or agent.at < 0:
            return
        if agent.at == 0:                         # delivered at home
            self.touch[agent.i] = 0
            return
        kind = range(INVADER_LANDMARK, len(active)) if agent.at == 4 else range(1, INVADER_LANDMARK)
        gone = [k for k in kind if active[k] and not world.landmarks[k].alive]
        if gone:
            self.touch[agent.i] = gone[0]

    def _observe_reward_multi(self, agent, world, held_before):
        """Several invaders: an invader that dies while touching home is a breach, otherwise the agent caught it."""
        ids = self.scenario.invader_ids
        home = world.landmarks[0]
        before = {i: (bool(world.landmarks[i].alive), self.scenario.is_collision(home, world.landmarks[i])) for i in ids}
        reward = float(self.scenario.reward(agent, world))
        if not agent.alive:
            return reward
        step = self.t + 1
        for i in ids:
            alive, at_home = before[i]
            if alive and not world.landmarks[i].alive:
                if at_home:
                    self.events.append(dict(step=step, event='breach', agent_id=None, reward=-4.0))
                else:
                    self.events.append(dict(step=step, event='catch', agent_id=int(agent.i), reward=4.0))
        self._log_task_events(agent, held_before, step)
        return reward

    def _log_task_events(self, agent, held_before, step):
        """Pick-up / delivery events of this reward call (one invader or several)."""
        if held_before == 0 and int(agent.hold) in COLORS and int(agent.at) == int(agent.hold):
            c = float(agent.attribute[int(agent.hold) - 1])
            self.events.append(dict(step=step, event='collect', agent_id=int(agent.i),
                                    color=COLORS[int(agent.hold)], c=c, reward=10.0 * c))
        if held_before in COLORS and int(agent.hold) == 0 and agent.at == 0:
            self.events.append(dict(step=step, event='deliver', agent_id=int(agent.i),
                                    color=COLORS[held_before], reward=1.0))

    # -------------------------------------------------------------- interface
    def reset(self, scenario=None):
        """Start an episode; ``scenario=None`` samples a training scenario online.

        Returns:
            Observation dict (see :meth:`observe`).
        """
        if scenario is None:
            scenario = sample_scenario(self.rng, self.cfg, self.train_spec, 0, 'train')
        self.current = scenario
        self.scenario.set_episode(scenario)
        self.events = []
        self.touch = np.full(self.n, -1, dtype=np.int64)
        self.t = 0
        self.env.reset()
        self.channel.reset(scenario['channel']['p_loss'], scenario['channel']['delay'], scenario['drop_seed'])
        # Mode-B noise is always on: the scenario's per-episode draws, unless a fixed value is configured
        # (--p-d / --sigma [m] / --perception-delay). The stored scenario itself is never modified.
        mb, o = scenario['modeB'], self.cfg.obs
        p_d = mb['p_d'] if o.get('p_d') is None else float(o.p_d)
        sigma = mb['sigma'] if o.get('sigma_m') is None else float(o.sigma_m) / self.metres_per_unit
        delay = mb['delay'] if o.get('perception_delay') is None else int(o.perception_delay)
        self.sensing.reset(p_d, sigma, delay, scenario['sense_seed'])
        self.prev_alive = self.alive()
        if self.ghost is not None:
            self.ghost.reset()
        return self.observe(np.zeros(self.n, dtype=bool), np.zeros(self.n, dtype=bool))

    def set_max_steps(self, T):
        """Episode length of the following episodes (length curriculum / dashboard GIFs).

        Also used when sampling training scenarios (event schedules end at T).
        """
        self.max_steps = int(T)
        self.cfg.env.max_steps = int(T)

    def alive(self):
        """[N] bool activity of the agent slots."""
        return np.array([a.alive for a in self.world.agents], dtype=bool)

    def step(self, actions):
        """Advance one step with integer ``actions [N]``.

        Returns:
            ``(obs, reward, done, info)``: obs dict, team reward (sum of the
            per-agent COPA rewards), ``done`` at the 145-step horizon and
            ``info = {'events': [...this step's task + composition events]}``.
        """
        n_events = len(self.events)
        n_comp = len(self.scenario.composition)
        self.touch = np.full(self.n, -1, dtype=np.int64)
        _, rewards, _, _ = self.env.step(np.asarray(actions))
        self.t += 1
        alive = self.alive()
        join = alive & ~self.prev_alive
        leave = ~alive & self.prev_alive
        self.prev_alive = alive
        new = self.events[n_events:] + self.scenario.composition[n_comp:]
        obs = self.observe(join, leave)
        return obs, float(np.sum(rewards)), self.t >= self.max_steps, dict(events=new)

    def event_log(self):
        """All task + composition events of the current episode, sorted by step."""
        return sorted(self.events + list(self.scenario.composition), key=lambda e: e['step'])

    def observe(self, join, leave):
        """Build the per-step observation dict.

        Keys (N slots, L = 8 landmarks, K rounds):
            ``o [N,14] e [L,7] c [N,4] m [N,N+L] ms [N,N+L]``: COPA arrays
            (``ms`` = global mask M*, mixer only);
            ``pos [N,2] alive [N]``: physical state (channel / metrics only);
            ``G [N,N]``: communication graph; ``links [K,N,N]``: received messages;
            ``delay``: message delay of the episode; ``since_event``: steps since
            the last composition event; ``join``/``leave`` ``[N]``: this step's changes;
            ``t``: step index; in mode B also ``ob_self [N,12] ob_tok [N,N+L,10] ob_mask [N,N+L]``.

        Readout-only keys (:mod:`dycon.readout`; never given to the agent, which
        only accepts :data:`~dycon.modules.agent.LOCAL_KEYS`):
            ``vel [N,2]`` velocities; ``hold [N]`` colour carried (0 = none);
            ``at [N]`` task event of this step (1-3 collected colour, 4 caught
            invader, 0 delivered, -1 nothing); ``touch [N]`` landmark index of that event (-1 nothing);
            ``lm_alive [L]`` landmark activity.

        Reconnect ``obs`` option only: ``rc [N, 6]`` ghost-teammate features
        (:class:`dycon.reconnect.GhostTracker`), an agent-local input.
        """
        w = self.world
        o = np.stack([self.scenario.observation(a, w) for a in w.agents]).astype(np.float32)
        mask = w.observability_mask
        k = mask.shape[-1] // 2
        pos = np.stack([a.state.p_pos for a in w.agents]).astype(np.float32)
        alive = self.alive()
        G, links = self.channel.links(pos, alive)
        out = dict(o=o, e=np.stack(w.other_entities).astype(np.float32),
                   c=np.stack(w.agent_attributes).astype(np.float32),
                   m=mask[:, :k].astype(np.float32).copy(), ms=mask[:, k:].astype(np.float32).copy(),
                   pos=pos, alive=alive.astype(np.float32), G=G, links=links,
                   delay=np.int64(self.channel.delay), since_event=np.int64(self.scenario.since_event),
                   join=join.astype(np.float32), leave=leave.astype(np.float32), t=np.int64(self.t),
                   vel=np.stack([a.state.p_vel for a in w.agents]).astype(np.float32),
                   hold=np.array([int(a.hold) if a.alive else 0 for a in w.agents], dtype=np.int64),
                   at=np.array([int(a.at) if a.alive else -1 for a in w.agents], dtype=np.int64),
                   touch=self.touch.copy(),
                   lm_alive=np.array([float(lm.alive) for lm in w.landmarks], dtype=np.float32))
        if self.mode == 'B':
            out['ob_self'], out['ob_tok'], out['ob_mask'] = self.sensing.observe(w, self.t)
            out['heading_flip'] = self.sensing.last_flip.copy()     # diagnostic (1 flip, 0 no, -1 n/a)
        if self.ghost is not None:
            # Only agent i's own row of m / o (mode A) or its own tracks (mode B) and the links it received.
            out['rc'] = self.ghost.step(self.mode, alive, links, m=out['m'], o=o,
                                        ob_tok=out.get('ob_tok'), ob_mask=out.get('ob_mask'))
        return out
