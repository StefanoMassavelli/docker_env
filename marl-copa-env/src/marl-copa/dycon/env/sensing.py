"""Observation mode B: onboard (egocentric) sensing with limited field of view.

Mode A (nominal) is COPA's omnidirectional observation: an agent sees every
entity within radius ``rho_o`` with exact absolute coordinates. Mode B models
onboard sensors (brief, observation modes):

* features per perceived entity ``[R(-theta)(p_j - p_i); type; q; age]``
  - ``R(-theta)(p_j - p_i)``: relative position in the agent's own frame;
    ``theta`` is the heading (flagged assumption: the environment has no explicit
    heading), taken from the velocity direction; it is held while the speed is at
    most ``assumptions.modeB_heading_min_speed`` and is 0 at the start of the episode;
  - ``type``: one-hot over [agent, home, red, green, blue, invader];
  - ``q``: entity status (flagged ``assumptions.modeB_q = status``): 1 if the
    perceived agent carries a resource, else 0; 1 for every landmark;
  - ``age``: steps since the detection was made (perception delay + memory);
* a cone: aperture ``phi`` (``obs.fov_deg`` = 120 deg) and length ``obs.fov_range_m``
  (1.13 m = equal area with mode A, converted to sim units with the map side L = 6.5 m; landmark size added, as in
  COPA's range rule). No occlusion;
* detection probability ``p_d`` and position noise ``N(0, sigma^2 I)``;
* perception delay of ``d_p`` steps;
  ``p_d``, ``sigma`` and ``d_p`` are resampled per episode (stored in the scenario).
  This noise is ALWAYS on in mode B (user decision); ``--p-d`` / ``--sigma`` /
  ``--perception-delay`` only replace the per-episode draws by fixed values.
* a track is kept ``assumptions.modeB_track_ttl`` steps after its last
  detection (that is what makes ``age`` informative).

Mode A is unchanged (COPA's observation, radius rho_o); communication (G_t, radius
r_c), messages and the mixer's global state / mask M* do not depend on the mode.

``--ego`` (global frame; user option, mode B only): detection is exactly the same (cone,
range, heading, p_d, noise), but each detected position is expressed in the common
global frame with the agent's own pose, ``p_j = p^_i + R(theta^_i) r_ij`` (``r_ij`` the
measured position in the robot frame), and the token becomes
``[p_j / L; type; q; age]``. ``ob_self`` gains ``[p_i / L; cos theta_i; sin theta_i;
p_home / L]`` (``SELF_DIM_EGO = 18``). The pose estimate ``p^_i, theta^_i`` is the
simulator pose plus the stub noises ``obs.pose_sigma_m`` / ``obs.heading_sigma_deg``
(default 0), drawn from a separate generator so the detections do not change. This
ASSUMES THE ROBOT'S POSE IS KNOWN IN A COMMON FRAME (motion capture on its own pose or
a shared onboard localisation).

Heading flips: ``last_flip [N]`` = 1 when an agent's heading turned by more than 90 deg
since the previous step, 0 when it did not, -1 when not applicable (inactive at either step).

Only the input of the encoder changes between the modes: in mode B every agent
has its *own* token set (egocentric), returned as ``ob_tok [N, N + L, 10]`` with
mask ``ob_mask [N, N + L]`` (column layout identical to COPA's mask: agent slots
first, then landmarks), plus proprioceptive features ``ob_self [N, 12]``
(own velocity in the own frame, held one-hot, touched one-hot). Absolute
positions never appear in mode B.
"""
import collections

import numpy as np

N_TYPES = 6           # agent, home, red, green, blue, invader
TOKEN_DIM = 2 + N_TYPES + 1 + 1
SELF_DIM = 2 + 4 + 6  # own velocity (own frame), held one-hot, touched one-hot
EGO_EXTRA = 2 + 2 + 2  # --ego: own position / L, (cos, sin) heading, home position / L
SELF_DIM_EGO = SELF_DIM + EGO_EXTRA


def self_dim(ego):
    """Size of the mode-B own-input vector (``ob_self``)."""
    return SELF_DIM_EGO if ego else SELF_DIM


def rotate(vec, theta):
    """Rotate 2-D vectors ``vec [..., 2]`` by ``-theta`` (world frame -> own frame)."""
    c, s = np.cos(theta), np.sin(theta)
    x, y = vec[..., 0], vec[..., 1]
    return np.stack([c * x + s * y, -s * x + c * y], -1)


def wrap(angle):
    """Wrap angles to (-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


class OnboardSensing:
    """Per-environment mode-B sensor model (detections, noise, delay, tracks).

    Args:
        sense_range: Cone length (sim units).
        fov_rad: Cone aperture in radians.
        track_ttl: Steps a track survives without a new detection.
        n_slots: Agent slots N.
        n_landmarks: Landmarks (home, 6 resources, invader).
        heading_min_speed: The heading follows the velocity only above this speed (sim units/s).
    """
    def __init__(self, sense_range, fov_rad, track_ttl, n_slots, n_landmarks, heading_min_speed=0.0, ego=False,
                 L=2.0, pose_sigma=0.0, heading_sigma=0.0):
        """Store static settings; call :meth:`reset` at the start of every episode.

        Extra args (``--ego``): ``ego`` global-frame features; ``L`` arena side (sim units, the
        normalisation); ``pose_sigma`` (sim units) / ``heading_sigma`` (rad) stub noises of the pose
        used in the conversion.
        """
        self.ego, self.L = bool(ego), float(L)
        self.pose_sigma, self.heading_sigma = float(pose_sigma), float(heading_sigma)
        self.range = float(sense_range)
        self.min_speed = float(heading_min_speed)
        self.fov = float(fov_rad)
        self.ttl = int(track_ttl)
        self.n = int(n_slots)
        self.nl = int(n_landmarks)
        self.k = self.n + self.nl

    def reset(self, p_d, sigma, delay, seed):
        """Start an episode with the per-episode draws stored in the scenario."""
        self.p_d, self.sigma, self.delay = float(p_d), float(sigma), int(delay)
        self.rng = np.random.default_rng(int(seed))
        self.pose_rng = np.random.default_rng([int(seed), 1])   # --ego pose noise: never shifts the detection draws
        self.heading = np.zeros(self.n)
        self.prev_heading = np.zeros(self.n)
        self.prev_active = np.zeros(self.n, dtype=bool)
        self.last_flip = np.full(self.n, -1, dtype=np.int8)
        # Detection snapshots waiting for the perception delay to expire.
        self.pending = collections.deque()
        # Tracks: feature (without age) and the step of the detection.
        self.track_feat = np.zeros((self.n, self.k, TOKEN_DIM - 1), dtype=np.float32)
        self.track_t = np.full((self.n, self.k), -10 ** 6, dtype=np.int64)
        self.track_ok = np.zeros((self.n, self.k), dtype=bool)

    def _entities(self, world):
        """Positions, type indices, status q and activity of all N + L entities."""
        pos = np.zeros((self.k, 2))
        typ = np.zeros(self.k, dtype=np.int64)
        q = np.zeros(self.k)
        alive = np.zeros(self.k, dtype=bool)
        size = np.zeros(self.k)
        for j, a in enumerate(world.agents):
            pos[j], typ[j], q[j], alive[j] = a.state.p_pos, 0, float(a.hold > 0), a.alive
        for j, lm in enumerate(world.landmarks):
            # COPA landmark.type: 0 home, 1-3 colour, 4 invader -> sensing type = type + 1.
            pos[self.n + j], typ[self.n + j], q[self.n + j] = lm.state.p_pos, int(lm.type) + 1, 1.0
            alive[self.n + j], size[self.n + j] = lm.alive, lm.size
        return pos, typ, q, alive, size

    def observe(self, world, t):
        """Sense at step ``t`` and return the delayed, tracked mode-B observation.

        The random draws have a fixed shape every step, so the detection stream
        of a scenario does not depend on the policy being evaluated.

        Returns:
            ``(ob_self [N, 12], ob_tok [N, N+L, 10], ob_mask [N, N+L])``.
        """
        pos, typ, q, ent_alive, size = self._entities(world)
        draw_detect = self.rng.random((self.n, self.k))
        draw_noise = self.rng.normal(size=(self.n, self.k, 2))
        if self.ego:
            pose_noise = self.pose_rng.normal(size=(self.n, 3))
            home = np.asarray(world.landmarks[0].state.p_pos, dtype=float)
        ob_self = np.zeros((self.n, self_dim(self.ego)), dtype=np.float32)
        snapshot = np.zeros((self.n, self.k), dtype=bool)
        feats = np.zeros((self.n, self.k, TOKEN_DIM - 1), dtype=np.float32)
        for i, agent in enumerate(world.agents):
            if not agent.alive:
                continue
            vel = agent.state.p_vel
            if np.hypot(*vel) > self.min_speed:          # else keep the previous heading
                self.heading[i] = np.arctan2(vel[1], vel[0])
            th = self.heading[i]
            hold = np.zeros(4); hold[agent.hold] = 1
            at = np.zeros(6); at[agent.at + 1] = 1
            if self.ego:
                p_i = np.asarray(agent.state.p_pos, dtype=float)
                ob_self[i] = np.concatenate([rotate(np.asarray(vel), th), hold, at, p_i / self.L,
                                             [np.cos(th), np.sin(th)], home / self.L])
            else:
                ob_self[i] = np.concatenate([rotate(np.asarray(vel), th), hold, at])
            rel = pos - agent.state.p_pos
            dist = np.hypot(rel[:, 0], rel[:, 1])
            bearing = wrap(np.arctan2(rel[:, 1], rel[:, 0]) - th)
            # Cone: same range rule as COPA's mask (landmark size added) with the cone length, plus the
            # aperture and p_d.
            visible = ent_alive & (dist <= self.range + size) & (np.abs(bearing) <= self.fov / 2)
            visible &= draw_detect[i] < self.p_d
            visible[i] = False
            ego = rotate(rel, th) + self.sigma * draw_noise[i]
            if self.ego:
                # Robot frame -> common global frame with the agent's own (estimated) pose.
                p_hat = np.asarray(agent.state.p_pos, dtype=float) + self.pose_sigma * pose_noise[i, :2]
                th_hat = th + self.heading_sigma * pose_noise[i, 2]
                ego = (p_hat + rotate(ego, -th_hat)) / self.L
            onehot = np.eye(N_TYPES)[typ]
            feats[i] = np.concatenate([ego, onehot, q[:, None]], -1)
            snapshot[i] = visible
        # Heading flips (diagnostic): > 90 deg turn between consecutive steps, agents active at both.
        active = np.array([a.alive for a in world.agents], dtype=bool)
        both = active & self.prev_active
        turn = np.abs(wrap(self.heading - self.prev_heading)) > np.pi / 2
        self.last_flip = np.where(both, turn.astype(np.int8), np.int8(-1)).astype(np.int8)
        self.prev_heading = self.heading.copy()
        self.prev_active = active
        # Perception delay: what arrives now was sensed ``delay`` steps ago.
        self.pending.append((t, snapshot, feats))
        while self.pending and self.pending[0][0] <= t - self.delay:
            t_det, det, ft = self.pending.popleft()
            self.track_feat[det] = ft[det]
            self.track_t[det] = t_det
            self.track_ok |= det
        age = (t - self.track_t).astype(np.float32)
        self.track_ok &= age <= self.ttl
        # Tracks of agents that left / of the observer itself are meaningless.
        alive_agents = np.array([a.alive for a in world.agents])
        self.track_ok[~alive_agents] = False
        ob_mask = self.track_ok.astype(np.float32)
        ob_tok = np.concatenate([self.track_feat, age[..., None]], -1) * ob_mask[..., None]
        return ob_self, ob_tok.astype(np.float32), ob_mask
