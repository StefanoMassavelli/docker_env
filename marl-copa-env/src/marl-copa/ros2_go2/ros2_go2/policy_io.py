"""Turn real robot states into the exact MPE84 input tensors of a trained policy.

Pure numpy (no ROS imports) so it can be unit-tested anywhere. The exported
policy (scripts/export_policy.py) always takes the training shapes:
``n_agents`` agent slots (slot 0 = this robot, then peers, then inactive
slots) and ``n_landmarks`` landmark slots, with the same feature layout and
visibility masks as ``copa/environment/mpe84.py``.

Units: robot positions/velocities are metres and m/s in the shared odometry
frame (origin = home). They are divided by ``scale`` (metres per MPE unit).
"""
import math
import numpy as np

# Discrete MPE actions as world-frame unit directions (see multiagent/environment.py).
ACTION_DIRECTIONS = {0: (0.0, 0.0), 1: (-1.0, 0.0), 2: (1.0, 0.0), 3: (0.0, -1.0), 4: (0.0, 1.0)}

# MPE84 landmark slots: 0 home, 1-6 resources (colours 1, 2, 3, 1, 2, 3), 7 invader.
HOME = dict(x=0.0, y=0.0, type=0, size=0.08, alive=True)


def default_meta():
    """Shapes and ranges of the MPE84 training setup (used when metadata.json lacks them)."""
    return dict(n_agents=6, n_landmarks=8, observation_dim=14, attribute_dim=4, entity_dim=7,
                comm_range=0.5, observable_range=0.2, hidden_dim=128)


def agent_observation(state, scale):
    """14-dim MPE84 observation: velocity, position, held one-hot (4), touched one-hot (6).

    Args:
        state: Dict with x, y, vx, vy (metres, m/s), hold (0 = nothing, 1-3 colour)
            and at (-1 nothing, 0 home, 1-3 resource colour, 4 invader).
        scale: Metres per MPE unit.

    Returns:
        Float array of shape [14].
    """
    hold = np.zeros(4)
    hold[int(state.get('hold', 0))] = 1.0
    at = np.zeros(6)
    at[int(state.get('at', -1)) + 1] = 1.0
    return np.concatenate([[state['vx'] / scale, state['vy'] / scale],
                           [state['x'] / scale, state['y'] / scale], hold, at])


def build_inputs(own, peers, prev_actions, scale, meta=None, landmarks=None, rnn_hidden=None):
    """Assemble the policy inputs for this robot (slot 0) and its peers.

    Args:
        own: This robot's state dict (see :func:`agent_observation`) plus
            ``attributes`` (3 colour skills and a speed, as in training).
        peers: Peer state dicts of the same form, nearest first; at most
            ``n_agents - 1`` are used, the remaining slots stay inactive.
        prev_actions: Previous action of own robot followed by the peers' ones.
        scale: Metres per MPE unit.
        meta: Shapes and ranges (:func:`default_meta` if None).
        landmarks: Perceived landmarks as dicts (x, y in metres, type 0-4,
            size in MPE units, alive) keyed by slot index 0-7. Defaults to only
            the home base at the origin; unperceived slots are marked absent.
        rnn_hidden: This robot's GRU state [hidden_dim] (zeros if None); peers get zeros.

    Returns:
        Dict of float32/int64 arrays named like the exported model inputs:
        observation [1,N,14], entities [1,L,7], attributes [1,N,4],
        local_mask [1,N,N+L], full_mask [1,N,N+L], rnn_hidden [1,N,H], prev_action [1,N].
    """
    meta = dict(default_meta(), **(meta or {}))
    n, n_lm = meta['n_agents'], meta['n_landmarks']
    k = n + n_lm
    agents = [own] + list(peers)[:n - 1]
    landmarks = {0: HOME} if landmarks is None else landmarks

    o = np.zeros((n, meta['observation_dim']))
    c = np.zeros((n, meta['attribute_dim']))
    pos = np.zeros((n, 2))
    for i, state in enumerate(agents):
        o[i] = agent_observation(state, scale)
        c[i] = state['attributes']
        pos[i] = (state['x'] / scale, state['y'] / scale)

    e = np.zeros((n_lm, meta['entity_dim']))
    lm_alive = np.zeros(n_lm, dtype=bool)
    lm_pos, lm_size = np.zeros((n_lm, 2)), np.zeros(n_lm)
    for j, lm in landmarks.items():
        lm_pos[j] = (lm['x'] / scale, lm['y'] / scale)
        lm_size[j] = lm.get('size', 0.05)
        lm_alive[j] = bool(lm.get('alive', True))
        e[j, :2] = lm_pos[j]
        e[j, 2 + int(lm['type'])] = 1.0

    # Same rule as Scenario.fill_observability_mask in mpe84.py.
    m = np.zeros((n, k))
    ms = np.zeros((n, k))
    r = meta['observable_range']
    for i in range(len(agents)):
        for j in range(len(agents)):
            ms[i, j] = 1.0
            if np.linalg.norm(pos[i] - pos[j]) <= r:
                m[i, j] = 1.0
        for j in range(n_lm):
            if lm_alive[j]:
                ms[i, n + j] = 1.0
                if np.linalg.norm(pos[i] - lm_pos[j]) <= r + lm_size[j]:
                    m[i, n + j] = 1.0

    h = np.zeros((n, meta['hidden_dim']))
    if rnn_hidden is not None:
        h[0] = np.asarray(rnn_hidden).reshape(-1)
    a = np.zeros(n, dtype=np.int64)
    a[:len(agents)] = list(prev_actions)[:len(agents)] + [0] * (len(agents) - len(prev_actions))
    f32 = lambda x: np.asarray(x, dtype=np.float32)[None]
    return dict(observation=f32(o), entities=f32(e), attributes=f32(c), local_mask=f32(m),
                full_mask=f32(ms), rnn_hidden=f32(h), prev_action=a[None])


def select_peers(own, peers, comm_range_m, max_peers):
    """Keep peers within ``comm_range_m`` metres of ``own``, nearest first."""
    def dist(p):
        return math.hypot(p['x'] - own['x'], p['y'] - own['y'])
    return sorted((p for p in peers if dist(p) <= comm_range_m), key=dist)[:max_peers]


def action_to_cmd_vel(action, yaw, v_max):
    """Convert a world-frame MPE action into a body-frame velocity command.

    Args:
        action: Discrete action 0-4.
        yaw: Robot heading in radians (odometry frame).
        v_max: Linear speed in m/s.

    Returns:
        ``(vx, vy, omega_z)`` for geometry_msgs/Twist (Go2 can move sideways).
    """
    wx, wy = ACTION_DIRECTIONS[int(action)]
    vx = math.cos(yaw) * wx + math.sin(yaw) * wy
    vy = -math.sin(yaw) * wx + math.cos(yaw) * wy
    return v_max * vx, v_max * vy, 0.0
