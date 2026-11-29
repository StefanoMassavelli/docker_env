"""Radio channel between agents: communication graph, message loss, delay, byte counts.

The channel is simulated inside each environment worker so that every random
draw comes from the scenario (``drop_seed``) and is identical for every method.

Brief / user specification
--------------------------
* Graph ``G_t``: agents i and l are linked if both are active and their distance
  is <= ``r_c`` (nominal 0.4 L).
* Loss: per episode ``p ~ U(0, 0.3)``; each message (one per sender->receiver
  pair per consensus round) is dropped independently with probability ``p``.
  A lost message simply removes that neighbour from that round's average.
* Delay: per episode ``d in {0, 1, 2}`` steps; every message of the episode
  arrives ``d`` steps late. The delay itself is applied by the consensus
  module (it keeps the message history); the channel only reports ``d``.
* Bytes (metric M7): ``4 * K * sum_i (1 + d_c + d_psi + m * |S_i|)`` where
  ``|S_i|`` is the number of plan rows agent i holds. The flagged relayed row
  age (assumptions.row_expiry = relay_age) adds ``age_bytes_per_row`` per row
  and is reported separately.

Conventions (flagged in config): the range is checked at *receive* time.
"""
import numpy as np


class Channel:
    """Per-episode radio channel of one environment.

    Args:
        r_c: Communication radius in simulator units.
        K: Consensus rounds per step (one message per sender per round).
        n_slots: Number of agent slots N.
    """
    def __init__(self, r_c, K, n_slots):
        """Store the static settings; call :meth:`reset` before each episode."""
        self.r_c = float(r_c)
        self.K = int(K)
        self.n = int(n_slots)
        self.p_loss = 0.0
        self.delay = 0
        self.rng = np.random.default_rng(0)

    def reset(self, p_loss, delay, drop_seed):
        """Start an episode with loss probability ``p_loss``, delay ``delay`` and the drop RNG seed."""
        self.p_loss = float(p_loss)
        self.delay = int(delay)
        self.rng = np.random.default_rng(int(drop_seed))

    def graph(self, pos, alive):
        """Communication graph G_t.

        Args:
            pos: [N, 2] positions.
            alive: [N] bool/0-1 activity flags.

        Returns:
            float32 [N, N], ``G[i, l] = 1`` iff i != l, both alive and ``|p_i - p_l| <= r_c``.
        """
        alive = np.asarray(alive, dtype=bool)
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        g = (dist <= self.r_c) & alive[:, None] & alive[None, :]
        np.fill_diagonal(g, False)
        return g.astype(np.float32)

    def links(self, pos, alive):
        """Receive masks of the K rounds of this step.

        Every directed message (receiver i, sender l, round k) on an edge of G_t
        is kept with probability ``1 - p_loss`` (independent draws). With K = 0
        an empty [0, N, N] array is returned.

        Returns:
            ``(G, links)``: G [N, N] and links [K, N, N] (float32, ``links[k, i, l] = 1``
            iff i receives l's round-k message).
        """
        g = self.graph(pos, alive)
        keep = self.rng.random((self.K, self.n, self.n)) >= self.p_loss
        return g, (g[None] * keep).astype(np.float32)


def message_bytes(rows_held, K, d_c, d_psi, m, bytes_per_float=4, age_bytes_per_row=0):
    """Bytes sent in one step according to the user's M7 formula.

    Args:
        rows_held: Iterable with ``|S_i|`` (rows of the plan copy) for every *active* sender.
        K: Rounds per step.
        d_c, d_psi, m: Characteristic size, psi size, number of roles.
        bytes_per_float: Bytes per transmitted number (4).
        age_bytes_per_row: Extra bytes per row for the relayed age (flagged assumption).

    Returns:
        ``(payload_bytes, age_bytes)`` where ``payload_bytes`` is exactly
        ``bytes_per_float * K * sum_i(1 + d_c + d_psi + m * |S_i|)``.
    """
    rows_held = list(rows_held)
    payload = bytes_per_float * K * sum(1 + d_c + d_psi + m * s for s in rows_held)
    ages = age_bytes_per_row * K * sum(rows_held)
    return payload, ages
