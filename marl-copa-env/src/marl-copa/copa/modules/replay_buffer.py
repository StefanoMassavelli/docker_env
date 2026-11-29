"""Fixed-size FIFO replay buffer of transition windows."""
import numpy as np
import random

class ReplayBuffer:
    """Ring buffer: once ``capacity`` is reached the oldest entries are overwritten."""
    def __init__(self, capacity=100000):
        """Create an empty buffer holding at most ``capacity`` entries."""
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, *args):
        """Store one entry (a tuple of arrays, e.g. O, E, C, M, MS, A, R of a window)."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = args
        self.position = (self.position+1) % self.capacity

    def sample(self, batch_size):
        """Draw ``batch_size`` distinct entries uniformly at random.

        Returns:
            An iterator yielding one stacked numpy array per tuple field.
        """
        batch = random.sample(self.buffer, batch_size)
        return map(np.stack, zip(*batch))

    def __len__(self):
        """Number of stored entries."""
        return len(self.buffer)
