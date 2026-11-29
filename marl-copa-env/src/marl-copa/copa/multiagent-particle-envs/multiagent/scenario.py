"""Base class every scenario (world definition) derives from."""
import numpy as np

# defines scenario upon which the world is built
class BaseScenario(object):
    """A scenario builds a world (make_world) and resets it per episode (reset_world)."""
    # create elements of the world
    def make_world(self):
        """Create and return the World with all its entities."""
        raise NotImplementedError()
    # create initial conditions of the world
    def reset_world(self, world):
        """Set the initial state of ``world`` for a new episode."""
        raise NotImplementedError()
