"""Observe original reward callbacks once per agent and encode native-rendered video."""

import math
from pathlib import Path
from .common import require


# Resource colour codes used by the MPE84 task (agent.hold / landmark index).
COLORS = {1: 'red', 2: 'green', 3: 'blue'}


class EventMetrics:
    """Count pickups, deliveries and defenses by wrapping the environment's reward callback.

    The wrapped callback is still called exactly once per agent and step, and
    every reward is checked against the events observed, so the metrics are
    guaranteed to explain the return reported by the environment.
    """
    def __init__(self, environment):
        """Install the observer on ``environment`` (an author MPE84 environment).

        Args:
            environment: Environment whose ``reward_callback`` is wrapped.
        """
        self.environment = environment
        self.original_reward = environment.reward_callback
        environment.reward_callback = self.observe_reward
        self.reset()

    def reset(self):
        """Clear all counters at the start of an episode."""
        self.step = 0
        self.events = []
        self.environment_return = 0.0
        self.pickup_reward = 0.0
        self.agents = {
            int(a.i): dict(pickups=0, deliveries=0, defense_successes=0,
                           pickups_by_color=dict.fromkeys(COLORS.values(), 0),
                           deliveries_by_color=dict.fromkeys(COLORS.values(), 0))
            for a in self.environment.world.agents
        }
        self.defense_failures = 0

    def event(self, kind, agent=None, color=None, reward=0.0):
        """Append one event record for the per-step event log.

        Args:
            kind: Event name ('pickup', 'delivery', 'defense_success', ...).
            agent: Agent index, or None for team events.
            color: Resource colour name, if any.
            reward: Reward contributed by the event.
        """
        self.events.append(dict(step=self.step, event=kind, agent_id=agent,
                                resource_color=color, reward_contribution=reward))

    def observe_reward(self, agent, world):
        """Reward callback replacement: call the original once and classify the outcome.

        Args:
            agent: The agent whose reward is computed.
            world: The MPE world.

        Returns:
            The original reward, unchanged.

        Raises:
            AssertionError: If the reward is not explained by the observed events.
        """
        active = bool(agent.alive)
        held_before = int(agent.hold)
        invader_was_alive = bool(world.landmarks[7].alive)
        # Landmark 7 is the invader; it dies when it is caught or reaches home.
        # The original callback mutates inventory and invader state. Calling it
        # exactly once is essential; do not call it a second time for metrics.
        result = self.original_reward(agent, world)
        self.environment_return += float(result)
        expected = 0.0
        if active:
            counters = self.agents[int(agent.i)]
            # Invader resolved this step: caught by an agent at the invader (at == 4) or a home breach.
            if invader_was_alive and not world.landmarks[7].alive:
                if agent.at == 4:
                    counters['defense_successes'] += 1
                    expected += 4.0
                    self.event('defense_success', int(agent.i), reward=4.0)
                else:
                    self.defense_failures += 1
                    expected -= 4.0
                    # Home breaches are team events; the first agent whose
                    # callback sees the breach is not necessarily responsible.
                    self.event('defense_failure', reward=-4.0)
            # Pickup: agent was empty, now holds the colour of the resource it is on.
            if held_before == 0 and int(agent.hold) in COLORS and int(agent.at) == int(agent.hold):
                color = COLORS[int(agent.hold)]
                counters['pickups'] += 1
                counters['pickups_by_color'][color] += 1
                # Pickup reward = agent's skill for that colour x 10.
                contribution = float(agent.attribute[int(agent.hold) - 1]) * 10.0
                self.pickup_reward += contribution
                expected += contribution
                self.event('pickup', int(agent.i), color, contribution)
            # Delivery: agent was holding a resource and is now empty at home (at == 0).
            if held_before in COLORS and int(agent.hold) == 0 and agent.at == 0:
                color = COLORS[held_before]
                counters['deliveries'] += 1
                counters['deliveries_by_color'][color] += 1
                expected += 1.0
                self.event('delivery', int(agent.i), color, 1.0)
        if not math.isclose(float(result), expected, rel_tol=1e-10, abs_tol=1e-8):
            raise AssertionError('Reward does not match observed events: {} != {}'.format(result, expected))
        return result

    def snapshot(self):
        """Return the episode totals collected so far.

        Returns:
            Dict with pickups, deliveries, defenses, success rate, pickup reward,
            reconstructed return and per-agent counters.
        """
        pickups = sum(a['pickups'] for a in self.agents.values())
        deliveries = sum(a['deliveries'] for a in self.agents.values())
        successes = sum(a['defense_successes'] for a in self.agents.values())
        resolved = successes + self.defense_failures
        return dict(resource_pickups=pickups, resource_deliveries=deliveries,
                    defense_successes=successes, defense_failures=self.defense_failures,
                    defense_success_rate=successes / resolved if resolved else None,
                    pickup_reward=self.pickup_reward,
                    reconstructed_return=self.pickup_reward + deliveries + 4 * successes - 4 * self.defense_failures,
                    per_agent=self.agents)

    def finish(self, episode_return):
        """Finalise the episode and verify the bookkeeping.

        Args:
            episode_return: Return reported by the environment.

        Returns:
            :meth:`snapshot` plus end-of-episode state and verification flags.

        Raises:
            RuntimeError: If inventory or reward reconstruction does not match.
        """
        result = self.snapshot()
        carried = sum(int(a.alive and a.hold > 0) for a in self.environment.world.agents)
        require(result['resource_pickups'] - result['resource_deliveries'] == carried, 'Resource inventory balance mismatch')
        require(math.isclose(result['reconstructed_return'], episode_return, rel_tol=1e-10, abs_tol=1e-8), 'Event reward reconstruction mismatch')
        require(math.isclose(self.environment_return, episode_return, rel_tol=1e-10, abs_tol=1e-8), 'Observed callback return mismatch')
        result.update(resources_carried_at_end=carried,
                      invader_unresolved_at_end=bool(self.environment.world.landmarks[7].alive),
                      reward_reconstruction_verified=True, inventory_balance_verified=True)
        return result


class NativeGif:
    """Record one episode with the author's native renderer into a looping GIF."""
    def __init__(self, path, fps):
        """Create an empty recording.

        Args:
            path: Output GIF file.
            fps: Playback frame rate, in (0, 100].
        """
        if not 0 < fps <= 100:
            raise ValueError('GIF frame rate must be between 0 and 100 fps')
        self.path = Path(path)
        self.fps = fps
        self.images = []
        self.frames = 0

    def append_frame(self, image):
        """Add one PIL image (converted to a 256-colour palette) to the recording."""
        from PIL import Image
        # Keep palette images in memory only for this episode (~100 MB at the
        # native size); close() frees them before the next recording starts.
        self.images.append(image.convert('RGB').quantize(
            colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
        self.frames += 1

    def write(self, environment):
        """Render the current environment state natively and add it as a frame."""
        import numpy as np
        from PIL import Image
        frame = environment.render(mode='rgb_array')[0]
        require(frame.ndim == 3 and frame.shape[2] == 3, 'Native renderer did not return RGB frames')
        self.append_frame(Image.fromarray(np.asarray(frame, dtype=np.uint8)))

    def close(self):
        """Write the GIF, re-open it to verify frames and duration, and free memory.

        Returns:
            Metadata dict (path, frame counts, real fps, duration, verification flags).
        """
        from PIL import Image
        require(self.frames == len(self.images) == 146, 'Expected 146 GIF frames')
        # 146 frames = the reset state plus 145 environment steps.
        # GIF stores time in 10 ms units. Vary durations between 80 and 90 ms
        # at 12 fps so rounding does not speed the recording up to 12.5 fps.
        durations = [(round((i + 1) * 100 / self.fps) - round(i * 100 / self.fps)) * 10
                     for i in range(self.frames)]
        self.images[0].save(self.path, format='GIF', save_all=True,
                            append_images=self.images[1:], duration=durations,
                            loop=0, disposal=2, optimize=False)
        self.images.clear()
        elapsed_ms = 0
        with Image.open(self.path) as animation:
            # Pillow merges consecutive identical images and adds their durations.
            # Without an overlay, a stationary environment can legitimately do this.
            encoded_frames = animation.n_frames
            require(animation.format == 'GIF' and 1 <= encoded_frames <= self.frames, 'GIF decode/frame count mismatch')
            require(animation.info['loop'] == 0, 'GIF must loop indefinitely')
            for i in range(animation.n_frames):
                animation.seek(i)
                animation.load()
                elapsed_ms += animation.info['duration']
            require(elapsed_ms == sum(durations), 'GIF duration mismatch')
        return dict(path=str(self.path), frames=encoded_frames, rendered_frames=self.frames,
                    fps=self.frames * 1000 / elapsed_ms,
                    requested_fps=self.fps, duration_seconds=elapsed_ms / 1000,
                    loop=0, decode_verified=True, format='GIF',
                    renderer='unmodified author render(rgb_array)')
