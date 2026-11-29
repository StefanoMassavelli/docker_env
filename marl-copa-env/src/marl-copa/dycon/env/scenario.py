"""Scenarios: everything random about one episode, stored so that replays are identical.

A *scenario* is a JSON-serialisable dict that fixes every random draw of an
episode, so every method, seed and ablation faces exactly the same episodes
(paired comparison, scenario by scenario). Fields:

``id``, ``set``           : index and name of the scenario set.
``start_n``               : team size at step 0; slots ``0..start_n-1`` are active.
``chars``                 : characteristics [c_r, c_g, c_b, speed] of every slot at step 0
                            (inactive slots: zeros; joiners carry their own in ``events``).
``init_pos``              : start positions of the initial agents (COPA circle around home).
``resources``             : start positions of the 6 resources (colours r,g,b,r,g,b).
``invader``               : start position of the invader.
``events``                : composition schedule, list of
                            ``{step, kind: 'join'|'leave', slot, chars?, pos?}``; an event with
                            ``step = s`` is applied right after environment step ``s``.
``env_seed``              : seeds numpy's global RNG at reset; drives resource respawns
                            and invader respawn delays inside the inherited COPA code.
``sense_seed``            : RNG of the mode-B detections / noise.
``drop_seed``             : RNG of the per-round message drops.
``channel``               : ``{p_loss, delay}`` drawn once per episode.
``modeB``                 : ``{p_d, sigma, delay}`` drawn once per episode (used in mode B only).

Scenario *sets* (Val and the test sets) are generated once by
``python -m dycon.generate_scenarios`` and saved to ``dycon/scenarios/<set>.json``
together with ``MANIFEST.json`` (SHA-256 of every file). :func:`load_set`
verifies the hash every time a set is read. Training episodes are sampled
online with the same :func:`sample_scenario` and the ``train_scenarios`` spec.
"""
import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np

SCENARIO_DIR = Path(__file__).resolve().parents[1] / 'scenarios'
MANIFEST = 'MANIFEST.json'
# Bumped whenever the sampler changes in a way that alters generated files.
GENERATOR_VERSION = 1
# Seeds are drawn from [1, SEED_HIGH): positive 31-bit values accepted by numpy.
SEED_HIGH = 2 ** 31 - 1


@contextlib.contextmanager
def numpy_global_seed(seed):
    """Temporarily seed numpy's *global* RNG, restoring its previous state afterwards.

    The COPA position samplers use ``np.random`` directly; this lets the
    scenario generator call them reproducibly without disturbing the caller.
    """
    state = np.random.get_state()
    np.random.seed(int(seed))
    try:
        yield
    finally:
        np.random.set_state(state)


def _copa_scenario_class():
    """Import the unmodified COPA ``mpe84.Scenario`` (needs dycon.paths.setup())."""
    from dycon import paths
    paths.setup()
    from environment.mpe84 import Scenario
    return Scenario


def sample_chars(rng, cfg, kind):
    """Draw one characteristic vector [c_r, c_g, c_b, speed].

    Args:
        rng: ``numpy.random.Generator``.
        cfg: Configuration.
        kind: ``'train'`` (discrete brief values) or ``'test'`` (uniform ranges).
    """
    if kind == 'train':
        c = rng.choice(cfg.env.train_c_values, size=3)
        s = rng.choice(cfg.env.train_speed_values)
    elif kind == 'test':
        c = rng.uniform(*cfg.env.test_c_range, size=3)
        s = rng.uniform(*cfg.env.test_speed_range)
    else:
        raise ValueError('chars must be train or test')
    return [float(x) for x in c] + [float(s)]


def initial_positions(n, radius):
    """COPA start layout: ``n`` agents evenly spaced on a circle around home."""
    th = np.arange(n) / n * np.pi * 2
    return [[float(np.cos(t) * radius), float(np.sin(t) * radius)] for t in th]


def event_interval(cfg, spec):
    """``(lo, hi)`` of the event interval of a set: its own ``event_interval`` (``slow`` =
    ``assumptions.slow_event_interval``, or ``[lo, hi]``), else ``env.event_interval``."""
    own = spec.get('event_interval') if hasattr(spec, 'get') else None
    if own == 'slow':
        return tuple(cfg.assumptions.slow_event_interval)
    if own is not None:
        return tuple(own)
    return tuple(cfg.env.event_interval)


def min_lifetime(cfg, spec):
    """Minimum presence (steps) before an agent may leave: the set's own value, else ``env.min_lifetime`` (or None)."""
    own = spec.get('min_lifetime') if hasattr(spec, 'get') else None
    return own if own is not None else cfg.env.get('min_lifetime')


def _events_min_lifetime(rng, cfg, spec, start_n, max_steps, n_slots, box, limit):
    """Event generation when ``min_lifetime`` is set (kinds and slots decided together).

    Same rules as :func:`_schedule` + the slot loop of :func:`sample_scenario`, except
    that a leave may only pick an agent present for at least ``limit`` steps; if no
    agent qualifies, a ``mixed`` set turns the event into a join (when below
    ``n_max``) and otherwise the event is skipped. Used only for sets / configs that
    set ``min_lifetime``, so every stored set keeps its exact random stream.
    """
    lo, hi = event_interval(cfg, spec)
    n_min, n_max = spec.n_range
    if spec.events == 'none' or n_min == n_max or rng.random() >= spec.event_prob:
        return []
    since = {i: 0 for i in range(start_n)}                      # active slot -> step it became active
    freed_at = {s: -1 for s in range(start_n, n_slots)}
    events, t = [], 0
    while True:
        t += int(rng.integers(lo, hi + 1))
        if t >= max_steps:
            break
        n = len(since)
        if spec.events == 'join':
            if n >= n_max:
                break
            kind = 'join'
        elif spec.events == 'leave':
            if n <= n_min:
                break
            kind = 'leave'
        else:
            kind = 'join' if n <= n_min else 'leave' if n >= n_max else \
                ('join' if rng.random() < cfg.assumptions.dvar_add_prob else 'leave')
        if kind == 'leave':
            old = sorted(a for a, s0 in since.items() if t - s0 >= limit)
            if not old:
                if spec.events == 'mixed' and n < n_max:
                    kind = 'join'
                else:
                    continue
        if kind == 'join':
            slot = sorted(freed_at, key=lambda s: (freed_at[s], s))[0]
            del freed_at[slot]
            since[slot] = t
            events.append(dict(step=t, kind='join', slot=int(slot), chars=sample_chars(rng, cfg, spec.chars),
                               pos=[float(x) for x in rng.uniform(-box, box, size=2)]))
        else:
            slot = int(rng.choice(old))
            del since[slot]
            freed_at[slot] = t
            events.append(dict(step=t, kind='leave', slot=slot))
    return events


def _schedule(rng, cfg, spec, start_n, max_steps):
    """Draw the composition-event times and kinds (slots are assigned later).

    Events happen every ``nu ~ U{lo..hi}`` steps. ``events`` decides the kind:
    ``join`` until ``n_range[1]``, ``leave`` until ``n_range[0]``, ``mixed`` =
    add with probability ``assumptions.dvar_add_prob`` (forced add at the lower
    bound, forced remove at the upper bound).

    Returns:
        List of ``(step, kind)``.
    """
    lo, hi = event_interval(cfg, spec)
    n_min, n_max = spec.n_range
    if spec.events == 'none' or n_min == n_max or rng.random() >= spec.event_prob:
        return []
    out, n, t = [], start_n, 0
    while True:
        t += int(rng.integers(lo, hi + 1))
        if t >= max_steps:
            break
        if spec.events == 'join':
            if n >= n_max:
                break
            kind = 'join'
        elif spec.events == 'leave':
            if n <= n_min:
                break
            kind = 'leave'
        else:
            if n <= n_min:
                kind = 'join'
            elif n >= n_max:
                kind = 'leave'
            else:
                kind = 'join' if rng.random() < cfg.assumptions.dvar_add_prob else 'leave'
        n += 1 if kind == 'join' else -1
        out.append((t, kind))
    return out


def sample_scenario(rng, cfg, spec, index=0, set_name='train'):
    """Sample one complete scenario.

    Args:
        rng: ``numpy.random.Generator`` (the only source of randomness).
        cfg: Configuration.
        spec: Scenario-set spec (``start_n``, ``n_range``, ``events``, ``event_prob``, ``chars``).
        index: Position of the scenario in its set.
        set_name: Name stored in the scenario.

    Returns:
        JSON-serialisable scenario dict (see module docstring).
    """
    n_slots = cfg.env.n_slots
    max_steps = cfg.env.max_steps
    start_n = int(rng.choice(spec.start_n))
    chars = [[0.0] * 4 for _ in range(n_slots)]
    for i in range(start_n):
        chars[i] = sample_chars(rng, cfg, spec.chars)
    # Resource / invader start positions use the unmodified COPA samplers,
    # driven by a seed drawn from rng (so the geometry is exactly COPA's).
    Scenario = _copa_scenario_class()
    sampler = Scenario.__new__(Scenario)   # only the stateless position helpers are used
    resources = []
    with numpy_global_seed(rng.integers(1, SEED_HIGH)):
        for _ in range(6):
            # Same rule as COPA: resample positions too close (< 0.1) to earlier resources.
            while True:
                pos = sampler.get_new_respawn_position()
                if all(np.hypot(*(pos - np.array(p))) >= 0.1 for p in resources):
                    break
            resources.append([float(x) for x in pos])
        invader = [float(x) for x in sampler.get_new_invader_position()]
    # Composition events and slot assignment.
    events = []
    active = list(range(start_n))
    freed_at = {s: -1 for s in range(start_n, n_slots)}   # never used: -1 (oldest)
    box = cfg.assumptions.join_position_box
    limit = min_lifetime(cfg, spec)
    schedule = [] if limit else _schedule(rng, cfg, spec, start_n, max_steps)
    if limit:
        events = _events_min_lifetime(rng, cfg, spec, start_n, max_steps, n_slots, box, int(limit))
    for step, kind in schedule:
        if kind == 'join':
            free = sorted(freed_at, key=lambda s: (freed_at[s], s))   # least recently freed first
            slot = free[0]
            del freed_at[slot]
            active.append(slot)
            events.append(dict(step=step, kind='join', slot=int(slot),
                               chars=sample_chars(rng, cfg, spec.chars),
                               pos=[float(x) for x in rng.uniform(-box, box, size=2)]))
        else:
            slot = int(rng.choice(sorted(active)))   # leave_choice: uniform
            active.remove(slot)
            freed_at[slot] = step
            events.append(dict(step=step, kind='leave', slot=slot))
    return dict(
        id=int(index), set=set_name, start_n=start_n, chars=chars,
        init_pos=initial_positions(start_n, cfg.inherited_from_copa.agent_start_radius),
        resources=resources, invader=invader, events=events,
        env_seed=int(rng.integers(1, SEED_HIGH)),
        sense_seed=int(rng.integers(1, SEED_HIGH)),
        drop_seed=int(rng.integers(1, SEED_HIGH)),
        channel=dict(p_loss=float(rng.uniform(*cfg.channel.p_loss_range)),
                     delay=int(rng.choice(cfg.channel.delay_values))),
        modeB=dict(p_d=float(rng.uniform(*cfg.assumptions.modeB_p_d_range)),
                   sigma=float(rng.uniform(*cfg.assumptions.modeB_sigma_frac_range) * cfg.assumptions.L_sim),
                   delay=int(rng.choice(cfg.obs.perception_delay_values))),
    )


def generate_set(cfg, name):
    """Generate scenario set ``name`` from its spec and generation seed.

    Scenario ``i`` uses ``default_rng([generation_seed, i])`` so any single
    scenario can be regenerated independently for debugging.
    """
    spec = cfg.scenario_sets[name]
    return [sample_scenario(np.random.default_rng([spec.generation_seed, i]), cfg, spec, i, name)
            for i in range(spec.size)]


def scenario_seeds(scenarios):
    """All integer seeds stored in a list of scenarios (for disjointness checks)."""
    return {s[k] for s in scenarios for k in ('env_seed', 'sense_seed', 'drop_seed')}


def training_seeds(cfg):
    """Every seed that training can use: run seeds and rollout-worker seeds (seed + 1000*rank)."""
    out = set()
    for seed in set(cfg.seeds) | {cfg.seed}:
        out.add(seed)
        for rank in range(cfg.training.n_envs):
            out.add(seed + 1000 * rank)
    return out


def _encode(scenarios):
    """Canonical JSON bytes (sorted keys, no whitespace) of a scenario list."""
    return json.dumps(scenarios, sort_keys=True, separators=(',', ':')).encode()


def save_set(name, scenarios, directory=SCENARIO_DIR, generation_seed=None):
    """Write ``<name>.json`` and record its hash in ``MANIFEST.json``.

    Raises:
        FileExistsError: If the set already exists (sets are never regenerated).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + '.json')
    if path.exists():
        raise FileExistsError(str(path) + ' exists; scenario sets are generated once and never overwritten')
    data = _encode(scenarios)
    path.write_bytes(data)
    manifest_path = directory / MANIFEST
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[name] = dict(sha256=hashlib.sha256(data).hexdigest(), size=len(scenarios),
                          generation_seed=generation_seed, generator_version=GENERATOR_VERSION)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return path


def load_set(name, directory=SCENARIO_DIR):
    """Read scenario set ``name`` and verify its SHA-256 against ``MANIFEST.json``.

    Raises:
        FileNotFoundError: Set or manifest missing (run ``python -m dycon.generate_scenarios``).
        RuntimeError: Hash mismatch (the file was modified after generation).
    """
    directory = Path(directory)
    path = directory / (name + '.json')
    manifest_path = directory / MANIFEST
    if not path.exists() or not manifest_path.exists():
        raise FileNotFoundError('Scenario set {} not found in {}; run python -m dycon.generate_scenarios'.format(name, directory))
    data = path.read_bytes()
    expected = json.loads(manifest_path.read_text())[name]['sha256']
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError('Scenario set {} does not match its MANIFEST hash'.format(name))
    return json.loads(data)
