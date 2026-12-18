"""Configuration of DyCon: load ``dycon/config/dycon.yaml``, apply overrides, log assumptions.

Design rules (from the brief):

* No magic numbers in code: every value used by the method comes from the
  YAML file. Python code reads ``cfg.section.key``.
* Values that the brief does not fix live under ``assumptions:``. They are
  printed (and written to ``assumptions.txt``) at the start of every run so
  that none of them is chosen silently.
* Overrides (YAML file or command line) may only change keys that already
  exist in the default file; unknown keys are rejected as typos.

The configuration object is a :class:`Cfg`, a dictionary with attribute access
(``cfg.consensus.K`` == ``cfg['consensus']['K']``). :func:`derived` computes the
geometric quantities in simulator units from the brief's fractions of L.
"""
import argparse
import copy
import math
import re
from pathlib import Path

import yaml

# Default configuration file shipped with the package.
DEFAULT_PATH = Path(__file__).resolve().parent / 'config' / 'dycon.yaml'

# Methods that the training / evaluation scripts know how to run.
METHODS = ('dycon', 'aqmix', 'aqmix_full', 'copa', 'copa_without_vi')
# Internal COPA method strings (identical to support/common.py METHODS).
COPA_METHODS = {'copa': 'aqmix+coach+vi', 'copa_without_vi': 'aqmix+coach',
                'aqmix': 'aqmix', 'aqmix_full': 'aqmix+full'}


class Cfg(dict):
    """A ``dict`` whose keys can also be read as attributes (recursively).

    Nested dictionaries are converted on construction, so ``cfg.loss.lambda_a``
    works. Writing through attributes is supported as well.
    """
    def __init__(self, data=None):
        """Wrap ``data`` (a mapping), converting nested mappings to :class:`Cfg`."""
        super().__init__()
        for key, value in (data or {}).items():
            self[key] = Cfg(value) if isinstance(value, dict) else value

    def __getattr__(self, name):
        """Attribute read = item read; raises AttributeError for missing keys."""
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        """Attribute write = item write."""
        self[name] = Cfg(value) if isinstance(value, dict) and not isinstance(value, Cfg) else value

    def to_dict(self):
        """Return a plain nested ``dict`` copy (for YAML/JSON dumps)."""
        return {k: (v.to_dict() if isinstance(v, Cfg) else copy.deepcopy(v)) for k, v in self.items()}


def merge(base, supplied, path=''):
    """Overlay ``supplied`` onto ``base``; reject keys that do not exist in ``base``.

    Args:
        base: Default configuration (plain dict).
        supplied: Overrides with the same nesting.
        path: Dotted prefix for error messages.

    Returns:
        New merged dict; inputs are not modified.

    Raises:
        ValueError: Unknown key, or a mapping/non-mapping mismatch.
    """
    if not isinstance(supplied, dict):
        raise ValueError((path or 'config') + ' must be a mapping')
    result = copy.deepcopy(base)
    for key, value in supplied.items():
        full = path + str(key)
        if key not in base:
            raise ValueError('Unknown config key: ' + full)
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(full + ' must be a mapping')
            result[key] = merge(base[key], value, full + '.')
        else:
            result[key] = copy.deepcopy(value)
    return result


LEGACY_CONFLICTS = ('lambda_div', 'lambda_cap', 'lambda_ent', 'div_form', 'div_tau', 'div_temp', 'cap_max_frac',
                    'div_warmup_frac', 'acc_margin', 'coh_reset_on_events', 'agent_id_embed', 'q_read_psi')

INVADER_REPORT_DIM = 4   # --invader-psi: (seen, x, y, age / invader_age_scale) appended to psi


def psi_size(cfg):
    """Size of the psi carried in every message: ``d_psi`` (+ the invader report under ``model.invader_psi``)."""
    return int(cfg.assumptions.d_psi) + (INVADER_REPORT_DIM if cfg.model.get('invader_psi') else 0)


def apply_legacy(cfg):
    """``training.legacy`` (old training, ``--legacy``): every plan-loss / psi-read option off.

    Raises:
        ValueError: A plan option is explicitly switched on (a positive weight, acc margin or id embedding).
    """
    lo = cfg.loss
    for key in ('lambda_div', 'lambda_cap', 'lambda_ent'):
        if lo.get(key) not in (None, 0, 0.0):
            raise ValueError('--legacy (old training) has no plan losses: %s must be 0 or unset (got %s)' % (key, lo.get(key)))
        lo[key] = 0.0
    if float(lo.get('acc_margin', 0.0)) != 0.0:
        raise ValueError('--legacy (old training): acc_margin must be 0 (got %s)' % lo.get('acc_margin'))
    if cfg.model.get('agent_id_embed'):
        raise ValueError('--legacy (old training): --agent-id-embed is not part of it')
    lo.div_gate = 'none'
    lo.coh_reset_on_events = False
    cfg.model.q_read_psi = False


def validate(cfg):
    """Check value ranges that would otherwise fail deep inside training.

    Raises:
        ValueError: Describing the first invalid value.
    """
    if cfg.method not in METHODS:
        raise ValueError('method must be one of ' + ', '.join(METHODS))
    if cfg.training.get('legacy'):
        apply_legacy(cfg)
    if cfg.obs.mode not in ('A', 'B'):
        raise ValueError('obs.mode must be A or B')
    if cfg.model.mixer not in ('aqmix', 'vdn'):
        raise ValueError('model.mixer must be aqmix or vdn')
    rng = cfg.obs.get('fov_range_m')
    if (rng is not None and rng <= 0) or not 0 < cfg.obs.fov_deg <= 360:
        raise ValueError('obs.fov_range_m (--cone-range) must be positive (or null = equal area) and obs.fov_deg in (0, 360]')
    if cfg.assumptions.get('modeB_equal_area_radius_frac', 0.1) <= 0:
        raise ValueError('assumptions.modeB_equal_area_radius_frac must be positive')
    if cfg.obs.get('p_d') is not None and not 0.0 < cfg.obs.p_d <= 1.0:
        raise ValueError('obs.p_d (--p-d) must be in (0, 1]')
    if cfg.obs.get('sigma_m') is not None and cfg.obs.sigma_m < 0:
        raise ValueError('obs.sigma_m (--sigma) must be >= 0')
    if cfg.obs.get('perception_delay') is not None and (int(cfg.obs.perception_delay) != cfg.obs.perception_delay
                                                       or cfg.obs.perception_delay < 0):
        raise ValueError('obs.perception_delay (--perception-delay) must be a non-negative integer')
    if cfg.obs.mode == 'A' and cfg.obs.get('ego'):
        cfg.obs.ego = False            # --ego only acts in mode B; the effective value is recorded as false
    if cfg.obs.get('pose_sigma_m', 0) < 0 or cfg.obs.get('heading_sigma_deg', 0) < 0:
        raise ValueError('--pose-sigma and --heading-sigma must be >= 0')
    if cfg.obs.get('fov_noise_deg', 0):
        raise ValueError('--fov-noise is a documented stub and is not implemented yet (it must be 0)')
    if cfg.obs.mode == 'B' and cfg.method != 'dycon':
        raise ValueError('Observation mode B is implemented for the DyCon encoder only '
                         '(the COPA baselines use the unmodified COPA encoder)')
    if not isinstance(cfg.consensus.K, int) or cfg.consensus.K < 0:
        raise ValueError('consensus.K must be a non-negative integer')
    for key in ('alpha', 'eps'):
        if not 0.0 <= cfg.consensus[key] <= 1.0:
            raise ValueError('consensus.' + key + ' must be in [0, 1]')
    if cfg.model.hidden % cfg.model.n_head:
        raise ValueError('model.hidden must be divisible by model.n_head')
    if cfg.assumptions.T_r_schedule not in ('linear', 'exponential'):
        raise ValueError('assumptions.T_r_schedule must be linear or exponential')
    if cfg.env.r_c_frac <= 0 or cfg.env.rho_o_frac <= 0:
        raise ValueError('r_c_frac and rho_o_frac must be positive')
    lo, hi = cfg.env.n_t_train
    if not 1 <= lo <= hi <= cfg.env.n_slots:
        raise ValueError('env.n_t_train must lie within [1, n_slots]')
    for name, spec in cfg.scenario_sets.items():
        if spec.n_range[1] > cfg.env.n_slots:
            raise ValueError('scenario set ' + name + ' needs more than n_slots agents')
    if cfg.training.batch_size > cfg.training.buffer_size:
        raise ValueError('batch_size must not exceed buffer_size')
    for name, view in cfg.dashboard.views.items():
        if view.n_range[1] > view.n_slots or max(view.start_n) > view.n_slots:
            raise ValueError('dashboard view ' + name + ' needs more agents than its n_slots')
    if cfg.loss.use_target and cfg.loss.target_window != cfg.loss.mi_window:
        raise ValueError('loss.target_window must equal loss.mi_window (the label uses the replay window)')
    if not -1.0 <= cfg.readout.cos_min < 1.0:
        raise ValueError('readout.cos_min must be in [-1, 1)')
    from dycon.env.scenario import event_interval
    for name, spec in cfg.scenario_sets.items():
        lo, hi = event_interval(cfg, spec)
        if not 1 <= lo <= hi:
            raise ValueError('scenario set %s: event interval must satisfy 1 <= lo <= hi' % name)
    if cfg.env.get('min_lifetime') is not None and cfg.env.min_lifetime < 1:
        raise ValueError('env.min_lifetime must be null or >= 1')
    if not derived_window(cfg) <= cfg.assumptions.length_T0 <= cfg.assumptions.length_Tmax:
        raise ValueError('assumptions.length_T0 / length_Tmax must satisfy replay window <= T0 <= Tmax')
    if cfg.reconnect.mode not in RECONNECT_MODES:
        raise ValueError('reconnect.mode must be one of ' + ', '.join(RECONNECT_MODES))
    if cfg.assumptions.reconnect_rally_point != 'home':
        raise ValueError('assumptions.reconnect_rally_point: only "home" is implemented')
    if cfg.assumptions.role_balance_lambda < 0:
        raise ValueError('assumptions.role_balance_lambda must be >= 0')
    lo = cfg.loss
    for key in ('acc_margin', 'lambda_div', 'lambda_cap', 'lambda_ent'):
        if lo.get(key) is not None and lo.get(key) < 0:
            raise ValueError('loss.%s must be >= 0 (or null = calibrated default for lambda_div / lambda_cap / lambda_ent)' % key)
    for key in LOSS_WEIGHT_KEYS:
        for mode in ('A', 'B'):
            if cfg.assumptions.get('%s_%s' % (key, mode), 0.0) < 0:
                raise ValueError('assumptions.%s_%s must be >= 0' % (key, mode))
    if lo.get('div_form', 'sharp') not in DIV_FORMS:
        raise ValueError('loss.div_form (--div-form) must be one of ' + ', '.join(DIV_FORMS))
    if lo.get('div_temp') is not None and lo.div_temp <= 0:
        raise ValueError('loss.div_temp (--div-temp) must be > 0 (or null = T_r)')
    if lo.get('div_tau') is not None and not 0.0 <= lo.div_tau <= 1.0:
        raise ValueError('loss.div_tau (--div-tau) must be in [0, 1] (or null = 0 sharp / 1/m hinge)')
    if not 0.0 < lo.get('cap_max_frac', 0.5) <= 1.0:
        raise ValueError('loss.cap_max_frac (--cap-max-frac) must be in (0, 1]')
    if lo.get('div_gate', 'invader') not in DIV_GATES:
        raise ValueError('loss.div_gate (--div-gate) must be one of ' + ', '.join(DIV_GATES))
    if not 0.0 <= lo.get('div_warmup_frac', 0.0) <= 1.0:
        raise ValueError('loss.div_warmup_frac (--div-warmup-frac) must be in [0, 1]')
    tr = cfg.training
    if tr.checkpoint_every <= 0:
        raise ValueError('training.checkpoint_every (--checkpoint-every) must be positive')
    if tr.get('freeze_schedules_at') is not None and tr.freeze_schedules_at <= 0:
        raise ValueError('training.freeze_schedules_at (--freeze-schedules-at) must be positive (or null)')
    if tr.get('eval_every') is not None and tr.eval_every <= 0:
        raise ValueError('training.eval_every (--eval-every) must be positive (or null)')
    if cfg.assumptions.get('periodic_eval_n', 200) < 1:
        raise ValueError('assumptions.periodic_eval_n (--eval-n) must be >= 1')
    if cfg.model.get('agent_id_embed'):
        slots = max([cfg.env.n_slots] + [v.n_slots for v in cfg.dashboard.views.values()])
        if slots > cfg.assumptions.agent_id_slots:
            raise ValueError('--agent-id-embed: assumptions.agent_id_slots (%d) must be >= the largest n_slots (%d)'
                             % (cfg.assumptions.agent_id_slots, slots))
    if cfg.model.get('q_read_psi') and int(cfg.assumptions.get('q_read_dim', 32)) % int(cfg.model.n_head):
        raise ValueError('--q-read-psi: assumptions.q_read_dim (%s) must be a multiple of model.n_head (%s)'
                         % (cfg.assumptions.get('q_read_dim'), cfg.model.n_head))
    if cfg.model.get('invader_psi'):
        if cfg.obs.mode == 'B' and not cfg.obs.get('ego', False):
            raise ValueError('--invader-psi in observation mode B needs a common frame to share the invader position: add --ego')
        if float(cfg.assumptions.get('invader_age_scale', 10)) <= 0:
            raise ValueError('assumptions.invader_age_scale must be > 0')
    if cfg.tag is not None:
        check_tag(cfg.tag)
    return cfg


RECONNECT_MODES = ('off', 'obs', 'shaping', 'rule')
DIV_GATES = ('none', 'invader')
DIV_FORMS = ('sharp', 'hinge')
LOSS_WEIGHT_KEYS = ('lambda_div', 'lambda_cap', 'lambda_ent')
# Loss options that act on the DyCon plan only (ignored, with a notice, by the COPA baselines).
DYCON_ONLY_LOSS = ('acc_margin', 'div_form', 'lambda_div', 'div_tau', 'div_temp', 'lambda_cap', 'lambda_ent', 'cap_max_frac',
                   'div_gate', 'div_warmup_frac', 'coh_reset_on_events', 'no_coh_reset_on_events')


def equal_area_range_m(cfg, fov_deg):
    """Cone length (m) whose sector of aperture ``fov_deg`` has the area of the reference disc.

    Reference disc: radius ``assumptions.modeB_equal_area_radius_frac * L`` (COPA's rho_o = 0.1 L, 0.65 m,
    A = 1.327 m^2); sector area = theta r^2 / 2, so r = sqrt(2 A / theta).
    """
    radius = float(cfg.assumptions.get('modeB_equal_area_radius_frac', 0.1)) * cfg.env.L_metres
    return math.sqrt(2.0 * math.pi * radius ** 2 / math.radians(float(fov_deg)))


def cone_range_m(cfg):
    """Mode-B cone length in metres: ``obs.fov_range_m`` if given, else the equal-area length."""
    value = cfg.obs.get('fov_range_m')
    return float(value) if value is not None else equal_area_range_m(cfg, cfg.obs.fov_deg)


def sensing_label(data):
    """Short ASCII description of what the agents sense, from a config (``Cfg`` or a plain saved dict).

    ``A rho=0.25L (1.63 m)``, ``A rho=inf (no masking)``, ``B 120deg x 1.13 m``, ``B+ego 90deg x 1.30 m (equal area)``.
    Keys missing from an old saved config take the values those runs were trained with
    (see :func:`load_run_config`).
    """
    data = data or {}
    env, obs = data.get('env') or {}, data.get('obs') or {}
    L_m = float(env.get('L_metres', 6.5))
    if obs.get('mode', 'A') != 'B':
        rho = float(env.get('rho_o_frac', 0.1))
        if math.isinf(rho):
            return 'A rho=inf (no masking)'
        return 'A rho=%gL (%.2f m)' % (rho, rho * L_m)
    fov = float(obs.get('fov_deg', 120))
    if 'fov_range_m' not in obs:                     # mode-B run saved before the cone length existed
        rng, note = float(env.get('rho_o_frac', 0.1)) * L_m, ''
    elif obs.get('fov_range_m') is None:
        frac = float((data.get('assumptions') or {}).get('modeB_equal_area_radius_frac', 0.1))
        radius = frac * L_m
        rng, note = math.sqrt(2.0 * math.pi * radius ** 2 / math.radians(fov)), ' (equal area)'
    else:
        rng, note = float(obs['fov_range_m']), ''
    return 'B%s %gdeg x %.2f m%s' % ('+ego' if obs.get('ego') else '', fov, rng, note)


def schedule_horizon(cfg):
    """Environment step at which epsilon and T_r reach their final values (the L_div / L_cap warm-up uses
    ``training.total_steps``, see :func:`warmup_factor`).

    ``training.freeze_schedules_at`` if set (they stay frozen afterwards), else ``training.total_steps``.
    """
    return int(cfg.training.get('freeze_schedules_at') or cfg.training.total_steps)


def schedule_iters(cfg, n_envs):
    """Number of whole training iterations (``max_steps x n_envs`` env steps) inside the schedule horizon."""
    return max(1, schedule_horizon(cfg) // cfg.env.max_steps // n_envs)


def epsilon_at(cfg, it, n_envs, step=None):
    """Epsilon of iteration ``it`` (COPA's exponential schedule 1.0 -> eps_end, clamped).

    ``exp(-it * delta)`` with ``delta = -log(eps_end) / iters(horizon)``; with the length curriculum the
    progress is ``step / horizon`` instead of ``it / iters``. Constant ``eps_end`` after the horizon.
    """
    import numpy as np
    tr = cfg.training
    n = schedule_iters(cfg, n_envs)
    delta = -np.log(tr.eps_end) / n
    decay = it * delta if step is None else (step / schedule_horizon(cfg)) * n * delta
    return min(tr.eps_start, max(tr.eps_end, float(np.exp(-decay))))


def warmup_factor(cfg, step):
    """Linear warm-up of lambda_div / lambda_cap / lambda_ent: 0 -> 1 over ``loss.div_warmup_frac`` of ``training.total_steps``.

    Over the TOTAL steps (user, 2026-11-21), so the ramp scales with the run length; ``--freeze-schedules-at``
    does not shorten it (epsilon and T_r still follow the freeze).
    """
    frac = float(cfg.loss.get('div_warmup_frac', 0.0))
    if frac <= 0:
        return 1.0
    return min(1.0, max(0.0, float(step) / (frac * float(cfg.training.total_steps))))


def weight_label(cfg, key, value):
    """Report text of a loss weight: ``0.82 (auto, mode A)`` for a calibrated default, else the value."""
    if cfg.loss.get(key) is None:
        return '%g (auto, mode %s)' % (value, 'B' if cfg.obs.mode == 'B' else 'A')
    return '%g' % value


def loss_weights(cfg):
    """``(lambda_div, lambda_cap, lambda_ent)`` of a run, before the warm-up.

    The explicit ``loss.<key>`` when set (0 = off); null = the calibrated value of the run's observation
    mode, ``assumptions.<key>_A`` / ``_B`` (mode B with or without ego uses the B values).
    """
    mode = 'B' if cfg.obs.mode == 'B' else 'A'
    out = []
    for key in LOSS_WEIGHT_KEYS:
        value = cfg.loss.get(key, 0.0)
        out.append(float(cfg.assumptions.get('%s_%s' % (key, mode), 0.0)) if value is None else float(value))
    return tuple(out)


def div_tau(cfg):
    """tau of L_div: ``loss.div_tau`` if set, else 0 for the sharp form and 1/m for the hinge form (v1)."""
    tau = cfg.loss.get('div_tau')
    if tau is not None:
        return float(tau)
    return 0.0 if cfg.loss.get('div_form', 'sharp') == 'sharp' else 1.0 / cfg.model.n_roles


def episode_length(cfg, step, total=None):
    """Episode-length schedule ``T(step) = clip(T0 + (Tmax - T0) * step / total, T0, Tmax)``.

    ``T0`` / ``Tmax`` = ``assumptions.length_T0`` / ``length_Tmax``; ``total`` defaults to
    ``training.total_steps``. Used by the dashboard GIFs and, with ``length_curriculum``,
    by training episodes. Never used for Val selection or reported tests (fixed 145 steps).
    """
    T0, Tmax = int(cfg.assumptions.length_T0), int(cfg.assumptions.length_Tmax)
    total = max(1, int(total if total is not None else cfg.training.total_steps))
    return int(min(Tmax, max(T0, round(T0 + (Tmax - T0) * float(step) / total))))


def derived_window(cfg):
    """Replay window length (``loss.mi_window + 1``): the shortest episode training can use."""
    return int(cfg.loss.mi_window) + 1


def load_run_config(path):
    """Configuration saved with a run or checkpoint (``effective_config.yaml``), merged over the defaults.

    Keys added after the run was written get their default values, EXCEPT the
    reconnection behaviour: a run saved before ``reconnect`` existed was trained
    without it, so it is loaded with ``reconnect.mode = off`` (its policy is
    replayed exactly as it was trained). Likewise runs saved before the team
    role balance / fast math / the Q-head psi read (``model.q_read_psi``, default on
    since 2026-11-21) existed are described with them off.
    """
    saved = yaml.safe_load(Path(path).read_text()) or {}
    cfg = load(path)
    if 'reconnect' not in saved:
        cfg.reconnect.mode = 'off'
    if 'use_balance' not in (saved.get('loss') or {}):
        cfg.loss.use_balance = False
    if 'fast' not in saved:
        cfg.fast = False
    if 'q_read_psi' not in (saved.get('model') or {}):
        cfg.model.q_read_psi = False                 # no reader weights in the checkpoint
    if 'invader_psi' not in (saved.get('model') or {}):
        cfg.model.invader_psi = False                # trained before --invader-psi existed (2026-11-23)
    # Mode-B runs saved before the cone length / heading threshold existed sensed up to rho_o and
    # updated the heading at any non-zero speed: describe them as they were trained.
    saved_obs = saved.get('obs') or {}
    if 'fov_range_m' not in saved_obs:
        cfg.obs.fov_range_m = cfg.env.rho_o_frac * cfg.env.L_metres
    if 'modeB_heading_min_speed' not in (saved.get('assumptions') or {}):
        cfg.assumptions.modeB_heading_min_speed = 0.0
    if 'ego' not in saved_obs:
        cfg.obs.ego = False
    return validate(cfg)


TAG_PATTERN = re.compile(r'\+?[A-Za-z0-9][A-Za-z0-9_.-]*')   # optional leading "+": confirmed runs (user, 2026-12-02)


def check_tag(tag):
    """A tag names the run folder ``<results root>/<TAG>``: letters, digits, ``_ . -``, optionally one leading ``+``
    (user 2026-12-02: "+" marks a confirmed run, e.g. ``+v4A_std``, instead of a test run ``tr_...``)."""
    if not isinstance(tag, str) or not TAG_PATTERN.fullmatch(tag):
        raise ValueError('--tag is required and may only contain letters, digits, "_", "." and "-", optionally after one '
                         'leading "+" (got %r)' % (tag,))
    return tag


def results_dir(tag):
    """``<results root>/<TAG>`` (:func:`dycon.paths.results_root`): everything of one launch is stored there."""
    from dycon.paths import results_root
    return results_root('dycon') / check_tag(tag)


def load(path=None, overrides=None):
    """Load the default YAML, then an optional user YAML, then ``overrides``.

    Args:
        path: Optional user YAML whose keys override the defaults.
        overrides: Optional nested dict applied last (e.g. from the CLI).

    Returns:
        A validated :class:`Cfg`.
    """
    data = yaml.safe_load(DEFAULT_PATH.read_text())
    if path is not None and Path(path).resolve() != DEFAULT_PATH:
        data = merge(data, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        data = merge(data, overrides)
    return validate(Cfg(data))


def derived(cfg):
    """Geometric and bookkeeping quantities computed from the configuration.

    Returns:
        :class:`Cfg` with
        ``L`` (arena side, sim units), ``metres_per_unit``,
        ``rho_o`` and ``r_c`` (sim units), ``fov_rad``, ``fov_range`` (mode-B cone length, sim units),
        ``d_c`` (characteristics size: 3 efficiencies + speed),
        ``window`` (replay window length = mi_window + 1).
    """
    L = float(cfg.assumptions.L_sim)
    return Cfg(dict(
        L=L,
        metres_per_unit=cfg.env.L_metres / L,
        rho_o=cfg.env.rho_o_frac * L,
        r_c=cfg.env.r_c_frac * L,
        fov_rad=math.radians(cfg.obs.fov_deg),
        fov_range=cone_range_m(cfg) / cfg.env.L_metres * L,       # mode-B cone length (sim units)
        d_c=4,   # [c_r, c_g, c_b, speed]: layout of the COPA attribute vector
        window=cfg.loss.mi_window + 1,
    ))


def anneal_T_r(cfg, step, total_steps=None):
    """Role temperature at environment step ``step`` (brief: 1.0 -> 0.3 during training).

    Args:
        cfg: Configuration.
        step: Environment steps so far.
        total_steps: Length of the schedule (defaults to training.total_steps).

    Returns:
        T_r as a float; ``T_r_end`` once the schedule is over (at :func:`schedule_horizon` by default).
    """
    total = float(total_steps or schedule_horizon(cfg))
    frac = min(max(step / total, 0.0), 1.0)
    a, b = cfg.consensus.T_r_start, cfg.consensus.T_r_end
    if cfg.assumptions.T_r_schedule == 'linear':
        return a + (b - a) * frac
    # Exponential: geometric interpolation between start and end.
    return a * (b / a) ** frac


def assumption_report(cfg):
    """Human-readable block listing every flagged assumption and inherited value."""
    lines = ['=' * 78, 'DyCon ASSUMPTIONS (not fixed by the brief; tune on Val only)', '-' * 78]
    raw = yaml.safe_load(DEFAULT_PATH.read_text())
    # Pull the one-line comments from the YAML text so the report explains each value.
    comments = {}
    in_block = False
    for line in DEFAULT_PATH.read_text().splitlines():
        if line.startswith('assumptions:'):
            in_block = True
            continue
        if in_block and line.startswith('  ') and ':' in line:
            key = line.strip().split(':', 1)[0]
            comments[key] = line.split('#', 1)[1].strip() if '#' in line else ''
    lines.append('  {:<24} = {!s:<24} # {}'.format('reconnect.mode', cfg.reconnect.mode,
                                                  'reconnection of isolated agents (off = brief DyCon)'))
    lines.append('  {:<24} = {!s:<24} # {}'.format('loss.use_balance', cfg.loss.use_balance,
                                                  'team role balance L_bal (user request; off = brief DyCon)'))
    lines.append('  {:<24} = {!s:<24} # {}'.format('fast', cfg.fast,
                                                  'TF32 + torch.compile (not bit-identical to fast = False)'))
    geo0 = derived(cfg)
    lines.append('  {:<24} = {!s:<24} # {}'.format('obs.mode', cfg.obs.mode,
                                                  'A = radius rho_o (nominal); B = onboard cone (--obs-mode B)'))
    lines.append('  {:<24} = {!s:<24} # {}'.format('SENSING', sensing_label(cfg), 'what each agent senses (all methods)'))
    if cfg.obs.mode == 'A':
        rho = cfg.env.rho_o_frac
        lines.append('  {:<24} = {!s:<24} # {}'.format(
            'env.rho_o_frac', rho, 'no masking: every entity visible (--obs-radius inf)' if math.isinf(rho) else
            'observation radius %.3f sim units = %.2f m (--obs-radius)' % (geo0.rho_o, geo0.rho_o * geo0.metres_per_unit)))
    if cfg.obs.mode == 'B':
        o = cfg.obs
        lines.append('  {:<24} = {!s:<24} # {}'.format('obs.fov_deg', o.fov_deg, 'mode-B cone aperture'))
        frac = cfg.assumptions.modeB_equal_area_radius_frac
        how = ('equal area %.3f m^2 with the %g L disc' % (math.pi * (frac * cfg.env.L_metres) ** 2, frac)
               if o.get('fov_range_m') is None else 'explicit (--cone-range)')
        lines.append('  {:<24} = {!s:<24} # {}'.format('obs.fov_range_m', '%.3f' % cone_range_m(cfg),
                                                      'mode-B cone length = %.3f sim units; %s' % (geo0.fov_range, how)))
        lines.append('  {:<24} = {!s:<24} # {}'.format('mode-B noise', 'ALWAYS ON',
                                                      'p_d, sigma, perception delay per episode (scenario draws)'))
        for key, flag in (('p_d', '--p-d'), ('sigma_m', '--sigma'), ('perception_delay', '--perception-delay')):
            value = o.get(key)
            lines.append('  {:<24} = {!s:<24} # {}'.format('obs.' + key, 'per-episode draw' if value is None else value,
                                                          'fixed value instead of the draw (%s)' % flag))
        lines.append('  {:<24} = {!s:<24} # {}'.format('obs.fov_noise_deg', o.get('fov_noise_deg', 0),
                                                      'stub (--fov-noise), not implemented'))
        lines.append('  {:<24} = {!s:<24} # {}'.format('obs.ego', o.get('ego', False),
                                                      'global-frame features (--ego); assumes a pose known in a common frame'))
        if o.get('ego'):
            lines.append('  {:<24} = {!s:<24} # {}'.format('obs.pose_sigma_m', o.get('pose_sigma_m', 0),
                                                          'stub: pose position noise (conversion only)'))
            lines.append('  {:<24} = {!s:<24} # {}'.format('obs.heading_sigma_deg', o.get('heading_sigma_deg', 0),
                                                          'stub: pose heading noise (conversion only)'))
    lo, tr = cfg.loss, cfg.training
    lam_div, lam_cap, lam_ent = loss_weights(cfg)
    for key, value, note in (
            ('loss.acc_margin', lo.get('acc_margin', 0.0), 'L_acc margin delta (0 = brief L_acc)'),
            ('loss.div_form', lo.get('div_form', 'sharp'), 'sharp = L_div / L_cap on straight-through one-hot rows; hinge = v1'),
            ('loss.lambda_div', weight_label(cfg, 'lambda_div', lam_div), 'role complementarity L_div (0 = off); tau = %g'
             % div_tau(cfg)),
            ('loss.div_temp', lo.get('div_temp'), 'sharp backward: softmax(L / div_temp) (None = P, i.e. T_r)'),
            ('loss.lambda_cap', weight_label(cfg, 'lambda_cap', lam_cap), 'role capacity L_cap (0 = off); max share %s of the copy'
             % lo.get('cap_max_frac', 0.5)),
            ('loss.lambda_ent', weight_label(cfg, 'lambda_ent', lam_ent), 'plan row entropy L_ent (0 = off)'),
            ('loss.div_gate', lo.get('div_gate', 'invader'), 'invader = L_div / L_cap / L_ent only while the invader is active'),
            ('loss.div_warmup_frac', lo.get('div_warmup_frac', 0.0), 'warm-up of lambda_div / lambda_cap / lambda_ent: ends at step %d'
             % int(float(lo.get('div_warmup_frac', 0.0)) * tr.total_steps)),
            ('loss.coh_reset_on_events', lo.get('coh_reset_on_events', False), 'L_coh off at pick-up / delivery'),
            ('model.agent_id_embed', cfg.model.get('agent_id_embed', False), 'slot-id embedding in the proposal head'),
            ('model.q_read_psi', cfg.model.get('q_read_psi', False), 'Q-head reads the psi received this step'),
            ('model.invader_psi', cfg.model.get('invader_psi', False), 'invader report (seen, position, age) in psi, read by the Q-head'),
            ('training.total_steps', tr.total_steps, 'environment steps'),
            ('training.freeze_schedules_at', tr.get('freeze_schedules_at'),
             'schedules end at %d steps' % schedule_horizon(cfg)),
            ('training.checkpoint_every', tr.checkpoint_every, 'checkpoint + Val every N steps'),
            ('training.eval_every', tr.get('eval_every'), 'periodic evaluation (%s first %d) every N steps'
             % (cfg.assumptions.get('periodic_eval_set', 'S5'), cfg.assumptions.get('periodic_eval_n', 200))),
            ('training.train_only', bool(tr.get('train_only', False)),
             'no Val process / live snapshots / GIFs (no best_val)'),
            ('training.legacy', bool(tr.get('legacy', False)),
             'old training: no plan losses / ratios / role statistics / psi read / coherence reset')):
        lines.append('  {:<24} = {!s:<24} # {}'.format(key, value, note))
    for key, value in cfg.assumptions.items():
        changed = '' if raw['assumptions'].get(key) == value else '   [OVERRIDDEN]'
        lines.append('  {:<24} = {!s:<24} # {}{}'.format(key, value, comments.get(key, ''), changed))
    lines.append('-' * 78)
    lines.append('Inherited unchanged from COPA:')
    for key, value in cfg.inherited_from_copa.items():
        lines.append('  {:<24} = {}'.format(key, value))
    geo = derived(cfg)
    lines.append('-' * 78)
    lines.append('Derived geometry: L = {:.3f} sim units = {} m ({:.3f} m/unit); rho_o = {:.3f}; r_c = {:.3f} ({:.2f} m)'.format(
        geo.L, cfg.env.L_metres, geo.metres_per_unit, geo.rho_o, geo.r_c, geo.r_c * geo.metres_per_unit))
    lines.append('=' * 78)
    return '\n'.join(lines)


def add_cli(parser):
    """Register the command-line flags shared by train / evaluate / grid search.

    Every flag maps onto one configuration key (see :func:`cli_overrides`).
    """
    parser.add_argument('--config', type=Path, default=None, help='User YAML overriding dycon/config/dycon.yaml')
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--K', type=int, help='consensus rounds per step (0 = no rounds)')
    parser.add_argument('--r_c', type=float, help='communication radius as a FRACTION of L (nominal 0.4)')
    parser.add_argument('--obs-mode', '--obs_mode', dest='obs_mode', choices=['A', 'B'],
                        help='A = omnidirectional radius (default, unchanged); B = 120 deg / 1.13 m cone, egocentric')
    parser.add_argument('--p-d', '--p_d', dest='p_d', type=float,
                        help='mode B: fixed detection probability (default: per-episode draw of the scenario)')
    parser.add_argument('--sigma', type=float, help='mode B: fixed position-noise std in metres (default: per-episode draw)')
    parser.add_argument('--perception-delay', '--perception_delay', dest='perception_delay', type=int,
                        help='mode B: fixed perception delay in steps (default: per-episode draw)')
    parser.add_argument('--ego', action='store_true', default=None,
                        help='mode B: express perceived positions in the common global frame (own pose); no effect in A')
    parser.add_argument('--fov-deg', '--fov_deg', dest='fov_deg', type=float, help='mode B: cone aperture (default 120)')
    parser.add_argument('--fov-range-m', '--fov_range_m', '--cone-range', '--cone_range', dest='fov_range_m', type=float,
                        help='mode B: cone length in metres (default: equal area with the 0.1 L disc, 1.126 m at 120 deg)')
    parser.add_argument('--obs-radius', '--obs_radius', dest='obs_radius', type=float,
                        help='mode A: observation radius as a FRACTION of L (default 0.1 = 0.65 m; inf = no masking); all methods')
    parser.add_argument('--pose-sigma', '--pose_sigma', dest='pose_sigma', type=float,
                        help='--ego: position noise std (m) of the pose used in the conversion only (stub, default 0)')
    parser.add_argument('--heading-sigma', '--heading_sigma', dest='heading_sigma', type=float,
                        help='--ego: heading noise std (deg) of the pose used in the conversion only (stub, default 0)')
    parser.add_argument('--fov-noise', '--fov_noise', dest='fov_noise', type=float,
                        help='mode B: heading / aperture noise in degrees - documented stub, not implemented (only 0)')
    parser.add_argument('--lambda_a', type=float)
    parser.add_argument('--lambda_m', type=float)
    parser.add_argument('--lambda_c', type=float)
    parser.add_argument('--no_acc', action='store_true', help='switch off L_acc')
    parser.add_argument('--no_mi', action='store_true', help='switch off L_MI')
    parser.add_argument('--no_coh', action='store_true', help='switch off L_coh')
    parser.add_argument('--no_target', action='store_true', help='switch off the diagnostic target head loss')
    parser.add_argument('--no_role_balance', action='store_true', help='switch off the team role balance L_bal')
    parser.add_argument('--no_fast', action='store_true', help='switch off fast math (TF32, torch.compile): bit-exact runs')
    parser.add_argument('--length_curriculum', action='store_true',
                        help='training episodes grow T0 -> Tmax (Val / tests stay 145 steps)')
    parser.add_argument('--strategy_matrix', action='store_true',
                        help='record the strategy matrix (plan copies on a fixed val35 scenario) at every checkpoint')
    parser.add_argument('--reconnect', choices=['off', 'obs', 'shaping', 'rule'],
                        help='isolated-agent reconnection (default from config: rule); off = nominal brief DyCon')
    parser.add_argument('--total_steps', '--total-steps', dest='total_steps', type=int)
    parser.add_argument('--checkpoint-every', '--checkpoint_every', dest='checkpoint_every', type=int,
                        help='checkpoint + Val every N steps (default 100000)')
    parser.add_argument('--freeze-schedules-at', '--freeze_schedules_at', dest='freeze_schedules_at', type=int,
                        help='epsilon, T_r and the loss warm-up reach their final values at this step and stay frozen')
    parser.add_argument('--eval-every', '--eval_every', dest='eval_every', type=int,
                        help='periodic evaluation every N steps (final_eval procedure on the first 200 S5 scenarios)')
    parser.add_argument('--legacy', action='store_true',
                        help='the old DyCon training (scripts/dycon_train_old.sh): no plan losses, gradient ratios, role '
                             'statistics, psi read or coherence reset; not even computed')
    parser.add_argument('--train-only', '--train_only', dest='train_only', action='store_true',
                        help='speed: no Val process, no live snapshots, no dashboard GIFs (checkpoints kept, no best_val)')
    parser.add_argument('--eval-n', '--eval_n', dest='eval_n', type=int,
                        help='scenarios of the periodic evaluation (default 200; smaller only for smoke tests)')
    parser.add_argument('--acc-margin', '--acc_margin', dest='acc_margin', type=float,
                        help='L_acc margin delta: mean max(0, JS - delta) (default 0 = brief L_acc)')
    parser.add_argument('--div-form', '--div_form', dest='div_form', choices=list(DIV_FORMS),
                        help='sharp (default) = L_div / L_cap on straight-through one-hot plan rows; hinge = v1 (soft rows)')
    parser.add_argument('--lambda-div', '--lambda_div', dest='lambda_div', type=float,
                        help='weight of the role-complementarity loss L_div (default 0 = off since 2026-11-25, v2; '
                             'calibrated values: assumptions.lambda_div_A / _B, e.g. 0.087 in mode A)')
    parser.add_argument('--div-tau', '--div_tau', dest='div_tau', type=float,
                        help='tau of L_div (default 0 for sharp, 1/m for hinge)')
    parser.add_argument('--div-temp', '--div_temp', dest='div_temp', type=float,
                        help='sharp form: backward pass through softmax(L / div_temp) instead of softmax(L / T_r) (default: T_r)')
    parser.add_argument('--lambda-cap', '--lambda_cap', dest='lambda_cap', type=float,
                        help='weight of the role-capacity loss L_cap (default 0 = off since 2026-11-25, v2; '
                             'calibrated values: assumptions.lambda_cap_A / _B, e.g. 0.024 in mode A)')
    parser.add_argument('--lambda-ent', '--lambda_ent', dest='lambda_ent', type=float,
                        help='weight of the plan row-entropy penalty L_ent (default 0 = off)')
    parser.add_argument('--cap-max-frac', '--cap_max_frac', dest='cap_max_frac', type=float,
                        help='L_cap: at most ceil(frac * n) agents per latent role (default 0.5)')
    parser.add_argument('--div-gate', '--div_gate', dest='div_gate', choices=list(DIV_GATES),
                        help='invader (default) = L_div / L_cap only while the invader is active; none = every step')
    parser.add_argument('--div-warmup-frac', '--div_warmup_frac', dest='div_warmup_frac', type=float,
                        help='lambda_div / lambda_cap / lambda_ent warm-up over this fraction of the total steps (default 0.25)')
    coh = parser.add_mutually_exclusive_group()
    coh.add_argument('--coh-reset-on-events', '--coh_reset_on_events', dest='coh_reset_on_events',
                     action='store_true', help='L_coh off for an agent at the step it picks up or delivers (default on)')
    coh.add_argument('--no-coh-reset-on-events', '--no_coh_reset_on_events', dest='no_coh_reset_on_events',
                     action='store_true', help='switch the coherence reset at pick-up / delivery off')
    parser.add_argument('--agent-id-embed', '--agent_id_embed', dest='agent_id_embed', action='store_true',
                        help='add a learned slot-id embedding to the proposal head (g_theta, f_loc)')
    qr = parser.add_mutually_exclusive_group()
    qr.add_argument('--q-read-psi', '--q_read_psi', dest='q_read_psi', action='store_true',
                    help='the Q-head also reads the (c, psi) received from teammates this step (attention; nothing new '
                         'sent). Default on')
    qr.add_argument('--no-q-read-psi', '--no_q_read_psi', dest='no_q_read_psi', action='store_true',
                    help='switch the Q-head psi read off (the brief Q-head MLP([h; z; c]) exactly)')
    ip = parser.add_mutually_exclusive_group()
    ip.add_argument('--invader-psi', '--invader_psi', dest='invader_psi', action='store_true',
                    help='psi also carries an invader report (seen, position, age): the own sighting, else the freshest one '
                         'received this step (relayed round by round); the Q-head reads it. Mode B needs --ego. Default off '
                         '(on in scripts/dycon_train_OPM.sh)')
    ip.add_argument('--no-invader-psi', '--no_invader_psi', dest='no_invader_psi', action='store_true',
                    help='switch the invader report in psi off')
    parser.add_argument('--n_envs', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--tag', type=str, help='REQUIRED for training: results go to <results root>/<TAG>/ (results/<date>_dycon/data or $DYCON_RESULTS_ROOT)')
    return parser


def cli_overrides(args):
    """Translate parsed CLI arguments into a nested override dict for :func:`load`."""
    o = {}
    def put(section, key, value):
        """Store ``value`` under ``section.key`` (or top-level ``key`` if section is None)."""
        if value is None:
            return
        if section is None:
            o[key] = value
        else:
            o.setdefault(section, {})[key] = value
    put(None, 'method', args.method)
    put(None, 'seed', args.seed)
    put(None, 'device', args.device)
    put(None, 'tag', args.tag)
    put('consensus', 'K', args.K)
    put('env', 'r_c_frac', args.r_c)
    put('obs', 'mode', args.obs_mode)
    put('obs', 'p_d', getattr(args, 'p_d', None))
    put('obs', 'sigma_m', getattr(args, 'sigma', None))
    put('obs', 'perception_delay', getattr(args, 'perception_delay', None))
    put('obs', 'fov_noise_deg', getattr(args, 'fov_noise', None))
    put('obs', 'ego', getattr(args, 'ego', None))
    put('obs', 'fov_deg', getattr(args, 'fov_deg', None))
    put('obs', 'fov_range_m', getattr(args, 'fov_range_m', None))
    put('obs', 'pose_sigma_m', getattr(args, 'pose_sigma', None))
    put('obs', 'heading_sigma_deg', getattr(args, 'heading_sigma', None))
    put('loss', 'lambda_a', args.lambda_a)
    put('loss', 'lambda_m', args.lambda_m)
    put('loss', 'lambda_c', args.lambda_c)
    put('training', 'total_steps', args.total_steps)
    put('env', 'rho_o_frac', getattr(args, 'obs_radius', None))
    put('training', 'checkpoint_every', getattr(args, 'checkpoint_every', None))
    put('training', 'freeze_schedules_at', getattr(args, 'freeze_schedules_at', None))
    put('training', 'eval_every', getattr(args, 'eval_every', None))
    put('assumptions', 'periodic_eval_n', getattr(args, 'eval_n', None))
    for key in ('acc_margin', 'div_form', 'lambda_div', 'div_tau', 'div_temp', 'lambda_cap', 'lambda_ent', 'cap_max_frac',
                'div_gate', 'div_warmup_frac'):
        put('loss', key, getattr(args, key, None))
    if getattr(args, 'train_only', False):
        put('training', 'train_only', True)
    if getattr(args, 'legacy', False):
        put('training', 'legacy', True)
    if getattr(args, 'coh_reset_on_events', False):
        put('loss', 'coh_reset_on_events', True)
    if getattr(args, 'no_coh_reset_on_events', False):
        put('loss', 'coh_reset_on_events', False)
    if getattr(args, 'agent_id_embed', False):
        put('model', 'agent_id_embed', True)
    if getattr(args, 'q_read_psi', False):
        put('model', 'q_read_psi', True)
    if getattr(args, 'no_q_read_psi', False):
        put('model', 'q_read_psi', False)
    if getattr(args, 'invader_psi', False):
        put('model', 'invader_psi', True)
    if getattr(args, 'no_invader_psi', False):
        put('model', 'invader_psi', False)
    put('training', 'n_envs', args.n_envs)
    if getattr(args, 'no_acc', False):
        put('loss', 'use_acc', False)
    if getattr(args, 'no_mi', False):
        put('loss', 'use_mi', False)
    if getattr(args, 'no_coh', False):
        put('loss', 'use_coh', False)
    if getattr(args, 'no_target', False):
        put('loss', 'use_target', False)
    if getattr(args, 'no_role_balance', False):
        put('loss', 'use_balance', False)
    if getattr(args, 'no_fast', False):
        put(None, 'fast', False)
    put('reconnect', 'mode', getattr(args, 'reconnect', None))
    if getattr(args, 'strategy_matrix', False):
        put(None, 'strategy_matrix', True)
    if getattr(args, 'length_curriculum', False):
        put(None, 'length_curriculum', True)
    return o


def from_cli(argv=None, extra=None):
    """Parse ``argv`` with the shared flags (+ ``extra(parser)``) and build the config.

    Returns:
        ``(cfg, args)``.
    """
    from dycon.commands import epilog
    parser = add_cli(argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, epilog=epilog()))
    if extra is not None:
        extra(parser)
    args = parser.parse_args(argv)
    if getattr(args, 'legacy', False):
        # Explicit flags that switch a plan option ON contradict the old training (off-values are accepted).
        off = {'lambda_div': 0, 'lambda_cap': 0, 'lambda_ent': 0, 'acc_margin': 0}
        bad = ['--' + k.replace('_', '-') for k in LEGACY_CONFLICTS
               if getattr(args, k, None) not in (None, False) and not (k in off and getattr(args, k) == off[k])]
        if getattr(args, 'div_gate', None) not in (None, 'none'):
            bad.append('--div-gate %s' % args.div_gate)
        if bad:
            parser.error('--legacy (old training) cannot be combined with %s' % ', '.join(bad))
    cfg = load(args.config, cli_overrides(args))
    if getattr(args, 'ego', None) and cfg.obs.mode == 'A':
        print('[notice] --ego has no effect in observation mode A (recorded as ego: false)', flush=True)
    if getattr(args, 'obs_radius', None) is not None and cfg.obs.mode == 'B':
        print('[notice] --obs-radius sets the mode-A radius; in mode B the agents use the cone', flush=True)
    if cfg.method != 'dycon':
        # Only flags given on the command line: the DyCon defaults (losses on) must not trigger it on every baseline run.
        on = [k for k in DYCON_ONLY_LOSS if getattr(args, k, None) not in (None, False)] + \
            (['agent_id_embed'] if getattr(args, 'agent_id_embed', False) else []) + \
            (['q_read_psi'] if getattr(args, 'q_read_psi', False) else []) + \
            (['invader_psi'] if getattr(args, 'invader_psi', False) else []) + \
            (['legacy'] if getattr(args, 'legacy', False) else [])
        if on:
            print('[notice] %s act on the DyCon plan only; ignored by %s' % (', '.join(on), cfg.method), flush=True)
    if cfg.training.get('train_only') and cfg.get('strategy_matrix'):
        print('[notice] --strategy_matrix is recorded by the Val process, which --train-only switches off: '
              'no strategy recordings', flush=True)
    if cfg.method == 'aqmix_full' and getattr(args, 'obs_radius', None) is not None:
        print('[notice] aqmix_full always uses the full mask (every entity visible): --obs-radius has no effect', flush=True)
    return cfg, args


def dump(cfg, directory):
    """Write ``effective_config.yaml`` and ``assumptions.txt`` into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'effective_config.yaml').write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    (directory / 'assumptions.txt').write_text(assumption_report(cfg) + '\n')
