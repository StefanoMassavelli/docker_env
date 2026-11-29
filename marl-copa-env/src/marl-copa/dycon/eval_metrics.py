"""Task metrics of one evaluation episode, counted from its event log (no reward weights).

Definitions (full text with the code references: ``docs/eval_metrics.md``):

* ``reward``               episodic reward M1 (environment reward, unchanged);
* ``defenses_succeeded``   invaders caught: events ``catch``;
* ``defenses_failed``      invaders that reached the centre: events ``breach``;
* ``defense_success_rate`` caught / (caught + failed) of the episode; NaN (left out of
                           the statistics) when no invader was resolved in the episode.
                           :func:`pooled_success_rate` gives the same ratio over the set;
* ``resources_collected``  resources picked up: events ``collect``;
* ``deliveries``           resources delivered to the centre: events ``deliver``.

The events are written by ``dycon/env/dynamic_env.py`` (``DynamicTeamEnv._observe_reward``)
from the change of inventory / invader state around COPA's unmodified reward call.
"""
import math
from pathlib import Path

import numpy as np

METRICS = ('reward', 'defenses_succeeded', 'defenses_failed', 'defense_success_rate', 'resources_collected',
           'deliveries')
LABELS = dict(reward='episodic reward (M1)', defenses_succeeded='defenses succeeded (invaders caught)',
              defenses_failed='defenses failed (invaders at centre)',
              defense_success_rate='defense success rate', resources_collected='resources collected',
              deliveries='deliveries to centre')
SHORT = dict(reward='Reward (M1)', defenses_succeeded='Defenses succeeded', defenses_failed='Defenses failed',
             defense_success_rate='Defense success rate', resources_collected='Resources collected',
             deliveries='Deliveries')
UNITS = dict(reward='episodic reward', defenses_succeeded='invaders caught', defenses_failed='invaders at centre',
             defense_success_rate='caught / (caught + failed)', resources_collected='resources picked up',
             deliveries='resources delivered')
EVENT_OF = dict(defenses_succeeded='catch', defenses_failed='breach', resources_collected='collect',
                deliveries='deliver')


def metric_labels():
    """Display label of every metric."""
    return dict(LABELS)


def episode_counts(event_log):
    """Task counts of one episode from its event log (list of event dicts).

    Returns:
        Dict with ``defenses_succeeded``, ``defenses_failed``, ``defense_success_rate``
        (NaN without resolved invaders), ``resources_collected`` and ``deliveries``.
    """
    out = {m: 0 for m in EVENT_OF}
    kinds = {v: k for k, v in EVENT_OF.items()}
    for ev in event_log:
        key = kinds.get(ev.get('event'))
        if key is not None:
            out[key] += 1
    resolved = out['defenses_succeeded'] + out['defenses_failed']
    out['defense_success_rate'] = out['defenses_succeeded'] / resolved if resolved else math.nan
    return out


# Failed defences split by what the team knew (user request 2026-11-19; diagnostic, not part of M1-M7).
SPLIT_METRICS = ('def_fail_unseen', 'def_fail_seen_unchased', 'def_fail_seen_chased', 'defense_success_rate_seen')
SPLIT_LABELS = dict(def_fail_unseen='failed defences: invader never sensed by any agent',
                    def_fail_seen_unchased='failed defences: sensed, but nobody chased it',
                    def_fail_seen_chased='failed defences: sensed and chased',
                    defense_success_rate_seen='defence success rate among sensed invaders')


def defence_split(seen, chased, events):
    """Classify the failed defences (invader at the centre) of one episode.

    Args:
        seen: Per step t, True if some active agent sensed the invader in its observation of step t
            (its own mask: the one its policy used).
        chased: Per step t, True if some agent was behaviourally defending (rule-based readout role
            ``defend``: heading at the invader; :func:`dycon.readout.readout`). No latent role is used.
        events: Event log of the episode (``catch`` / ``breach`` with ``step``).

    Returns:
        Dict with the counts ``def_fail_unseen`` (never sensed during its life),
        ``def_fail_seen_unchased`` (sensed, nobody chased it), ``def_fail_seen_chased``, and
        ``defense_success_rate_seen`` = caught / (caught + failed after being sensed) (NaN if none).
        An invader's life runs from the step after the previous catch / breach to its own event.
    """
    out = dict.fromkeys(SPLIT_METRICS[:3], 0)
    caught, prev, T = 0, -1, len(seen)
    for ev in sorted(events, key=lambda e: e['step']):
        kind = ev.get('event')
        if kind not in ('catch', 'breach'):
            continue
        s = int(ev['step'])
        lo, hi = prev + 1, min(s, T - 1) + 1
        if kind == 'catch':
            caught += 1
        elif not any(seen[lo:hi]):
            out['def_fail_unseen'] += 1
        else:
            out['def_fail_seen_chased' if any(chased[lo:hi]) else 'def_fail_seen_unchased'] += 1
        prev = s
    failed_seen = out['def_fail_seen_unchased'] + out['def_fail_seen_chased']
    out['defense_success_rate_seen'] = caught / (caught + failed_seen) if caught + failed_seen else math.nan
    return out


def pooled_success_rate(rows):
    """caught / (caught + failed) summed over every episode of the set (None without invaders)."""
    caught = sum(r['defenses_succeeded'] for r in rows)
    failed = sum(r['defenses_failed'] for r in rows)
    return dict(caught=int(caught), failed=int(failed),
                rate=(caught / (caught + failed)) if caught + failed else None)


def save_metric_hists(rows, out, bins, title):
    """``final_eval_metrics.png`` / ``.pdf``: one histogram panel per metric (paper-column size)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from dycon.final_eval import _style, hist_panel
    _style(plt)
    fig, axes = plt.subplots(3, 2, figsize=(3.5, 5.6))
    colours = ('#2563eb', '#16a34a', '#dc2626', '#9333ea', '#0891b2', '#ca8a04')
    for ax, m, c in zip(axes.ravel(), METRICS, colours):
        hist_panel(ax, [r[m] for r in rows], UNITS[m], bins, c, title=SHORT[m])
        ax.xaxis.label.set_size(6.5)
        ax.title.set_size(6.8)
    for ax in axes[:, 1]:
        ax.set_ylabel('')
    fig.suptitle(title, fontsize=7)
    fig.tight_layout(h_pad=0.5, w_pad=0.5)
    for ext in ('png', 'pdf'):
        fig.savefig(Path(out) / ('final_eval_metrics.' + ext), dpi=200)
    plt.close(fig)


def per_seed_means(results):
    """``{metric: [per-seed mean, ...]}`` of a list of ``eval.json`` dicts."""
    return {m: [r['metrics'][m]['mean'] for r in results if r['metrics'].get(m, {}).get('mean') is not None]
            for m in METRICS}


def over_seeds(values):
    """Mean and std (ddof 1) of per-seed means."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return dict(mean=None, std=None, n_seeds=0)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if v.size > 1 else 0.0, n_seeds=int(v.size))
