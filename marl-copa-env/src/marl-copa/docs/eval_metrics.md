# Final-evaluation metrics: definitions

These metrics are reported by `python3 -B -m dycon.evaluate --run TAG` (see `dycon/final_eval.py`). They are computed in `dycon/eval_metrics.py`, and the unit tests are in `tests/test_final_eval.py`.

## Where the numbers come from

Every metric except the reward is a **count of events** in the episode's event log. No reward weight is involved.

The events are written by `DynamicTeamEnv._observe_reward` (`dycon/env/dynamic_env.py:221`). That wrapper calls COPA's unmodified reward function (`copa/environment/mpe84.py:323`, `Scenario.reward`) once per agent and step. It then classifies what happened by comparing the agent's inventory and the invader's state before and after the call.

The reward itself is unchanged. `dycon.evaluate` checks for every episode that the event log reproduces the environment return exactly (`dycon/metrics.py::recompute_reward`).

| Metric (`eval.json` key) | Definition | Event, and the code that writes it | COPA branch it mirrors |
|---|---|---|---|
| `reward` | Episodic reward M1: sum of the team reward over the 145 steps | none; the environment return (`M1_reward`) | the whole `Scenario.reward` |
| `defenses_succeeded` | Invaders caught: an agent touched the invader | `catch`, at `dynamic_env.py:235` (invader alive before the call, dead after, and `agent.at == 4`) | `mpe84.py:343–344` (+4) |
| `defenses_failed` | Invaders that reached the centre (home) | `breach`, at `dynamic_env.py:237` (invader alive before, dead after, not caught by this agent) | `mpe84.py:337–338` (−4) |
| `resources_collected` | Resources picked up | `collect`, at `dynamic_env.py:240` (agent held nothing before and now holds the colour it touched) | `mpe84.py:352–355` (+10·skill) |
| `deliveries` | Resources delivered to the centre | `deliver`, at `dynamic_env.py:243` (agent held a colour before, holds nothing after, at home) | `mpe84.py:359–360` (+1) |
| `defense_success_rate` | `caught / (caught + failed)` of the episode | derived from the two counts above | none |

A breach is counted once per invader. COPA charges it to the first agent evaluated in that step and then kills the invader, so later agents in the same step see no live invader and log nothing.

### Defense success rate
- **Per scenario:** `defenses_succeeded / (defenses_succeeded + defenses_failed)`. It is NaN, and left out of that metric's statistics, when no invader was caught or reached the centre during the episode. The `n` stored with this metric is the number of scenarios where it is defined.
- **Over the whole set:** `defense_success_rate_pooled` in `eval.json` = Σ caught / (Σ caught + Σ failed), computed with `pooled_success_rate`. It weights every invader equally, whereas the per-scenario mean weights every scenario equally.

Invaders that are still on their way at the last step are **not** reported, by user decision.

## Statistics stored per metric

All statistics are computed over the N scenarios of the evaluation (default N = 1000, the whole stored set, each scenario once). They come from `final_eval.describe`:

| Key | Meaning |
|---|---|
| `n` | Scenarios where the metric is defined (N, except for the success rate) |
| `mean` | Arithmetic mean |
| `std`, `var` | Sample standard deviation and variance (ddof = 1) |
| `se` | Standard error of the mean, `std / √n` |
| `median`, `min`, `max` | Order statistics |
| `ci95` | 95 % percentile bootstrap CI of the mean. It uses `assumptions.eval_bootstrap_resamples` resamples (10 000) with the fixed seed `assumptions.eval_bootstrap_seed` (0), so it is reproducible. |

`eval.json` also holds:
- the per-episode lists (`episode_rewards`, and `per_episode` for the other metrics);
- the checkpoint label and step;
- the seed, set and observation mode;
- the evaluation time (local, with time zone, and UTC).

## Failed defences split by what the team knew (diagnostic)
Each invader that reached the centre is put in exactly one class, computed per episode by
`dycon.eval_metrics.defence_split`. The invader's life runs from the step after the previous catch or breach to its own breach.
- `def_fail_unseen`: no active agent ever sensed it during its life. "Sensed" uses the mask the policy actually used: the mode-A mask `m` (radius), a baseline's `m_used` (`ms` for A-QMIX-full), or the mode-B tracks.
- `def_fail_seen_unchased`: it was sensed, but no agent ever behaved as a defender. A defender is an agent with the rule-based readout role `defend`, i.e. heading at the invader (`dycon.readout`). No latent role is used, so the class means the same for DyCon and the baselines.
- `def_fail_seen_chased`: it was sensed and somebody chased it.
- `defense_success_rate_seen` = caught / (caught + failed after being sensed). It is NaN without such invaders.

## Periodic evaluation
`--eval-every N` during training, or `python3 -B -m dycon.periodic_eval --run TAG` afterwards, runs the same procedure and statistics on the first `assumptions.periodic_eval_n` (200) scenarios of `assumptions.periodic_eval_set` (S5).
- The points are written to `<run>/periodic_eval/step_XXXXXXXXX/eval.json`, plus `<run>/periodic_eval.csv` (mean / se per step).
- It is monitoring only and never selects a checkpoint.

## Over seeds
- **`results/<TAG>/evals/<set>_<ckpt>_<time>.json`** (written by `dycon.evaluate --run TAG`): the per-seed means and their mean ± std over the seeds of that launch.
- **`python3 -B -m dycon.aggregate_final_eval [--set S5] [--ckpt best] [--tags ...]`:** one row per launch (`results/<TAG>`) and method with finished, evaluated runs: the mean ± std (ddof = 1) over its seeds of the per-seed means.
  - It uses the newest evaluation per seed.
  - Output files: `results/aggregate_final_eval_<set>_<ckpt>.json` / `.csv`.

## Files in `results/<TAG>/dashboard/` (final evaluation only)
- `final_eval_<set>_<ckpt>_<time>.png`: the tables above as one image.
  - Per seed mean ± std over its scenarios, plus the pooled success rate.
  - A bold row with the mean ± std over seeds of the per-seed means.
  - A second table with each seed's 95 % bootstrap CI of the mean.
- `<method>_seed<N>/best_policy.gif`: one greedy episode of the evaluated checkpoint on `assumptions.final_eval_gif_set` #`final_eval_gif_index` (S5 #0). It is visual only and never used to select anything. Its path is stored in `eval.json` as `policy_gif`.

## Checkpoint choice
`--ckpt best` (the default) evaluates `best_val/`, the checkpoint with the highest mean **Val** reward during training. The test sets (S3, S4, S5, D3→5, D5→3, Dvar) are **never** used to choose a checkpoint.
