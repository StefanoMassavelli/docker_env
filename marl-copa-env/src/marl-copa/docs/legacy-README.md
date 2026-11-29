# COach-PlAyer (COPA) MARL
This is the implementation for [Coach-Player Multi-Agent Reinforcement Learning
for Dynamic Team Composition](https://arxiv.org/pdf/2105.08692.pdf) **(ICML 2021)**

 <img src="https://github.com/Cranial-XIX/marl-copa/blob/master/misc/copa.png" width="500" height="225">

## Dependency
Install the multiagent-particle-envs:
```
pip install -e multiagent-particle-envs/
```

## Experiment 
`./run.sh` now starts or adopts the isolated author-code experiment selected by
`logs/author-latest.json`: seeds 1000, 1001, and 1003, T=4, approximately five
million environment steps, and two concurrent runs. All twelve runs of COPA,
COPA w/o VI, A-QMIX, and A-QMIX (full) have completed. The latest experiment uses
the same author source and training adapter, and its manifest references the
six completed COPA runs for the four-method comparison.
The source is exported without modifications from author commit
`b7c4d199cd23bf8101fb17d1db2142b392ec7194`. The author's batch adjustment is
retained: COPA and COPA w/o VI use an effective batch size of 512; A-QMIX and
A-QMIX (full) use 256. These method-dependent sizes follow the public code.

The frozen author files are under `<experiment>/source/`. Separate adapters in
`<experiment>/support/` provide the missing Baselines base interface, seed the
parent Python/NumPy/PyTorch/CUDA generators, and record effective configuration,
TensorBoard progress, and completion. The author GRU return value, VI mask,
losses, replay-window reset, optimizer, and environment are retained. Replay
burn-in is not enabled. Results from earlier modified implementations are kept
in their original directories and are not combined with this experiment.

```bash
./run.sh
```

Exact commands and file hashes are in `<experiment>/manifest.json`, job status
in `processes.json`, console logs in `console/`, and checkpoints and TensorBoard
events in `training/mpe/`. `run*/runtime.json` records initial parameter hashes
and live progress. `--max-parallel` selects the number of concurrent runs. A
restart adopts matching live processes and skips completed runs; incomplete
terminated results are preserved instead of being overwritten.

The earlier corrected baseline queue remains available as `train_queue.py`:

Install the additional dependencies for the existing Docker environment:

```bash
python3 -m pip install -r requirements-training.txt
```

`train_queue.py` trains COPA, COPA without VI, A-QMIX, and A-QMIX (full), with seeds
0, 1, and 2. Runs share GPU 0, each for approximately five
million environment steps, with communication interval 4 and batch size 256.
TensorBoard logging is enabled. Start the queue with:

```
python3 -u train_queue.py
```

`max_parallel_runs` in `config/default.yaml` controls the number of concurrent
runs. The scheduler rereads this setting while running; increasing it starts
additional runs, and decreasing it lets existing runs finish before filling
more slots. `TRAIN_MAX_PARALLEL` can override it for a queue.

Existing learners are adopted when a scheduler restarts, and completed runs
are skipped. Failed runs stop new jobs from launching while other active runs
can finish. Console logs are written under `logs/train-parallel-*/`.
Models, the effective `config.yaml`, and TensorBoard logs are saved under
`results/mpe/<experiment>/run<seed>/`. `completed.yaml` marks successful runs.
Incomplete result directories are preserved; use a new results directory for a
new experiment. For a shorter check of the same queue:

```bash
TRAIN_SEEDS="0" TRAIN_TOTAL_STEPS=2320 TRAIN_RESULTS_DIR=/tmp/copa-smoke python3 -u train_queue.py
```

`TRAIN_GPU`, `TRAIN_SEEDS`, `TRAIN_TOTAL_STEPS`, `TRAIN_RESULTS_DIR`, and
`TRAIN_MAX_PARALLEL` can
override the queue defaults. Training seeds Python, NumPy, and PyTorch.
The GRU state is carried between rollout steps, and VI excludes inactive slots.

Two COPA ablations can be queued separately from the original experiments:

```bash
python3 -u train_ablations.py --experiment_dir results/ablations/copa-context-vi
```

This runs seeds 0, 1, and 2 for each of two conditions at five million steps,
T=4, batch size 256, eight rollout environments, and TensorBoard logging:

| Condition | Replay history | VI normalization |
| --- | --- | --- |
| `gru_replay_burnin` | Recompute online and target states from the full episode prefix; restore the preceding action | Mean over active agents |
| `vi_slot_normalization` | Original reset at the start of each replay window | Sum over active agents, divided by all six padded slots |

Inactive agents remain excluded in both conditions. Slot normalization also
scales the entropy term by the active fraction. The baseline defaults remain
`replay_context: reset` and `vi_reduction: active`; both options can be passed to
`main.py` directly. Burn-in uses the current weights without gradients through
the prefix, keeping the original four-step loss window.

The ablation queue saves a source snapshot, hashes, exact commands, and baseline
paths in `<experiment_dir>/manifest.json`. Job states are in `processes.json`,
console output in `console/`, and each condition has its own model/log tree.
It uses `max_parallel_runs` like the original queue. Reusing the experiment
directory adopts active jobs and skips completed ones; incomplete failed run
directories are preserved. TensorBoard with `--logdir results` shows both the
original runs and the ablations. `vi_active_mean`, `vi_active_fraction`, and
`vi_effective_lambda` help compare the two normalizations.

For the four-method comparison with replay burn-in, run:

```bash
python3 -u train_comparison.py --experiment_dir results/comparisons/resource-burnin
```

This reuses the three completed `gru_replay_burnin` COPA runs from the latest
audited ablation and trains COPA w/o VI, AQMIX, and AQMIXFULL for seeds 0, 1,
and 2. All methods use T=4, batch 256, eight rollout environments, five million
steps, and the same replay burn-in. COPA retains active-agent VI normalization.
The queue copies the completed COPA experiment's frozen training source, checks
the reference checkpoints, and records all four result locations in
`manifest.json`. `--reference_experiment` can select an explicit audited
ablation directory. New runs are under `<experiment_dir>/training/mpe/`, and
`processes.json` includes the three reused runs and nine new jobs. Parallelism
and preservation of incomplete results follow the same rules as the ablation
queue. The original ablation references remain in `logs/ablation-latest.json`.

## Visualization

The completed four-method comparison for seeds 1000, 1001, and 1003 is saved in
`results/author_runs/author-baselines-20261102-120710/analysis/`:

- [Mean learning curves (PDF)](results/author_runs/author-baselines-20261102-120710/analysis/training_curves.pdf)
- [Learning curves by seed (PDF)](results/author_runs/author-baselines-20261102-120710/analysis/training_curves_by_seed.pdf)
- [VI, Q loss, and gradient diagnostics (PDF)](results/author_runs/author-baselines-20261102-120710/analysis/optimization_diagnostics.pdf)
- [Final 500k-step reward summaries by seed (CSV)](results/author_runs/author-baselines-20261102-120710/analysis/summary_by_seed.csv)

Curves show training returns, averaged over three seeds with bands of one
standard deviation. Display smoothing matches the author's Savitzky-Golay
filter (101 points, degree 3); numerical summaries use the unsmoothed logs.
The comparison retains the public code's batch sizes: 512 for the COPA variants
and 256 for the A-QMIX variants. All twelve runs are included; A-QMIX (full)
seed 1001 has a negative final 500k-step mean return. PNG files and a verification
report are saved alongside the PDFs. Regenerate them with:

```bash
python3 results/author_runs/author-baselines-20261102-120710/analysis/plot_learning_curves.py
```

Evaluation videos and event counts can be recorded without changing the author
source, rewards, or checkpoints. The evaluation helper supports all four methods
and seeds 1000, 1001, and 1003 in the training-distribution, five-agent, and
six-agent environments. A short check with task metrics is:

```bash
python3 results/author_runs/author-baselines-20261102-120710/evaluation/check_inference.py --episodes 3
```

To record one native-rendered GIF with live counters (viewable in VS Code):

```bash
xvfb-run -a env LIBGL_ALWAYS_SOFTWARE=1 python3 \
  results/author_runs/author-baselines-20261102-120710/evaluation/check_inference.py \
  --episodes 1 --conditions copa --seeds 1000 \
  --environments five_agents --gifs-per-run 1
```

`--conditions`, `--seeds`, and `--environments` filter completed checkpoints and
scenarios. Without these filters, all twelve checkpoints and three environments
are evaluated. `--gifs-per-run N` records the first N episodes of each selected
checkpoint/environment as looping GIFs, at `--fps 12` by default.
`--videos-per-run` remains an alias for the GIF recording count. The original author renderer
is used, with a separate counter panel; inference uses epsilon zero and the
coach's mean strategy at T=4.

Each run saves an `evaluation/smoke-<timestamp>/` directory containing:

- `task_metrics.csv`: team pickup/delivery counts, defense successes, Home
  breaches, success rate, return, and verification checks for each episode.
- `agent_metrics.csv`: pickup, delivery, and successful defense counts by agent,
  including red/green/blue pickup and delivery counts.
- `events.csv`: the step and agent for each event; Home breaches are team events.
- `summary.json`: complete settings, per-agent results, and optional video paths.
- GIF files when recording is enabled; each 145-step episode has 146 frames.

Pickup means an empty agent acquired a resource; delivery means a carrying
agent deposited its resource at Home. Successful defense means the agent caught
the invader. Defense success rate is captures / (captures + Home breaches);
invaders unresolved at episode end are excluded. The observer calls the original
reward callback exactly once and verifies that event-weighted rewards match the
environment return and that pickups minus deliveries equal final inventory.
The sample recording was verified against a non-recorded rollout with the same
settings. Checkpoints and author source hashes remain unchanged. The default three episodes are a
functional check; the public performance evaluator uses 500 per checkpoint.

`evaluation/latest-recording.json` and `evaluation/latest-task-metrics.json`
point to the latest recording and metrics-only output. Dynamic-agent evaluation
still requires resolving the public environment's agent-count inconsistency.

Choose the visualization backend in `config/default.yaml`:

```yaml
log_backend: "tensorboard" # tensorboard, wandb, or both
log_flush_secs: 10
wandb_project: "marl-copa"
wandb_entity: null         # optional W&B account or team
wandb_group: null          # defaults to the method and training settings
wandb_mode: "online"      # online or offline
```

The default is TensorBoard. Install the logging SDKs with:

```bash
python3 -m pip install -r requirements-logging.txt
```

The backend can also be overridden for a single training run:

```bash
python3 main.py --method aqmix+coach+vi --seed 0 --log_backend tensorboard
python3 main.py --method aqmix+coach+vi --seed 0 --log_backend wandb
python3 main.py --method aqmix+coach+vi --seed 0 --log_backend both
```

TensorBoard event files remain under `results/mpe/<experiment>/run<seed>/logs/`.
To view them, install the TensorBoard viewer (`python3 -m pip install tensorboard`)
and run `tensorboard --logdir results/mpe`.

For online W&B tracking, run `wandb login` first or set `WANDB_API_KEY` in the
environment. Each training run records its configuration and uses a name that
includes the method, communication interval, and seed. Seeds share a group by
default; `wandb_group` can name a comparison across methods instead. The x-axis
is `env_steps`, and the recorded metrics include `reward`, `q_loss`, `grad_norm`,
and `vi` when variational regularization is enabled.

For local W&B recording without authentication or uploads:

```bash
python3 main.py --method aqmix+coach+vi --seed 0 \
  --log_backend wandb --wandb_mode offline
```

Offline files are stored under the run's `logs/wandb/` directory. They can be
uploaded later with `wandb sync <offline-run-directory>`. Offline mode records
data locally; the hosted W&B dashboard requires online tracking or a later sync.
`stats.npy` and model checkpoints are saved regardless of the chosen backend.

## Citation
If you find this work interesting or the repo useful, please consider citing [this paper](https://arxiv.org/pdf/2105.08692.pdf):
```
@InProceedings{pmlr-v139-liu21m,
  title = 	 {Coach-Player Multi-agent Reinforcement Learning for Dynamic Team Composition},
  author =       {Liu, Bo and Liu, Qiang and Stone, Peter and Garg, Animesh and Zhu, Yuke and Anandkumar, Anima},
  booktitle = 	 {Proceedings of the 38th International Conference on Machine Learning},
  pages = 	 {6860--6870},
  year = 	 {2021},
  editor = 	 {Meila, Marina and Zhang, Tong},
  volume = 	 {139},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {18--24 Jul},
  publisher =    {PMLR},
  pdf = 	 {http://proceedings.mlr.press/v139/liu21m/liu21m.pdf},
  url = 	 {https://proceedings.mlr.press/v139/liu21m.html},
  abstract = 	 {In real-world multi-agent systems, agents with different capabilities may join or leave without altering the team’s overarching goals. Coordinating teams with such dynamic composition is challenging: the optimal team strategy varies with the composition. We propose COPA, a coach-player framework to tackle this problem. We assume the coach has a global view of the environment and coordinates the players, who only have partial views, by distributing individual strategies. Specifically, we 1) adopt the attention mechanism for both the coach and the players; 2) propose a variational objective to regularize learning; and 3) design an adaptive communication method to let the coach decide when to communicate with the players. We validate our methods on a resource collection task, a rescue game, and the StarCraft micromanagement tasks. We demonstrate zero-shot generalization to new team compositions. Our method achieves comparable or better performance than the setting where all players have a full view of the environment. Moreover, we see that the performance remains high even when the coach communicates as little as 13% of the time using the adaptive communication strategy.}
}

```
