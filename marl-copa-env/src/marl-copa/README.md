[English](#english) | [日本語](#japanese)

<a id="english"></a>

# DyCon: a robot team that shares its work without a central coach

**Project map (updated 2027-01-01).** The original COPA guide starts [below](#copa-training-inference-and-evaluation).

| Folder | What is in it |
|---|---|
| `copa/` | COPA and A-QMIX, the authors' code, not modified |
| `dycon/` | shared base: environment, radio, trainer, evaluation, dashboards |
| `dycon4/` | DyCon v4, and the A-QMIX baselines with memory, map and radio |
| `dycon42/`, `dycon43/`, `dycon44/` | DyCon v4.2, v4.3, v4.4 (each README: what it does, inputs, learned parts, results) |
| `dycon45/`, `dycon46/` | DyCon v4.5 (shared learned values, exact plan) and v4.6 (learned negotiation); in training since January 2027 |
| `ablations/<method>/<test>/` | 6-seed tests, one folder per test |
| `results/<date>_<name>/` | 12-seed runs, campaigns, tables and figures ([guide](results/README.md)) |
| `_review/` | strict reviews of the methods |
| `archive/` | finished scripts, DyCon v5, old runs; `MOVES.tsv` lists old path -> new path |
| `docs/` | [technical report](docs/TECHNICAL_REPORT.md), [commands](docs/COMMANDS.md), [changelog](docs/CHANGELOG.md) |
| `scripts/`, `tests/`, `configs/` | commands to run, tests, settings |

| Version | How the robots agree | Reward on S5 |
|---|---|---|
| COPA (reference) | central coach | 164.9 (12 seeds) |
| v4.2 | keep the surest claim, learned answer | 144.6 (12 seeds) |
| v4.3 | fixed rule: newest claim, then surest | 139.6 (6 seeds; v4.2 on the same seeds: 150.7) |
| v4 | average the plans | 134.1 (12 seeds) |
| v4.4 | as v4.2 or v4.3, robots send only what they see | 127.7 / 128.4 (6 seeds) |
| A-QMIX (reference) | none | 113.0 (12 seeds) |

# COPA Training, Inference, and Evaluation

> **DyCon (dynamic consensus, this project's method):** see [dycon/README.md](dycon/README.md#how-to-run) and the verified command list in [docs/COMMANDS.md](docs/COMMANDS.md): training (mode A, mode B, mode B + `--ego`), dashboards, final evaluation and aggregation.

This is an experimental environment for the Resource Collection task, based on the public code for [Coach-Player Multi-Agent Reinforcement Learning for Dynamic Team Composition (ICML 2021)](https://arxiv.org/abs/2105.08692). You can train COPA, COPA w/o VI, AQMIX, and AQMIXFULL, and save learning curves, quantitative policy evaluation results, and GIFs of the environment.

The models, losses, replay buffer, and environments use the upstream code in `copa/`. Configuration, logging, and evaluation tools have been added around it. For everyday use, edit the YAML files in [configs/](configs/) and run the commands in [scripts/](scripts/).

The instructions below assume that the runtime environment is already set up. Run all commands from the project root, which contains this README and `scripts/`. Pretrained models are not included, so start with a short training run.

## 1. Try the complete workflow with a short run

### 1-1. Train the policies

```bash
bash scripts/train.sh --config configs/smoke.yaml --output results/tutorial
```

[configs/smoke.yaml](configs/smoke.yaml) trains all four methods on the CPU, each with seed 0 for 2,320 environment steps. This configuration checks that training reaches parameter updates; it does not provide enough training to learn the task well.

Progress and results are saved under `results/tutorial/`. Proceed to inference after all methods report `COMPLETED` and the command exits. To repeat the example from the beginning, replace `results/tutorial` with a new directory name in all subsequent commands as well. A new training run will not overwrite an existing directory.

### 1-2. View learning curves during training

Open **another terminal** and run the following from the same project root.

```bash
bash scripts/tensorboard.sh results/tutorial
```

Open <http://localhost:6006> in your browser and check `reward` under Scalars. For a remote connection, forward port 6006 using the Ports tab in VS Code. Short runs produce only a few data points. Section 3, "View and save learning curves," explains how to switch to W&B.

### 1-3. Run inference and save GIFs and evaluation logs

Run this after training has finished.

```bash
EXPERIMENT=results/tutorial
EVALUATION="$EXPERIMENT/evaluation/demo"

bash scripts/evaluate.sh --experiment "$EXPERIMENT" \
  --environments five_agents --episodes 3 --gifs-per-run 1 \
  --output "$EVALUATION"
```

Each of the four methods runs for three episodes in the five-agent environment. The first episode of each method is saved as a GIF, producing logs for 12 episodes and four GIFs in total.

Open the `*.gif` files in `results/tutorial/evaluation/demo/` in VS Code to view the environment. GIFs contain only the environment images. Resource and Defense counts are saved in `task_metrics.csv`; means and standard deviations are saved in `method_episode_summary.csv`.

### 1-4. Save comparison plots

```bash
bash scripts/plot.sh --experiment results/tutorial \
  --evaluation results/tutorial/evaluation/demo
```

The following plots are saved in `results/tutorial/analysis/`, in both PNG and PDF formats.

| File | What it shows |
|---|---|
| `training_curves.png` | Learning curves for each method |
| `training_curves_by_seed.png` | Learning curves for individual seeds, grouped by method |
| `evaluation_comparison.png` | Evaluation return, resource pickups, deliveries, and Defense success rate |

You have now tried training, viewing learning curves, inference, GIF recording, and quantitative evaluation. The following sections explain comparisons with longer training and multiple seeds.

## 2. Change training settings and compare methods

### Configuration file and method IDs

Use [configs/experiment.yaml](configs/experiment.yaml) for regular experiments. The main settings are listed below.

| Setting | Default | Meaning |
|---|---|---|
| `experiment.methods` | All four methods | Methods to train |
| `experiment.seeds` | `[1000, 1001, 1003]` | Random seeds for training |
| `training.total_steps` | `5000000` | Environment steps per method and seed |
| `training.device` | `cuda` | `cuda` for GPU, `cpu` for CPU |
| `training.cuda_visible_devices` | `"0"` | GPU index to use, specified as a string |
| `training.max_parallel` | `2` | Number of method-and-seed training jobs running at the same time |
| `training.rollout_envs` | `8` | Parallel environments within each training process |
| `logging.backend` | `tensorboard` | `tensorboard` / `wandb` / `both` |
| `evaluation.episodes` | `500` | Evaluation episodes per model and environment condition |
| `evaluation.seed` | `9999` | Random seed for evaluation |
| `evaluation.environments` | All three conditions | Environment conditions to evaluate |
| `evaluation.gif.episodes_per_run` | `1` | GIFs per model and environment condition; `0` disables recording |

Use the following IDs to select methods. For example, use `methods: [copa, copa_without_vi]` to compare only COPA and COPA w/o VI.

| Method | ID in configuration files and commands |
|---|---|
| COPA | `copa` |
| COPA w/o VI | `copa_without_vi` |
| AQMIX | `aqmix` |
| AQMIXFULL | `aqmix_full` |

**Selecting three training seeds trains the same method independently three times.** Four methods with three seeds produce 12 training jobs. `total_steps` is the total across all parallel environments within each job; do not multiply it by the number of environments. The upstream code processes complete rollouts, so the actual number of steps can be slightly lower than the requested value.

To change the learning rate or other hyperparameters, edit `training.parameters`. For example: `parameters: {lr: 0.0003, vi_lambda: 0.001}`. The settings actually used are saved in `effective_config.yaml` for each training job.

### Start training

```bash
# Check the resolved configuration without starting training
bash scripts/train.sh --config configs/experiment.yaml --dry-run

# Train with the edited configuration
bash scripts/train.sh --config configs/experiment.yaml --output results/comparison
```

By default, up to two jobs run on the GPU at the same time, and the remaining jobs start in order. Logs for each job are saved in `results/comparison/console/`.

### Monitor progress and remaining time

The terminal running `train.sh` automatically displays an overall progress bar and a bar for each active method-and-seed job. The same display works for a single training job.

- `ALL`: progress across all environment steps, including queued jobs.
- Each job: method, seed, percentage, environment steps, elapsed time, processing speed, and estimated time remaining (`ETA`).
- Overall `ETA` and `Estimated finish`: remaining time and estimated finish time (JST), including queued jobs, based on the current concurrency and execution order.

The display initially shows `starting` / `measuring`, and shows `warming_up` while collecting data before learning updates begin. Progress is recorded at rollout completion and during learning updates; update-time records are limited to at most once per second. The speed of initial data collection is not extrapolated to the entire training run. Speed is calculated from up to 20 recent progress records after learning updates begin.

For jobs without a measured speed, the estimate uses the speed of the same method. For methods that have not yet been measured, it temporarily uses speeds from other methods and labels the estimate `provisional`. Initialization and changes in training workload affect the estimate, so treat ETA as a guide.

A job can reach 100% of its environment steps while model saving or cleanup is still in progress. It then shows `finalizing` and reports `COMPLETED` after a successful exit. No finish estimate is shown for a failed or interrupted experiment. Progress and ETA are also saved under `progress` in `processes.json`.

In a regular terminal, bars update in place. When output is redirected to a file or another non-interactive destination, the display switches to periodic plain-text output. To select a display mode explicitly, add `--progress plain` (plain-text output) or `--progress off` (no progress display) to the training command. Progress reporting works with either TensorBoard or W&B.

### Override methods and seeds for one experiment

You can change methods or seeds for one experiment without editing the YAML file.

```bash
bash scripts/train.sh --config configs/experiment.yaml \
  --methods copa --seeds 2000 2001 2002 \
  --output results/copa-new-seeds
```

Command-line values take precedence over YAML settings. The configuration and a copy of the execution code are saved when an experiment is created, so editing the YAML afterward does not change an existing experiment's settings.

## 3. View and save learning curves

### Use TensorBoard

Set `logging.backend: tensorboard` in the training configuration you use. Open the display from another terminal while training is running.

```bash
bash scripts/tensorboard.sh results/comparison
```

View the curves for each method and seed at <http://localhost:6006>.

### Use W&B or both backends

Set `logging` in the training configuration as follows.

```yaml
logging:
  backend: wandb           # tensorboard / wandb / both
  wandb:
    project: marl-copa
    entity: null           # Optional account or team name
    mode: online           # online / offline
```

To view results on the web, authenticate before starting training.

```bash
wandb login
```

W&B creates one Run per method and seed in the `marl-copa` project. Runs from the same experiment share a Group, and the horizontal axis is `env_steps`. Set `backend: both` to record to TensorBoard as well. `mode: offline` saves records locally and does not update the web dashboard in real time.

### Understand the curves and save plots

| Metric | Meaning |
|---|---|
| `reward` | Mean team return over up to the 100 most recent training episodes |
| `q_loss` | Loss used to learn Q-values |
| `vi` | VI loss, only for methods that use VI |
| `grad_norm` | Gradient norm |

Metric names, values, and recorded environment steps are shared between TensorBoard and W&B. Metrics that do not exist for a method are not displayed. Training `reward` includes exploration, so distinguish it from the policy evaluation results described below. Evaluation results are saved to CSV and JSON and are not automatically sent to TensorBoard or W&B.

After training finishes, save plots for comparison or sharing.

```bash
bash scripts/plot.sh --experiment results/comparison

# Plot without smoothing
bash scripts/plot.sh --experiment results/comparison --smoothing-window 1
```

PDF, PNG, and numerical CSV files are saved in `results/comparison/analysis/`. Curves are smoothed for display by default, while CSV files contain the unsmoothed values. The band around the mean curve shows the standard deviation across training seeds. A shared `metrics.csv` is saved even when you select only W&B, so this command still works. Plotting again to the same destination updates the figures.

## 4. Run inference, quantitative evaluation, and GIF recording

Pass the completed experiment directory to `--experiment`. The saved models select actions without learning updates. The exploration rate is zero, and COPA-based methods use the Coach's mean strategy.

### Select evaluation environments

| Name for `--environments` | Condition |
|---|---|
| `training_distribution` | The same team-size condition as training; cycles through 2, 3, and 4 agents across episodes |
| `five_agents` | Five agents, more than during training |
| `six_agents` | Six agents, more than during training |

Each episode lasts 145 steps. Conditions where agents are added or removed within an episode are not included in standard evaluation.

### Evaluate four methods and three seeds for 50 episodes each

This example uses models trained with the default settings in Section 2, "Change training settings and compare methods."

```bash
EXPERIMENT=results/comparison
EVALUATION="$EXPERIMENT/evaluation/50episodes"

bash scripts/evaluate.sh --experiment "$EXPERIMENT" \
  --seeds 1000 1001 1003 --environments five_agents \
  --episodes 50 --gifs-per-run 0 --output "$EVALUATION"
```

Each method is evaluated for 3 seeds × 50 episodes = 150 episodes, giving 600 episodes across all four methods. Evaluation results and summary CSVs are saved in `results/comparison/evaluation/50episodes/`. Add `--methods copa` to evaluate only COPA.

| Common argument | Example or meaning |
|---|---|
| `--methods` | `--methods copa copa_without_vi` selects only these two methods |
| `--seeds` | Select seeds that have **already been trained** |
| `--environments` | Multiple conditions are allowed, for example `--environments five_agents six_agents` |
| `--episodes` | Evaluation episodes per model and environment condition |
| `--eval-seed` | Change the evaluation random seed; this is separate from selecting a trained model |
| `--gifs-per-run` | `1` records the first episode for each model and environment condition; `0` disables GIFs |
| `--fps` | GIF playback speed; the default is 12 fps |
| `--device` | `--device cpu` also runs GPU-trained models on the CPU |
| `--output` | Evaluation output directory; existing directories are not overwritten |

If methods and seeds are omitted, completed models are selected. Other omitted options use the **evaluation configuration saved with that experiment**. With the default regular configuration and no overrides, evaluation runs 12 models × 3 environments × 500 episodes = 18,000 episodes and saves 36 GIFs. Start by specifying the episode count and conditions explicitly, as above.

You can also create comparison plots from the evaluation results.

```bash
bash scripts/plot.sh --experiment results/comparison \
  --evaluation results/comparison/evaluation/50episodes
```

This saves `analysis/evaluation_comparison.png`, `.pdf`, and `.csv`. Error bars show the standard deviation across the mean performance values of the training seeds.

## 5. Read and recompute policy performance from evaluation logs

### What is counted?

Counts are **team totals per episode**.

| Metric | Meaning |
|---|---|
| `resource_pickups` | Resource pick: the number of times an empty-handed agent picks up a Resource |
| `resource_deliveries` | Resource collect: the number of times a Resource is delivered to Home |
| `defense_successes` | Successful Defense: the number of intruders captured |
| `defense_failures` | Failed Defense: the number of times an intruder breaches Home |
| `undiscounted_team_return` | Total team reward over 145 steps, without discounting |

The Defense success rate is `captures / (captures + Home breaches)`. Intruders that remain unresolved at episode end are excluded from the denominator. A zero denominator produces a missing value.

### Read means and standard deviations

Summaries are generated automatically when evaluation finishes. Start by opening `method_episode_summary.csv` in the evaluation output directory. Each row represents a method, environment condition, and metric.

| Column | Interpretation for 3 seeds × 50 episodes |
|---|---|
| `n_seeds` / `total_episodes` | Check that these are `3` / `150` |
| `min_episodes_per_seed` / `max_episodes_per_seed` | Both should be `50` when every seed has the same episode count |
| `mean` | Mean over all 150 episodes |
| `std_across_episodes_ddof0` | Standard deviation across all 150 episodes |
| `mean_of_seed_means` | Compute the mean of 50 episodes for each seed, then average the three seed means |
| `std_across_seed_means_ddof0` | Standard deviation across those three seed means |

For episode-level mean ± standard deviation of Resource pick, collect, and Defense counts, use `mean` and `std_across_episodes_ddof0`. To assess stability across training seeds, use `std_across_seed_means_ddof0`. The two means are equal when every seed has the same episode count.

All standard deviations are population standard deviations (`ddof=0`), distinct from standard errors or confidence intervals. Environment conditions are summarized separately. `method_summary.csv` contains the Defense success rate and summaries based on seed means. For the success rate, captures and breaches are summed across all episodes within each seed, the ratio is computed for that seed, and these ratios are averaged across seeds.

### Recompute summaries from saved logs

You can recompute statistics from an existing `task_metrics.csv` without loading models or environments. For example, to select only COPA:

```bash
bash scripts/summarize.sh \
  --evaluation results/comparison/evaluation/50episodes --methods copa
```

The original logs are preserved, and summary CSVs are written to `statistics/` inside the evaluation directory. The terminal also prints mean ± standard deviation for pickups, deliveries, and successful Defense counts. Omit `--methods copa` to summarize all methods. You can also filter with `--seeds` and `--environments`.

If you have copied only the CSV to another location, use `--input` instead of `--evaluation`.

```bash
bash scripts/summarize.sh \
  --input results/comparison/evaluation/50episodes/task_metrics.csv \
  --output results/comparison/statistics
```

## 6. Where results are saved

The regular experiment above uses the following main files.

```text
results/comparison/
  requested_config.yaml            Configuration saved with the experiment
  processes.json                   Status of each training job
  console/                         Execution logs for each method and seed
  runs/<method>/seed<seed>/
    effective_config.yaml          Settings actually used for training
    metrics.csv                    Numerical learning-curve log
    checkpoints/                   Saved models
    tensorboard/                   When TensorBoard is selected
    wandb/                         When W&B is selected
    completed.json                 Created after successful training completion
  analysis/                        Comparison plots in PDF, PNG, and CSV
  evaluation/50episodes/            Inference and evaluation results
    task_metrics.csv               Team performance for each episode
    agent_metrics.csv              Per-agent and per-color pickup/delivery counts, etc.
    events.csv                     Event steps, types, and responsible agents
    seed_summary.csv               Mean performance for each training seed
    method_summary.csv             Per-method summaries based on seed means
    method_episode_summary.csv     Per-method episode means and standard deviations
    settings.json / summary.json   Evaluation conditions and results
    *.gif                          When GIF recording is enabled
    statistics/                    When summaries are recomputed with summarize.sh
```

Without `--output`, training results are saved to `results/<experiment-name>-<timestamp>/`, and evaluation results to `<experiment>/evaluation/eval-<timestamp>/`. The actual output path is printed during execution. The default output directory for `plot.sh` is `<experiment>/analysis/`.

## 7. Stopping, rerunning, and troubleshooting

| Situation | Action or file to check |
|---|---|
| Check whether training finished successfully | Check that `processes.json` reports `completed` and each job has `completed.json` |
| Inspect detailed training logs | Open `console/<method>-seed<seed>.log` |
| `Address already in use` / `Port 6006 is in use` | Use another port, for example `bash scripts/tensorboard.sh results/tutorial --port 6007`, and open `http://localhost:6007`. Forward port 6007 for remote connections |
| Stop training | Press Ctrl+C in the terminal running training. Active jobs stop and queued jobs are not started |
| Rerun interrupted training | Run again with a new `--output`. Resuming training from the interrupted state is not supported |
| The output directory already exists | Use a new directory for training or evaluation. To repeat only evaluation, change only its output directory |
| `No completed runs` or a similar message | Check training completion and the experiment path. Confirm that the selected methods and seeds were trained in that experiment |
| Editing the YAML does not change evaluation settings | Existing experiments use their saved configuration. Override this evaluation with options such as `--episodes` |
| List all command arguments | For example, `bash scripts/evaluate.sh --help`. Training, plotting, and summarization also support `--help` |

## 8. Decentralized Consensus, Live Dashboard, and Unitree Go2 ROS2 Deployment

### 8-1. Train with Decentralized Consensus (No Global Coach)
To train without a centralized coach, agents generate local strategy proposals and reach consensus through peer-to-peer graph attention message passing over their physical wireless communication range ($R_{comm}$):

```bash
bash scripts/train.sh --config configs/consensus.yaml --output results/consensus_run
```

You can customize parameters such as `comm_range` (wireless range limit), `consensus_rounds` ($K$ message passing rounds), and `consensus_hidden_dim` in `configs/consensus.yaml`.

### 8-2. Live Scenario Web Dashboard
Launch the live web dashboard during training to monitor learning curves (reward per step) and view side-by-side animated scenarios (`training_distribution`, `five_agents`, `six_agents`):

```bash
bash scripts/dashboard.sh results/consensus_run 8080
```
Open <http://localhost:8080> in your browser. The dashboard automatically polls for updates every 4 seconds.

### 8-3. Export Policy and Deploy on Unitree Go2 with ROS2
After training, export the trained decentralized policy into ONNX and TorchScript:

```bash
python3 scripts/export_policy.py --experiment results/consensus_run --method consensus --seed 1000 --output export/go2
```

This exports:
- `export/go2/policy_go2.onnx`: Standalone ONNX runtime policy graph.
- `export/go2/policy_go2.pt`: TorchScript traced module.
- `export/go2/metadata.json`: Feature normalization, Go2 velocity limits ($v_x, v_y, \omega_z$), and ROS2 topic mappings.

Run the onboard Unitree Go2 ROS2 node (or launch the full swarm):

```bash
# Launch a 3-robot Go2 swarm:
ros2 launch ros2_go2 go2_swarm.launch.py

# Or launch a single Go2 node:
ros2 run ros2_go2 go2_consensus_node --ros-args -p robot_id:=go2_0 -p model_path:=export/go2/policy_go2.onnx
```

---

[English](#english) | [日本語](#japanese)

<a id="japanese"></a>

# COPAの学習・推論・評価環境

[Coach-Player Multi-Agent Reinforcement Learning for Dynamic Team Composition（ICML 2021）](https://arxiv.org/abs/2105.08692)の公開コードをベースにした、Resource Collectionの実験環境です。COPA・COPA w/o VI・AQMIX・AQMIXFULLを学習し、学習曲線、推論時のタスク性能、環境のGIFを保存できます。

学習のモデル・Loss・リプレイ・環境には`copa/`の公開コードを使い、設定やログ、評価の機能を追加しています。普段の操作では、[configs/](configs/)のYAMLを編集し、[scripts/](scripts/)のコマンドを実行します。

以下は実行環境が用意されている前提です。コマンドは、このREADMEと`scripts/`があるプロジェクトルートで実行してください。学習済みモデルは同梱していないため、最初に短い学習を行います。

## 1. 短時間で一通り試す

### 1-1. 学習する

```bash
bash scripts/train.sh --config configs/smoke.yaml --output results/tutorial
```

[configs/smoke.yaml](configs/smoke.yaml)で、4手法をSeed 0でそれぞれ2,320環境ステップ、CPUで学習します。学習更新まで動くことを確認するための設定で、タスクを十分に習得する学習量ではありません。

学習の進行と結果は`results/tutorial/`に保存されます。全手法が`COMPLETED`になり、コマンドが終了したら推論へ進めます。同じ例を最初からやり直す場合は、以降のコマンドも含めて`results/tutorial`を別名に変更してください。新しい学習は既存ディレクトリを上書きしません。

### 1-2. 学習中の曲線を見る

**別のターミナル**を開き、同じプロジェクトルートで実行します。

```bash
bash scripts/tensorboard.sh results/tutorial
```

ブラウザで<http://localhost:6006>を開き、Scalarsの`reward`を確認します。リモート接続の場合はVS Codeの「ポート」で6006を転送してください。短時間の学習では記録点も少なくなります。W&Bへの切り替えは「3. 学習曲線を表示・保存する」で説明します。

### 1-3. 推論してGIFと評価ログを保存する

学習が終了した後に実行します。

```bash
EXPERIMENT=results/tutorial
EVALUATION="$EXPERIMENT/evaluation/demo"

bash scripts/evaluate.sh --experiment "$EXPERIMENT" \
  --environments five_agents --episodes 3 --gifs-per-run 1 \
  --output "$EVALUATION"
```

4手法それぞれについて、5エージェント環境で3エピソード推論します。各手法の最初の1エピソードをGIFにするため、合計12エピソードのログと4本のGIFができます。

`results/tutorial/evaluation/demo/`の`*.gif`をVS Codeで開くと、環境の様子を確認できます。GIFは環境画像だけを保存します。Resource・Defenseの回数は`task_metrics.csv`、平均・標準偏差は`method_episode_summary.csv`で確認できます。

### 1-4. 比較図を保存する

```bash
bash scripts/plot.sh --experiment results/tutorial \
  --evaluation results/tutorial/evaluation/demo
```

`results/tutorial/analysis/`に次の図ができます。PNGとPDFの両方を保存します。

| ファイル名 | 見る内容 |
|---|---|
| `training_curves.png` | 手法別の学習曲線 |
| `training_curves_by_seed.png` | 手法ごとのSeed別学習曲線 |
| `evaluation_comparison.png` | 推論時の報酬・取得数・回収数・Defense成功率 |

ここまでで、学習から曲線の確認、推論、GIF、数値評価までを一通り操作できます。以降は十分な学習量と複数Seedで比較する手順です。

## 2. 学習条件を変えて比較する

### 設定するファイルと手法名

通常の実験には[configs/experiment.yaml](configs/experiment.yaml)を使います。主な変更箇所は次のとおりです。

| 設定 | 初期値 | 意味 |
|---|---|---|
| `experiment.methods` | 4手法すべて | 学習する手法 |
| `experiment.seeds` | `[1000, 1001, 1003]` | 学習時の乱数Seed |
| `training.total_steps` | `5000000` | 1手法・1Seed当たりの環境ステップ数 |
| `training.device` | `cuda` | GPUなら`cuda`、CPUなら`cpu` |
| `training.cuda_visible_devices` | `"0"` | 使用するGPU番号。文字列で指定 |
| `training.max_parallel` | `2` | 同時に学習する「手法×Seed」の数 |
| `training.rollout_envs` | `8` | 1つの学習プロセスで並列に動かす環境数 |
| `logging.backend` | `tensorboard` | `tensorboard` / `wandb` / `both` |
| `evaluation.episodes` | `500` | 1モデル・1環境条件当たりの推論回数 |
| `evaluation.seed` | `9999` | 推論時の乱数Seed |
| `evaluation.environments` | 3条件すべて | 推論する環境条件 |
| `evaluation.gif.episodes_per_run` | `1` | 1モデル・1環境条件当たりのGIF保存本数。`0`で保存なし |

手法は次のIDで指定します。例えばCOPAとw/o VIだけを比較する場合は、`methods: [copa, copa_without_vi]`にします。

| 手法 | Config・コマンドでのID |
|---|---|
| COPA | `copa` |
| COPA w/o VI | `copa_without_vi` |
| AQMIX | `aqmix` |
| AQMIXFULL | `aqmix_full` |

**学習Seedを3つ指定すると、同じ手法を独立に3回学習します。** 4手法×3Seedなら学習ジョブは12個です。`total_steps`は各ジョブ内の全並列環境を合わせた数で、環境数を掛ける必要はありません。公開コードは完全なロールアウト単位で処理するため、実際のステップ数は指定値をわずかに下回る場合があります。

学習率などを変える場合は`training.parameters`を編集します。例は`parameters: {lr: 0.0003, vi_lambda: 0.001}`です。実際に使われた設定は各学習結果の`effective_config.yaml`で確認できます。

### 学習を実行する

```bash
# 学習を開始せず、読み込まれる設定を確認
bash scripts/train.sh --config configs/experiment.yaml --dry-run

# 変更した設定で学習
bash scripts/train.sh --config configs/experiment.yaml --output results/comparison
```

初期設定ではGPUで最大2ジョブを同時実行し、残りは順番に開始します。各学習のログは`results/comparison/console/`に保存されます。

### 学習の進捗と残り時間を見る

`train.sh`を実行したターミナルに、全体の進捗と実行中の各「手法×Seed」のプログレスバーを自動表示します。単一の学習でも同じ表示です。

- `ALL`：待機中のジョブも含む全環境ステップの進捗。
- 各ジョブ：手法・Seed、進捗率、環境ステップ数、経過時間、処理速度、残り時間（`ETA`）。
- 全体の`ETA`・`Estimated finish`：現在の並列数と実行順を使い、待機ジョブも含めた残り時間・終了見込み（JST）。

最初は`starting`／`measuring`、学習更新前のデータ収集中は`warming_up`と表示します。ロールアウト完了時と学習更新時に進捗を取得し、更新時の記録は最大1秒に1回に抑えます。収集中の速さを学習全体へ当てはめず、学習更新開始後の直近最大20回の進捗記録から速度を計算します。

まだ速度を測定していないジョブは同じ手法の速度、未計測の手法は他手法の速度で暫定推定します。他手法の速度を代用した場合は`provisional`を付けます。初期化や学習負荷の変化で見込みは変わるため、ETAは目安です。

ステップが100%でもモデル保存などが残っている間は`finalizing`となり、正常終了後に`COMPLETED`になります。失敗・中断時は終了見込みを表示しません。進捗とETAは`processes.json`の`progress`にも保存します。

通常のターミナルでは同じ場所のバーを更新し、ファイルへのリダイレクトなどでは改行形式の出力に切り替えます。表示方法を固定する場合は、学習コマンドに`--progress plain`（改行形式）または`--progress off`（進捗表示なし）を追加してください。TensorBoard／W&Bの選択にかかわらず利用できます。

### 今回だけ手法・Seedを変える

YAMLを変更せず、今回だけ手法やSeedを変えることもできます。

```bash
bash scripts/train.sh --config configs/experiment.yaml \
  --methods copa --seeds 2000 2001 2002 \
  --output results/copa-new-seeds
```

コマンドラインで指定した値がYAMLより優先されます。実験作成時に設定と実行コードのコピーを保存するため、その後YAMLを編集しても既存実験の設定は変わりません。

## 3. 学習曲線を表示・保存する

### TensorBoardを使う

使用する学習Configを`logging.backend: tensorboard`にします。学習と並行して、別ターミナルから表示できます。

```bash
bash scripts/tensorboard.sh results/comparison
```

<http://localhost:6006>で、手法・Seedごとの曲線を確認します。

### W&Bを使う／両方を使う

使用する学習Configの`logging`を次のように設定します。

```yaml
logging:
  backend: wandb           # tensorboard / wandb / both
  wandb:
    project: marl-copa
    entity: null           # 指定する場合はアカウント名・チーム名
    mode: online           # online / offline
```

Webで確認する場合は、最初に認証してから学習を開始します。

```bash
wandb login
```

W&Bの`marl-copa`プロジェクトに、1手法・1Seedにつき1 Runができます。同じ実験のRunはGroupでまとめられ、横軸は`env_steps`です。`backend: both`ならTensorBoardにも同時記録します。`mode: offline`はローカルへの保存のみで、Webにはリアルタイム反映されません。

### 曲線の読み方と図の保存

| 指標 | 内容 |
|---|---|
| `reward` | 直近最大100学習エピソードの平均チーム報酬 |
| `q_loss` | Q値の学習損失 |
| `vi` | VI損失。VIを使う手法のみ |
| `grad_norm` | 勾配ノルム |

指標名・値・記録する環境ステップはTensorBoardとW&Bで共通です。手法に存在しない指標は表示されません。学習中の`reward`には探索が含まれるため、後述の推論性能とは区別してください。推論時の評価結果はCSV・JSONに保存し、TensorBoard／W&Bへは自動送信しません。

学習終了後、共有・比較用の図を保存します。

```bash
bash scripts/plot.sh --experiment results/comparison

# 平滑化せずに描画する場合
bash scripts/plot.sh --experiment results/comparison --smoothing-window 1
```

`results/comparison/analysis/`にPDF・PNGと数値CSVを保存します。既定では曲線の表示を平滑化しますが、CSVは平滑化前の値です。平均曲線の帯は学習Seed間の標準偏差です。W&Bだけを選んだ場合も共通の`metrics.csv`が残るため、このコマンドで図を作れます。同じ保存先で描画し直すと図を更新します。

## 4. 推論・定量評価・GIFを実行する

学習が完了した実験ディレクトリを`--experiment`に指定します。保存済みモデルを使って行動を選び、学習更新は行いません。探索率は0で、COPA系ではCoachの平均戦略を使います。

### 評価する環境を選ぶ

| `--environments`に指定する名前 | 条件 |
|---|---|
| `training_distribution` | 学習時と同じ人数条件。エピソードごとに2・3・4人を循環 |
| `five_agents` | 学習時より多い5エージェント |
| `six_agents` | 学習時より多い6エージェント |

各条件は1エピソード145ステップです。エピソード途中で人数が増減する条件は標準評価の対象に含めていません。

### 4手法・3Seedを各50エピソード評価する

「2. 学習条件を変えて比較する」の初期設定で学習したモデルを使う例です。

```bash
EXPERIMENT=results/comparison
EVALUATION="$EXPERIMENT/evaluation/50episodes"

bash scripts/evaluate.sh --experiment "$EXPERIMENT" \
  --seeds 1000 1001 1003 --environments five_agents \
  --episodes 50 --gifs-per-run 0 --output "$EVALUATION"
```

1手法につき3Seed×50＝150エピソード、4手法合計で600エピソードを評価します。推論結果と集計CSVは`results/comparison/evaluation/50episodes/`に保存されます。COPAだけを評価する場合は`--methods copa`を追加してください。

| よく変更する引数 | 例・意味 |
|---|---|
| `--methods` | `--methods copa copa_without_vi`で2手法に限定 |
| `--seeds` | **学習済みの**Seedを選択 |
| `--environments` | `--environments five_agents six_agents`のように複数指定可能 |
| `--episodes` | 1モデル・1環境条件当たりの推論回数 |
| `--eval-seed` | 評価時の乱数Seedを変更。学習済みモデルの選択とは別 |
| `--gifs-per-run` | `1`なら各モデル・各環境条件の先頭1エピソードをGIF保存。`0`で保存なし |
| `--fps` | GIFの再生速度。既定は12 fps |
| `--device` | `--device cpu`でGPU学習済みモデルもCPUで推論 |
| `--output` | 評価結果の保存先。既存ディレクトリは上書きしない |

手法・Seedを省略すると完了済みモデルを選択します。それ以外の未指定項目には、**その実験に保存された評価Config**を使います。初期の通常Configで引数を省略すると、12モデル×3環境×500＝18,000エピソードと36本のGIFになります。まず上のように回数と対象を明示して確認してください。

評価結果から比較図も作れます。

```bash
bash scripts/plot.sh --experiment results/comparison \
  --evaluation results/comparison/evaluation/50episodes
```

`analysis/evaluation_comparison.png`・`.pdf`・`.csv`を保存します。誤差棒は各学習Seedの平均性能の間の標準偏差です。

## 5. 評価ログから方策性能を読む・再集計する

### 何を数えているか

回数は、**チーム全体の1エピソード当たりの合計**です。

| 指標名 | 内容 |
|---|---|
| `resource_pickups` | Resource pick。空手のエージェントがResourceを取得した回数 |
| `resource_deliveries` | Resource collect。ResourceをHomeへ届けた回数 |
| `defense_successes` | Defense成功。侵入者を捕獲した回数 |
| `defense_failures` | Defense失敗。侵入者にHomeへ侵入された回数 |
| `undiscounted_team_return` | 145ステップのチーム報酬の合計。割引なし |

Defense成功率は`捕獲数 / (捕獲数 + Home侵入数)`です。エピソード終了時の未解決の侵入者は分母に含めず、分母が0の場合は欠損値にします。

### 平均・標準偏差を見る

推論が完了すると集計も自動で行われます。まず評価先の`method_episode_summary.csv`を開いてください。各行は「手法×環境条件×指標」です。

| 列 | 3Seed×50エピソードの場合の読み方 |
|---|---|
| `n_seeds` / `total_episodes` | `3` / `150`になっているか確認 |
| `min_episodes_per_seed` / `max_episodes_per_seed` | どちらも`50`ならSeedごとの評価数が揃っている |
| `mean` | 全150エピソードの平均 |
| `std_across_episodes_ddof0` | 全150エピソード間の標準偏差 |
| `mean_of_seed_means` | 各Seedの50エピソード平均を求め、その3つを平均 |
| `std_across_seed_means_ddof0` | その3つのSeed平均の間の標準偏差 |

Resource pick・collect・Defenseの「エピソード平均±標準偏差」には、`mean`と`std_across_episodes_ddof0`を使います。学習Seedによる安定性には`std_across_seed_means_ddof0`を使います。Seedごとのエピソード数が等しい場合、2種類の平均は一致します。

標準偏差はすべて母標準偏差（ddof=0）で、標準誤差や信頼区間とは異なります。環境条件は混ぜずに集計します。Defense成功率と、Seed平均を基準にした集計は`method_summary.csv`で確認できます。成功率は各Seed内の全エピソードの捕獲・侵入数を合算して計算し、それをSeed間で平均します。

### 保存済みログを再集計する

モデルや環境を読み込まず、既存の`task_metrics.csv`から計算し直せます。例えばCOPAだけを取り出す場合は次です。

```bash
bash scripts/summarize.sh \
  --evaluation results/comparison/evaluation/50episodes --methods copa
```

元のログを残したまま、評価先の`statistics/`に集計CSVを保存し、取得・回収・Defense成功回数の平均±標準偏差をターミナルにも表示します。全手法を集計する場合は`--methods copa`を外します。`--seeds`、`--environments`での絞り込みも可能です。

CSVだけを別の場所にコピーした場合は、`--evaluation`の代わりに`--input`を指定します。

```bash
bash scripts/summarize.sh \
  --input results/comparison/evaluation/50episodes/task_metrics.csv \
  --output results/comparison/statistics
```

## 6. 結果はどこに保存されるか

上の通常実験では、主に次のファイルを使います。

```text
results/comparison/
  requested_config.yaml            実験に保存された設定
  processes.json                   各学習ジョブの実行状態
  console/                         手法・Seed別の実行ログ
  runs/<手法>/seed<Seed>/
    effective_config.yaml          実際に学習へ使った設定
    metrics.csv                    学習曲線の数値ログ
    checkpoints/                   保存モデル
    tensorboard/                   TensorBoardを選んだ場合
    wandb/                         W&Bを選んだ場合
    completed.json                 学習の正常終了時に作成
  analysis/                        PDF・PNG・CSVの比較図
  evaluation/50episodes/            推論・評価結果
    task_metrics.csv               エピソードごとのチーム性能
    agent_metrics.csv              エージェント別・色別の取得・回収数など
    events.csv                     イベントの発生ステップ・種類・担当
    seed_summary.csv               学習Seedごとの平均性能
    method_summary.csv             Seed平均を基準にした手法別集計
    method_episode_summary.csv     エピソード平均・標準偏差を含む手法別集計
    settings.json / summary.json   評価条件・結果の記録
    *.gif                          GIF保存を有効にした場合
    statistics/                    summarize.shで再集計した場合
```

`--output`を省略した場合、学習は`results/<実験名>-日時/`、推論は`<実験>/evaluation/eval-日時/`へ保存します。実際の保存先は実行時の表示で確認できます。`plot.sh`の既定保存先は`<実験>/analysis/`です。

## 7. 終了・再実行・困ったとき

| 状況 | 操作・確認先 |
|---|---|
| 学習が正常に終わったか確認したい | `processes.json`が`completed`で、各ジョブに`completed.json`があることを確認 |
| 学習ログを詳しく見たい | `console/<手法>-seed<Seed>.log`を開く |
| `Address already in use`／`Port 6006 is in use`と表示される | 例：`bash scripts/tensorboard.sh results/tutorial --port 6007`で別ポートを使い、`http://localhost:6007`を開く。リモート接続では6007を転送 |
| 学習を止めたい | 学習を実行しているターミナルでCtrl+C。動作中のジョブを止め、待機中のジョブも開始しない |
| 中断した学習をやり直したい | 新しい`--output`で再実行。中断位置からの学習再開には未対応 |
| 保存先が存在するというエラーになる | 学習・推論には新しい保存先を指定。評価だけやり直すなら評価先だけを変更 |
| `No completed runs`などになる | 学習の完了と実験パスを確認。指定した手法・Seedがその実験で学習済みか確認 |
| YAMLを編集したのに評価条件が変わらない | 既存実験は保存済みConfigを使う。今回の評価は`--episodes`等で指定 |
| コマンドの全引数を調べたい | 例：`bash scripts/evaluate.sh --help`。学習・描画・再集計も`--help`に対応 |
