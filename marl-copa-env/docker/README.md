# Docker environment for the COPA toolkit (RTX 50 / cu128)

[English](#english) | [日本語](#japanese)

<a id="english"></a>

Use the fixed directory layout below. Place the complete existing COPA experiment
toolkit in `src/marl-copa/` yourself. The Docker scripts do not download source code.

```text
copa_toolkit_rtx50/
  .dockerignore
  docker/
    Dockerfile
    constraints-rtx50.txt
    build.sh
    run.sh
    start.sh
    smoke_test.sh
    gpu_check.sh
    common.sh
    check_environment.py
    README.md
    tests/
  src/
    marl-copa/
      README.md
      requirements-training.txt
      requirements-logging.txt
      configs/
      scripts/
      support/
      copa/
```

Use a Linux Docker host with a compatible NVIDIA GPU driver and NVIDIA Container
Toolkit. The image supplies CUDA 12.8.1, Python 3.10, PyTorch 2.7.1 (cu128), and the pinned
dependencies used by the toolkit. The RTX 50-specific constraints file makes the build fail if the toolkit pins incompatible versions; it never silently downgrades the CUDA build of PyTorch. The build downloads the base image and Python packages from the internet. No source code is copied into the image; only the two project requirements files and the local constraints file are copied for dependency installation.

From the outer directory containing `docker/` and `src/`, run on the **host**:

```bash
bash docker/build.sh
bash docker/gpu_check.sh
bash docker/run.sh
```

The image is `copa_lab_rtx50:cu128` and the container is `copa_lab_rtx50`. These names are
defined together in `docker/common.sh`. Scripts resolve paths relative to their
own location, so no workspace path configuration is needed. Keep `.dockerignore`
in the outer directory when copying this Docker setup to another machine.

Inside the container, the working directory is `/root/marl-copa`. It is a writable
bind mount of the host's `src/marl-copa/`; edits and `results/` remain there.
The default container user is root, so newly created host files are owned by root.

While the container is running, open another **host** terminal and check it:

```bash
bash docker/smoke_test.sh
```

The check verifies dependency versions, CUDA tensor calculations, the bundled
upstream code, stepping and 700×700 rendering in all three environments, GIF
encoding, TensorBoard events, and W&B offline recording. It starts no training
and sends no evaluation or logging data to W&B.

Inside the **container**, try the normal project commands:

```bash
bash scripts/train.sh --config configs/smoke.yaml --output results/docker-check
bash scripts/evaluate.sh --experiment results/docker-check \
  --environments five_agents --episodes 1 --gifs-per-run 1
bash scripts/plot.sh --experiment results/docker-check
```

Use a new output directory when repeating training. See `src/marl-copa/README.md`
on the host for full training and evaluation instructions.

To reconnect or restart a stopped container, run on the **host**:

```bash
bash docker/start.sh
```

To view learning curves, open another container terminal via `start.sh`, then run:

```bash
bash scripts/tensorboard.sh results/docker-check
```

Open `http://localhost:6006` on the host. Linux host networking is enabled. If the
port is busy, add `--port 6007` and open `http://localhost:6007`. GIF rendering uses
Xvfb inside the container; host DISPLAY/Xauthority forwarding is not needed.
W&B online use requires `wandb login` inside the container.

Code edits need no image rebuild. Changes to requirements or Dockerfile require
rebuilding the image and recreating the container. `start.sh` checks the code
mount and image ID, and stops if an existing container belongs to a different
directory or an older image. The scripts never delete or recreate containers
automatically. Files under `src/marl-copa/` remain on the host; files stored only
in the container, including login credentials, must be handled before recreation.

To test the wrapper scripts without a Docker daemon:

```bash
python3 -B -m unittest discover -s docker/tests -v
```

These tests check generated Docker arguments and failure cases using a fake
Docker CLI. Actual image builds and GPU passthrough must also be checked on the Docker host with `build.sh`, `gpu_check.sh`, and `smoke_test.sh`.

---

<a id="japanese"></a>

# COPAツールキット用Docker環境（RTX 50系・CUDA 12.8）

[English](#english) | [日本語](#japanese)

上記の固定構成で、既存のCOPA実験ツールキット全体を`src/marl-copa/`へ配置してください。
Dockerのスクリプトがコードをダウンロードする処理はありません。
`src/marl-copa/`直下には`configs/`・`scripts/`・`support/`・`copa/`が必要です。

ホストPCはLinuxを対象とし、対応するNVIDIA GPUドライバ、Docker、NVIDIA Container
Toolkitを準備してください。イメージにはCUDA 12.8.1・Python 3.10・PyTorch 2.7.1 (cu128)と、
ツールキットに合わせた依存をインストールします。ベースイメージとパッケージの取得には
インターネット接続が必要です。イメージへコピーするプロジェクト側のファイルは依存定義2つだけです（加えてDocker側の制約ファイル）。

`docker/`と`src/`がある外側のディレクトリで、**ホストPC側**から実行します。

```bash
bash docker/build.sh
bash docker/gpu_check.sh
bash docker/run.sh
```

イメージ名は`copa_lab_rtx50:cu128`、コンテナ名は`copa_lab_rtx50`です。
名前は`docker/common.sh`にまとめています。作業パスの設定は不要で、スクリプト自身の位置から
固定配置先を求めます。このDocker一式を移動する場合は、外側の`.dockerignore`も含めてください。

コンテナ内の作業ディレクトリは`/root/marl-copa`です。ホスト側の`src/marl-copa/`を
読み書き可能でマウントするため、編集内容と`results/`はPC側に残ります。
既定の実行ユーザーはrootなので、新しく作るホスト側のファイルの所有者もrootになります。

起動中に別の**ホストPC側ターミナル**を開き、動作確認します。

```bash
bash docker/smoke_test.sh
```

依存バージョン、CUDAのテンソル計算、同梱公開コードの一致、3環境でのstepと700×700の描画、
GIF保存、TensorBoardイベント、W&B offline記録を確認します。
学習は開始せず、W&Bへの外部送信も行いません。

**コンテナ内**では現在のプロジェクトと同じコマンドを使います。

```bash
bash scripts/train.sh --config configs/smoke.yaml --output results/docker-check
bash scripts/evaluate.sh --experiment results/docker-check \
  --environments five_agents --episodes 1 --gifs-per-run 1
bash scripts/plot.sh --experiment results/docker-check
```

学習をやり直す際は新しい保存先を指定してください。詳しい操作は、ホスト側の
`src/marl-copa/README.md`を参照してください。

再接続・停止済みコンテナの再起動は、**ホストPC側**で実行します。

```bash
bash docker/start.sh
```

学習曲線を見る場合は、別ターミナルから`start.sh`で接続し、コンテナ内で実行します。

```bash
bash scripts/tensorboard.sh results/docker-check
```

ホストPCで`http://localhost:6006`を開きます。Linuxのhostネットワークを使用します。
使用中なら`--port 6007`を追加し、`http://localhost:6007`を開いてください。
GIFにはコンテナ内のXvfbを使うため、ホストのDISPLAY・Xauthorityの転送は不要です。
W&B onlineを使う場合は、コンテナ内で`wandb login`を行います。

コードの編集だけならイメージの再ビルドは不要です。依存定義やDockerfileを変更した場合は、
イメージを再ビルドし、コンテナを再作成します。`start.sh`はマウント先とイメージIDを確認し、
別の作業フォルダや古いイメージのコンテナなら停止して説明します。
スクリプトがコンテナを自動削除・再作成することはありません。`src/marl-copa/`のデータは
ホストに残りますが、認証情報などコンテナ内だけのファイルは再作成前に扱いを確認してください。

Dockerデーモンを使わない起動スクリプトの検証は、次で実行できます。

```bash
python3 -B -m unittest discover -s docker/tests -v
```

このテストは代替Docker CLIで引数と異常系を確認します。
実際のイメージビルドとGPU接続は、ホストPCで`build.sh`・`smoke_test.sh`により確認してください。


## RTX 50-specific caveats / RTX 50系特有の注意

- This ZIP is a **Docker overlay** for the supplied experiment **toolkit**, not a copy of the upstream COPA repository. The source checkout must already exist in `src/marl-copa/` with `configs/`, `scripts/`, `support/` and `copa/`. It is not downloaded automatically.  
  このZIPにはCOPA研究コード本体は含まれません。既存のツールキットが必要です。
- The project-root `.dockerignore` is included in this archive because it was not part of the uploaded `docker.zip`. It is required by `build.sh`. / `.dockerignore`を追加しています。
- Do not use `sh build.sh`: Ubuntu's `sh` is usually `dash` and does not support `pipefail`. Use **`bash build.sh`**. / `sh`ではなく`bash`を使用してください。
- `requirements-training.txt` / `requirements-logging.txt` may have incompatible legacy package pins. The `constraints-rtx50.txt` file makes mismatches fail at build time, rather than silently replacing cu128 PyTorch. This is deliberate; edit the project's requirements *explicitly* only after checking dependencies.
- `torch.load` changed defaults starting in PyTorch 2.6 (`weights_only=True`). Older checkpoint loading code might need adjustments for **trusted** checkpoints. No security-weakening global override is set here.
- CUDA in the container is **not** the host driver. On the host run `nvidia-smi` and verify that NVIDIA Container Toolkit can pass through the GPU. The image is based on NVIDIA's CUDA 12.8.1 + cuDNN devel Ubuntu 22.04 image.
- These wrapper unit tests are not proof that the original 2021 training code runs unchanged on PyTorch 2.7.1. First run `gpu_check.sh`, then `smoke_test.sh`, then a short training/evaluation.
- Default image `copa_lab_rtx50:cu128`, default container `copa_lab_rtx50`: the CUDA 11.7 environment stays separate.
