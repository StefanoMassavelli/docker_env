# COPA project environment

[English](#english) | [日本語](#japanese)

<a id="english"></a>

This folder contains the Docker setup and the complete COPA toolkit. Source code
is already placed in the expected location; no clone or path configuration is
needed. Git repository metadata, experiment outputs, and Docker images are not
included in this package.

```text
project-env/
  .dockerignore
  README.md
  docker/
  src/
    marl-copa/
```

Extract `project-env.zip` on a Linux host with Docker, a compatible NVIDIA GPU
driver, and NVIDIA Container Toolkit. Keep the entire extracted folder together,
including the hidden `.dockerignore` file. The image build needs internet access
to download the base image and dependencies.

From a **host terminal**, run:

```bash
cd project-env
bash docker/build.sh
bash docker/run.sh
```

While the container is running, open another **host terminal**, enter the same
`project-env` directory, and check the environment:

```bash
bash docker/smoke_test.sh
```

Inside the **container**, the working directory is `/root/marl-copa`. Start with:

```bash
bash scripts/train.sh --config configs/smoke.yaml --output results/docker-check
```

The host folder `src/marl-copa/` is mounted there. Code changes and experiment
outputs remain on the host. To reconnect or restart the container, run
`bash docker/start.sh` from the host's `project-env` directory.

- [Docker setup and checks](docker/README.md)
- [Training, inference, evaluation, GIFs, and logging](src/marl-copa/README.md)

---

<a id="japanese"></a>

# COPA実験環境

[English](#english) | [日本語](#japanese)

Docker関連ファイルとCOPAツールキットを、上記の想定配置にまとめています。
コードは配置済みなので、cloneや作業パスの設定は不要です。
Git管理情報・実験結果・Dockerイメージは、このパッケージには含めていません。

LinuxホストPCにDocker、対応するNVIDIA GPUドライバ、NVIDIA Container Toolkitを
準備し、`project-env.zip`を展開してください。隠しファイルの`.dockerignore`も含めて、
フォルダ全体を一緒に移動してください。ビルドには、ベースイメージと依存パッケージを
取得するためのインターネット接続が必要です。

**ホストPC側**で実行します。

```bash
cd project-env
bash docker/build.sh
bash docker/run.sh
```

コンテナ起動中に別の**ホストPC側ターミナル**を開き、同じ`project-env`へ移動して
動作確認します。

```bash
bash docker/smoke_test.sh
```

**コンテナ内**の作業場所は`/root/marl-copa`です。最初は短い動作確認用学習を実行できます。

```bash
bash scripts/train.sh --config configs/smoke.yaml --output results/docker-check
```

ホスト側の`src/marl-copa/`をマウントするため、コードの変更と実験結果はPC側に残ります。
再接続・再起動はホスト側の`project-env`から`bash docker/start.sh`で行います。

- [Dockerの構築と動作確認](docker/README.md)
- [学習・推論・評価・GIF・ログの操作](src/marl-copa/README.md)
