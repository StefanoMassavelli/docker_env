# COPA実験ツールキット RTX 50系対応 Docker スクリプト

## このZIPが対応するプロジェクト

添付された `docker.zip` の構成に対応します。これはGitHubのオリジナル `Cranial-XIX/marl-copa` 単体ではなく、
`src/marl-copa` 内に `configs/`, `scripts/`, `support/`, `copa/`, `requirements-training.txt`,
`requirements-logging.txt` を持つ実験ツールキット向けのDockerラッパーです。**ソースコードは含まれません**。
DockerスクリプトがGitHubからコードをcloneすることもありません。

## ファイル配置

```text
<project-root>/
  .dockerignore             ← 今回追加（元のdocker.zipには無い）
  README_RTX50_SETUP.md
  docker/
    Dockerfile             ← CUDA 12.8.1, Ubuntu 22.04, Python 3.10
    constraints-rtx50.txt ← 必須バージョンを保持
    common.sh              ← 新しいimage/container名
    build.sh
    run.sh
    start.sh
    gpu_check.sh           ← 一時コンテナでGPU実演算
    smoke_test.sh          ← 既存の総合チェック
    check_environment.py
    README.md
    tests/test_docker.py
  src/marl-copa/           ← 既存のツールキット一式を自分で配置
```

## 手順

1. RTX 50系を搭載したLinux PCに、Docker, NVIDIA Driver, NVIDIA Container Toolkitを設定する。
2. ZIPを**既存のツールキットのプロジェクトルート**へ展開する。または新しいプロジェクトルートを作って、そこへZIPを展開してから、既存ツールキットの`src/marl-copa/`をコピーする。
3. ツールキットの依存定義が新しいPython/PyTorchに合うか確認する。
4. ホストPCのターミナルで次を実行する。

```bash
cd <project-root>
nvidia-smi
bash docker/build.sh
bash docker/gpu_check.sh
bash docker/run.sh
```

コンテナ起動中は別のホストターミナルで以下を実行：

```bash
cd <project-root>
bash docker/smoke_test.sh
```

再接続・再起動：

```bash
bash docker/start.sh
```

既存の研究環境を守るため、imageは `copa_lab_rtx50:cu128`、containerは `copa_lab_rtx50` にしました。
`run.sh`は同名のコンテナが存在すると停止し、勝手に削除しません。

## GPU・依存関係の確認

- CUDAイメージ: `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`
- PyTorch: `2.7.1+cu128` / torchvision: `0.22.1+cu128`
- Python: 3.10 (Ubuntu 22.04標準)
- MPE互換用: numpy 1.23.5, gym 0.10.8, pyglet 1.3.2
- NVIDIAドライバはコンテナのDockerfileでインストールしません。**ホストに必要です**。

`requirements-training.txt`などで `torch==1.13.1` 等を固定している場合は、
`constraints-rtx50.txt`との矛盾でDockerビルドが止まります。これは意図した挙動です。
ソース側の要求を確認し、必要な部分を明示的にアップデートしてください。
`torch.load()` の `weights_only` デフォルト変更など、PyTorch 2.x でのコード側調整は別途必要な場合があります。

## ラッパーテスト (Docker/GPUは不要)

```bash
python3 -B -m unittest discover -s docker/tests -v
```

## 信頼できる公式情報

- PyTorch 2.7.1 cu128: https://pytorch.org/get-started/previous-versions/
- PyTorch 2.7 Blackwell対応: https://pytorch.org/blog/pytorch-2-7/
- NVIDIA CUDA/cuDNN Docker base: https://developer.nvidia.com/cuda/cuda-x-libraries/cudnn
- NVIDIA Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html
- 元のCOPA公開実装: https://github.com/Cranial-XIX/marl-copa
- CUDA 12.8.1 driver note: https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html

## 検証範囲

この配布物はスクリプト構文チェックと、Docker CLIのモックに対するラッパーのユニットテストを実施しています。
実機のDockerビルド、GPU CUDA実演算、学習完走までは検証していません。
