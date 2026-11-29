# RTX 50 (Blackwell) runtime for the COPA *toolkit* in ../src/marl-copa.
# Build context = project root, not docker/.
# Build-time source copies are restricted to requirement files (see .dockerignore).
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    LIBGL_ALWAYS_SOFTWARE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git wget curl \
    python3 python3-pip python3-dev \
    build-essential pkg-config \
    libgl1 libglu1-mesa-dev libglib2.0-0 \
    libx11-6 libxext6 libxrender1 libsm6 \
    xvfb xauth \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 22.04: Python 3.10. Keep legacy setup tooling for Gym 0.10.8.
RUN python3 -m pip install --no-cache-dir --upgrade \
    'pip==23.3.2' 'setuptools==65.5.1' 'wheel==0.41.3'

# Legacy MPE and the toolkit's 2021-style helpers use NumPy <1.24,
# Gym 0.10.8, and pyglet 1.3.2. Do not upgrade these unilaterally.
RUN python3 -m pip install --no-cache-dir \
    'numpy==1.23.5' \
    'gym==0.10.8' \
    'pyglet==1.3.2' \
    'six==1.16.0' \
    'numpy-stl==3.1.1' \
    'opencv-python-headless==4.8.1.78' \
    'tqdm==4.66.5' \
    'protobuf==3.20.3'

# The official PyTorch 2.7.1 cu128 wheel supports Blackwell (sm_120).
# Use RELEASE builds, not nightly. The correct GPU driver is on the host.
RUN python3 -m pip install --no-cache-dir \
    'torch==2.7.1' 'torchvision==0.22.1' \
    --index-url https://download.pytorch.org/whl/cu128

# The host toolkit is bind-mounted at runtime. Only its pinned dependency
# declarations are supplied at build time, never the COPA source code.
COPY src/marl-copa/requirements-training.txt \
     src/marl-copa/requirements-logging.txt /tmp/copa-requirements/
COPY docker/constraints-rtx50.txt /tmp/copa-constraints.txt

# Constraint file prevents the toolkit from silently replacing cu128 torch
# with an old, incompatible CUDA/CPU build. If pinned requirements conflict,
# fail the build: update the toolkit's requirements intentionally instead.
RUN python3 -m pip install --no-cache-dir \
        -r /tmp/copa-requirements/requirements-training.txt \
        -c /tmp/copa-constraints.txt \
    && python3 -m pip check \
    && python3 -c "import torch; assert torch.__version__ == '2.7.1+cu128', torch.__version__; assert torch.version.cuda == '12.8', torch.version.cuda"

WORKDIR /root/marl-copa
CMD ["bash"]
