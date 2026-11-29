#!/usr/bin/env bash
# Exercise the CUDA kernel from a disposable GPU-enabled container.
# No toolkit checkout is needed, but the image must already exist.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
require_docker
require_image

docker run --rm -i --gpus all "$COPA_IMAGE" python3 - <<'PYGPU'
import json
import torch

assert torch.__version__ == '2.7.1+cu128', torch.__version__
assert torch.version.cuda == '12.8', torch.version.cuda
assert torch.cuda.is_available(), 'CUDA unavailable: check host driver and NVIDIA Container Toolkit'
a = torch.randn((128, 128), device='cuda')
b = a @ a.T
torch.cuda.synchronize()
assert bool(torch.isfinite(b).all()), 'CUDA matrix multiplication failed'
print(json.dumps({
    'status': 'passed',
    'gpu': torch.cuda.get_device_name(0),
    'compute_capability': '.'.join(map(str, torch.cuda.get_device_capability(0))),
    'torch': torch.__version__,
    'pytorch_cuda': torch.version.cuda,
    'cuda_matrix_multiply': 'passed'
}, indent=2))
PYGPU
