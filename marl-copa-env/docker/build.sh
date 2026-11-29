#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

require_code
[[ -f "$COPA_PROJECT_ROOT/.dockerignore" ]] || fail "Missing .dockerignore in the outer project directory. Keep it alongside docker/ and src/."
require_docker

echo "Building RTX 50 / CUDA 12.8 image: $COPA_IMAGE"
echo "Toolkit: $COPA_CODE_DIR (no source download or code changes)"
exec docker build -f "$SCRIPT_DIR/Dockerfile" -t "$COPA_IMAGE" "$COPA_PROJECT_ROOT"
