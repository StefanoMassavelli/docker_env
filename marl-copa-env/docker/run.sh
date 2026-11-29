#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

require_code
require_docker
require_image

if docker container inspect "$COPA_CONTAINER" >/dev/null 2>&1; then
  fail "Container '$COPA_CONTAINER' already exists. Use: bash docker/start.sh"
fi

# Linux host networking keeps the toolkit's localhost TensorBoard commands usable.
# No DISPLAY/Xauthority forwarding is needed: evaluate.sh uses Xvfb for GIFs.
ARGS=(
  --name "$COPA_CONTAINER"
  --gpus all
  --network host
  --shm-size=2g
  --mount "type=bind,src=$COPA_CODE_DIR,dst=$COPA_WORKDIR"
  -v /etc/localtime:/etc/localtime:ro
  -w "$COPA_WORKDIR"
)

echo "Creating and starting '$COPA_CONTAINER' ($COPA_IMAGE)"
echo "Code and results: src/marl-copa/ -> $COPA_WORKDIR"
exec docker run -it "${ARGS[@]}" "$COPA_IMAGE" bash
