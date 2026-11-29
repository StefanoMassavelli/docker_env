#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

require_code
require_docker
require_image
require_container

if [[ "$(docker container inspect --format '{{.State.Running}}' "$COPA_CONTAINER")" == true ]]; then
  exec docker exec -it -w "$COPA_WORKDIR" "$COPA_CONTAINER" bash
else
  exec docker start -ai "$COPA_CONTAINER"
fi
