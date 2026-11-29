#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

require_code
require_docker
require_image
require_container
[[ "$(docker container inspect --format '{{.State.Running}}' "$COPA_CONTAINER")" == true ]] || fail "Container '$COPA_CONTAINER' is stopped. Run: bash docker/start.sh"

# Send the checker over stdin: only src/marl-copa/ needs to be mounted.
exec docker exec -i -w "$COPA_WORKDIR" "$COPA_CONTAINER" \
  xvfb-run -a env LIBGL_ALWAYS_SOFTWARE=1 \
  python3 -B - --require-cuda < "$SCRIPT_DIR/check_environment.py"
