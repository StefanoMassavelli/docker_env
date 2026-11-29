#!/usr/bin/env bash
# Shared fixed layout. Edit image/container names here if needed.
set -euo pipefail

readonly COPA_DOCKER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly COPA_PROJECT_ROOT="$(cd -- "$COPA_DOCKER_DIR/.." && pwd -P)"
readonly COPA_CODE_DIR="$COPA_PROJECT_ROOT/src/marl-copa"
readonly COPA_WORKDIR="/root/marl-copa"
readonly COPA_IMAGE="copa_lab_rtx50:cu128"
readonly COPA_CONTAINER="copa_lab_rtx50"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

require_code() {
  local name
  for name in requirements-training.txt requirements-logging.txt \
      configs/smoke.yaml configs/experiment.yaml \
      scripts/train.sh scripts/evaluate.sh scripts/plot.sh \
      support/__main__.py copa/main.py copa/UPSTREAM.json copa/test.npy \
      copa/multiagent-particle-envs/multiagent/core.py; do
    if [[ ! -f "$COPA_CODE_DIR/$name" ]]; then
      fail "Place the complete toolkit checkout in src/marl-copa/ (missing: $name). Expected configs/, scripts/, support/, and copa/. No code is downloaded automatically."
    fi
  done
}

require_docker() {
  command -v docker >/dev/null 2>&1 || fail "Docker is not installed or not on PATH. Run this script on the Docker host."
  docker info >/dev/null 2>&1 || fail "Cannot access the Docker daemon. Check Docker is running and your user can access it."
}

require_image() {
  docker image inspect "$COPA_IMAGE" >/dev/null 2>&1 || fail "Image '$COPA_IMAGE' is missing. Run: bash docker/build.sh"
}

require_container() {
  docker container inspect "$COPA_CONTAINER" >/dev/null 2>&1 || fail "Container '$COPA_CONTAINER' is missing. Run: bash docker/run.sh"
  local mount_source workdir image_id expected_image_id
  mount_source="$(docker container inspect --format '{{range .Mounts}}{{if eq .Destination "/root/marl-copa"}}{{.Source}}{{end}}{{end}}' "$COPA_CONTAINER")"
  workdir="$(docker container inspect --format '{{.Config.WorkingDir}}' "$COPA_CONTAINER")"
  image_id="$(docker container inspect --format '{{.Image}}' "$COPA_CONTAINER")"
  expected_image_id="$(docker image inspect --format '{{.Id}}' "$COPA_IMAGE")"
  [[ "$mount_source" == "$COPA_CODE_DIR" ]] || fail "Container '$COPA_CONTAINER' mounts a different code directory. Recreate it with docker/run.sh for this project."
  [[ "$workdir" == "$COPA_WORKDIR" ]] || fail "Container '$COPA_CONTAINER' has a different working directory. Recreate it with docker/run.sh."
  [[ "$image_id" == "$expected_image_id" ]] || fail "Container '$COPA_CONTAINER' uses an older or different image. Recreate the container after rebuilding; src/marl-copa/ remains on the host."
}
