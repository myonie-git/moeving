#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage: build_sm80.sh --image REGISTRY/IMAGE:TAG [--allow-dirty] [--push] [--no-cache] [--dry-run]

Build the digest-bound A100/SM80 image. Formal images use an exact snapshot of
HEAD and ignore live worktree changes. --allow-dirty builds the live checkout
for local development and records that state in the image contract.
EOF
}

IMAGE=""
ALLOW_DIRTY=0
PUSH=0
NO_CACHE=0
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    --push) PUSH=1; shift ;;
    --no-cache) NO_CACHE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage; exit 2 ;;
  esac
done

[[ -n "$IMAGE" ]] || { usage; exit 2; }
IMAGE_TAIL="${IMAGE##*/}"
if [[ "$IMAGE_TAIL" != *:* ]]; then
  echo "image must contain an explicit immutable tag: $IMAGE" >&2
  exit 2
fi
if [[ "${IMAGE##*:}" == "latest" ]]; then
  echo "refusing mutable :latest image tag" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
DOCKERFILE="$SCRIPT_DIR/Dockerfile.sm80"

command -v docker >/dev/null || { echo "docker is required" >&2; exit 2; }
SOURCE_REVISION="$(git -C "$PROJECT_ROOT" rev-parse HEAD)"
SOURCE_STATUS="$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=all)"
WORKTREE_STATE="clean"
if [[ -n "$SOURCE_STATUS" ]]; then
  WORKTREE_STATE="dirty"
fi
SOURCE_STATE="clean"
if [[ "$ALLOW_DIRTY" -eq 1 ]]; then
  SOURCE_STATE="dirty"
fi
if [[ "$SOURCE_STATE" == "clean" ]]; then
  SOURCE_CREATED="$(git -C "$PROJECT_ROOT" show -s --format=%cI HEAD)"
else
  SOURCE_CREATED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi

printf 'SOURCE_REVISION=%s\n' "$SOURCE_REVISION"
printf 'SOURCE_STATE=%s\n' "$SOURCE_STATE"
printf 'WORKTREE_STATE=%s\n' "$WORKTREE_STATE"
if [[ "$SOURCE_STATE" == "clean" && "$WORKTREE_STATE" == "dirty" ]]; then
  printf 'WORKTREE_CHANGES=excluded_from_committed_snapshot\n'
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  if [[ "$SOURCE_STATE" == "clean" ]]; then
    printf 'BUILD_CONTEXT=%s\n' '<committed-git-archive>'
    printf 'DOCKERFILE=%s\n' '<committed-git-archive>/gpu_bench/moe_framework_compare/container/Dockerfile.sm80'
  else
    printf 'BUILD_CONTEXT=%s\n' "$PROJECT_ROOT"
    printf 'DOCKERFILE=%s\n' "$DOCKERFILE"
  fi
  exit 0
fi

# A formal image must be an exact function of SOURCE_REVISION. Building from
# the live checkout after checking `git status` leaves a time-of-check/time-of-
# use window in which later edits could enter an image still labeled clean.
# Export the registered commit and add only the checksum-verified, ignored
# source archives needed by the Dockerfile. Dirty development images remain
# explicitly bound to the live checkout and are rejected by formal runtime.
BUILD_CONTEXT="$PROJECT_ROOT"
BUILD_DOCKERFILE="$DOCKERFILE"
SNAPSHOT_ROOT=""
cleanup_snapshot() {
  if [[ -n "$SNAPSHOT_ROOT" ]]; then
    rm -rf -- "$SNAPSHOT_ROOT"
  fi
}
trap cleanup_snapshot EXIT
if [[ "$SOURCE_STATE" == "clean" ]]; then
  BUILD_SCRIPT_RELATIVE="gpu_bench/moe_framework_compare/container/build_sm80.sh"
  if ! git -C "$PROJECT_ROOT" diff --quiet "$SOURCE_REVISION" -- "$BUILD_SCRIPT_RELATIVE"; then
    echo "formal build wrapper differs from $SOURCE_REVISION; commit it or use --allow-dirty" >&2
    exit 2
  fi
  SNAPSHOT_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/moeving-sm80-context.XXXXXX")"
  git -C "$PROJECT_ROOT" archive "$SOURCE_REVISION" | tar -x -C "$SNAPSHOT_ROOT"
  SNAPSHOT_SCRIPT_DIR="$SNAPSHOT_ROOT/gpu_bench/moe_framework_compare/container"
  bash "$SNAPSHOT_SCRIPT_DIR/fetch_source_archives.sh" \
    --cache-dir "$SCRIPT_DIR/source-cache"
  SNAPSHOT_CACHE="$SNAPSHOT_ROOT/gpu_bench/moe_framework_compare/container/source-cache"
  mkdir -p "$SNAPSHOT_CACHE"
  cp -a "$SCRIPT_DIR/source-cache/"*.tar.gz "$SNAPSHOT_CACHE/"
  BUILD_CONTEXT="$SNAPSHOT_ROOT"
  BUILD_DOCKERFILE="$SNAPSHOT_ROOT/gpu_bench/moe_framework_compare/container/Dockerfile.sm80"
else
  bash "$SCRIPT_DIR/fetch_source_archives.sh"
fi

BASE_IMAGE="$(sed -n 's/^ARG BASE_IMAGE=//p' "$BUILD_DOCKERFILE" | head -n 1)"
if [[ ! "$BASE_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]]; then
  echo "snapshot Dockerfile has no digest-pinned BASE_IMAGE" >&2
  exit 2
fi

COMMAND=(
  docker build
  --platform linux/amd64
  --pull
  --file "$BUILD_DOCKERFILE"
  --tag "$IMAGE"
  --build-arg "SOURCE_REVISION=$SOURCE_REVISION"
  --build-arg "SOURCE_STATE=$SOURCE_STATE"
  --build-arg "SOURCE_CREATED=$SOURCE_CREATED"
)
if [[ "$NO_CACHE" -eq 1 ]]; then
  COMMAND+=(--no-cache)
fi
COMMAND+=("$BUILD_CONTEXT")

printf 'BUILD_CONTEXT=%s\n' "$BUILD_CONTEXT"
printf 'DOCKERFILE=%s\n' "$BUILD_DOCKERFILE"
printf 'BASE_IMAGE=%s\n' "$BASE_IMAGE"
printf 'COMMAND='
printf ' %q' "${COMMAND[@]}"
printf '\n'

"${COMMAND[@]}"
docker image inspect "$IMAGE" --format '{{json .RepoDigests}} {{json .Config.Labels}}'
CONTRACT_SHA256="$(
  docker run --rm --entrypoint sha256sum "$IMAGE" \
    /opt/moe-compare/container-contract.json | awk '{print $1}'
)"
printf 'CONTRACT_SHA256=%s\n' "$CONTRACT_SHA256"
if [[ "$PUSH" -eq 1 ]]; then
  docker push "$IMAGE"
  docker image inspect "$IMAGE" --format '{{json .RepoDigests}}'
fi
