#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: fetch_source_archives.sh [--cache-dir DIR] [--force]" >&2
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CACHE_DIR="$SCRIPT_DIR/source-cache"
FORCE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage; exit 2 ;;
  esac
done

command -v git >/dev/null || { echo "git is required" >&2; exit 2; }
command -v tar >/dev/null || { echo "tar is required" >&2; exit 2; }
mkdir -p "$CACHE_DIR"
CACHE_DIR="$(realpath "$CACHE_DIR")"

fetch_archive() (
  local name="$1"
  local url="$2"
  local commit="$3"
  local output="$CACHE_DIR/$name.tar.gz"
  local checksum="$output.sha256"
  local temporary
  local archive_tmp
  local attempt

  if [[ "$FORCE" -eq 0 && -f "$output" && -f "$checksum" ]] \
      && (cd "$CACHE_DIR" && sha256sum --check --status "$(basename "$checksum")"); then
    printf 'source cache hit: %s\n' "$output"
    return
  fi

  temporary="$(mktemp -d "$CACHE_DIR/.${name}.checkout.XXXXXX")"
  archive_tmp="$CACHE_DIR/.${name}.tar.gz.tmp-$$"
  cleanup_archive() {
    rm -rf -- "$temporary"
    rm -f -- "$archive_tmp"
  }
  trap cleanup_archive EXIT

  for attempt in 1 2 3; do
    if timeout 180s git -c http.version=HTTP/1.1 clone \
        --filter=blob:none --no-checkout "$url" "$temporary/repository"; then
      break
    fi
    rm -rf -- "$temporary/repository"
    if [[ "$attempt" -eq 3 ]]; then
      echo "failed to fetch $url after three bounded attempts" >&2
      return 1
    fi
    sleep "$((attempt * 2))"
  done

  if ! git -C "$temporary/repository" cat-file -e "${commit}^{commit}" 2>/dev/null; then
    timeout 180s git -C "$temporary/repository" fetch --depth=1 origin "$commit"
  fi
  git -C "$temporary/repository" checkout --detach "$commit"
  test "$(git -C "$temporary/repository" rev-parse HEAD)" = "$commit"
  git -C "$temporary/repository" status --porcelain --untracked-files=all | grep -q . && {
    echo "refusing to archive a dirty source checkout: $name" >&2
    return 1
  }

  tar -czf "$archive_tmp" -C "$temporary/repository" .
  mv "$archive_tmp" "$output"
  (cd "$CACHE_DIR" && sha256sum "$(basename "$output")" > "$(basename "$checksum")")
  printf 'source cache created: %s (%s)\n' "$output" "$(du -h "$output" | cut -f1)"
)

fetch_archive \
  deepep-567632dd59810d77b3cc05553df953cc0f779799 \
  https://github.com/deepseek-ai/DeepEP.git \
  567632dd59810d77b3cc05553df953cc0f779799
