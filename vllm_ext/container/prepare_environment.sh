#!/usr/bin/env bash
# Prepare the vLLM 0.18.0 + patched SM80 DeepEP environment (MoEving copy of the
# research recipe).  The SGLang branch is kept verbatim for provenance but its
# patch is not shipped here; only --framework vllm is supported in this repository.
set -euo pipefail

usage() {
  echo "usage: $0 --framework {vllm,sglang} --architecture {sm80,sm90} --env-dir DIR --workspace DIR [--phase {all,framework,deepep}] [--deepep-source-archive FILE] [--sglang-source-archive FILE] [--defer-runtime-validation] [--dry-run]" >&2
}

FRAMEWORK=""
ARCHITECTURE=""
ENV_DIR=""
WORKSPACE=""
DRY_RUN=0
DEFER_RUNTIME_VALIDATION=0
PHASE="all"
DEEPEP_SOURCE_ARCHIVE=""
SGLANG_SOURCE_ARCHIVE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --framework) FRAMEWORK="$2"; shift 2 ;;
    --architecture) ARCHITECTURE="$2"; shift 2 ;;
    --env-dir) ENV_DIR="$2"; shift 2 ;;
    --workspace) WORKSPACE="$2"; shift 2 ;;
    --phase) PHASE="$2"; shift 2 ;;
    --deepep-source-archive) DEEPEP_SOURCE_ARCHIVE="$2"; shift 2 ;;
    --sglang-source-archive) SGLANG_SOURCE_ARCHIVE="$2"; shift 2 ;;
    --defer-runtime-validation) DEFER_RUNTIME_VALIDATION=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) usage; exit 2 ;;
  esac
done

[[ "$FRAMEWORK" == "vllm" || "$FRAMEWORK" == "sglang" ]] || { usage; exit 2; }
[[ "$ARCHITECTURE" == "sm80" || "$ARCHITECTURE" == "sm90" ]] || { usage; exit 2; }
[[ "$PHASE" == "all" || "$PHASE" == "framework" || "$PHASE" == "deepep" ]] || { usage; exit 2; }
[[ -n "$ENV_DIR" && -n "$WORKSPACE" ]] || { usage; exit 2; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="$(realpath -m "$ENV_DIR")"
WORKSPACE="$(realpath -m "$WORKSPACE")"
SOURCE_ROOT="$WORKSPACE/sources/$FRAMEWORK"
DEEPEP_SOURCE="$SOURCE_ROOT/DeepEP"
SGLANG_SOURCE="$SOURCE_ROOT/sglang-moe-placement"
PROVENANCE="$WORKSPACE/${FRAMEWORK}-${ARCHITECTURE}-provenance.json"
DEEPEP_PATCH="$SCRIPT_DIR/patches/deepep_567632d_a100_intranode.patch"
SGLANG_PATCH="$SCRIPT_DIR/patches/sglang_e9df9c28_ar_mapping_profiler.patch"
DEEPEP_COMMIT="567632d"
SGLANG_COMMIT="e9df9c28dc32afd5b1f015901a6acdc8224b320d"

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

clone_repository() {
  local url="$1"
  local destination="$2"
  local attempt
  if [[ "$DRY_RUN" -eq 1 ]]; then
    run git clone "$url" "$destination"
    return
  fi
  for attempt in 1 2 3; do
    if git -c http.version=HTTP/1.1 clone --filter=blob:none --no-checkout \
      "$url" "$destination"; then
      return
    fi
    rm -rf -- "$destination"
    if [[ "$attempt" -lt 3 ]]; then
      echo "clone failed (attempt $attempt/3), retrying: $url" >&2
      sleep "$((attempt * 2))"
    fi
  done
  echo "clone failed after 3 attempts: $url" >&2
  return 1
}

materialize_repository() {
  local url="$1"
  local destination="$2"
  local source_archive="$3"
  local expected_commit="$4"
  local resolved_commit

  if [[ -d "$destination/.git" ]]; then
    return
  fi
  if [[ -n "$source_archive" ]]; then
    [[ -f "$source_archive" ]] || {
      echo "registered source archive is missing: $source_archive" >&2
      return 1
    }
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] extract registered source archive $source_archive into $destination"
      return
    fi
    [[ ! -e "$destination" ]] || {
      echo "refusing non-git source destination: $destination" >&2
      return 1
    }
    mkdir -p "$destination"
    tar -xzf "$source_archive" -C "$destination"
  else
    clone_repository "$url" "$destination"
  fi

  if [[ "$DRY_RUN" -eq 0 ]]; then
    git -C "$destination" cat-file -e "${expected_commit}^{commit}" || {
      echo "source archive does not contain registered commit $expected_commit: $source_archive" >&2
      return 1
    }
    resolved_commit="$(git -C "$destination" rev-parse "$expected_commit^{commit}")"
    [[ "$resolved_commit" == "$expected_commit" || "$resolved_commit" == "$expected_commit"* ]] || {
      echo "source archive resolved an unexpected commit: $resolved_commit" >&2
      return 1
    }
  fi
}

if [[ -e "$ENV_DIR" && ! -x "$ENV_DIR/bin/python" ]]; then
  echo "refusing non-environment path: $ENV_DIR" >&2
  exit 2
fi
run mkdir -p "$SOURCE_ROOT"
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  if [[ "$PHASE" == "deepep" && "$DRY_RUN" -eq 0 ]]; then
    echo "framework phase has not prepared the environment: $ENV_DIR" >&2
    exit 2
  fi
  run python3 -m venv "$ENV_DIR"
fi
PYTHON="$ENV_DIR/bin/python"
PIP=("$PYTHON" -m pip)
if [[ "$PHASE" == "all" || "$PHASE" == "framework" ]]; then
  run "${PIP[@]}" install --upgrade pip wheel setuptools

  if [[ "$FRAMEWORK" == "vllm" ]]; then
    run "${PIP[@]}" install "vllm==0.18.0"
  else
    materialize_repository \
      https://github.com/zhongkaiyu/moe_placement.git \
      "$SGLANG_SOURCE" "$SGLANG_SOURCE_ARCHIVE" "$SGLANG_COMMIT"
    run git -C "$SGLANG_SOURCE" checkout --detach "$SGLANG_COMMIT"
    if [[ "$DRY_RUN" -eq 0 ]]; then
      if git -C "$SGLANG_SOURCE" apply --unidiff-zero --check "$SGLANG_PATCH" >/dev/null 2>&1; then
        git -C "$SGLANG_SOURCE" apply --unidiff-zero "$SGLANG_PATCH"
      elif ! git -C "$SGLANG_SOURCE" apply --unidiff-zero --reverse --check "$SGLANG_PATCH" >/dev/null 2>&1; then
        echo "SGLang checkout is neither clean nor patched as registered" >&2
        exit 2
      fi
    else
      run git -C "$SGLANG_SOURCE" apply --unidiff-zero "$SGLANG_PATCH"
    fi
    run "${PIP[@]}" install -e "$SGLANG_SOURCE/python"
  fi
fi

if [[ "$PHASE" == "framework" ]]; then
  echo "framework environment ready: $ENV_DIR"
  exit 0
fi

materialize_repository \
  https://github.com/deepseek-ai/DeepEP.git \
  "$DEEPEP_SOURCE" "$DEEPEP_SOURCE_ARCHIVE" "$DEEPEP_COMMIT"
run git -C "$DEEPEP_SOURCE" checkout --detach "$DEEPEP_COMMIT"

NVSHMEM_NAMESPACE=""
NVSHMEM_HIDDEN=""
ORIGINAL_LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}"
LD_LIBRARY_PATH_WAS_SET=0
if [[ -n "${LD_LIBRARY_PATH+x}" ]]; then
  LD_LIBRARY_PATH_WAS_SET=1
fi
restore_nvshmem() {
  if [[ -n "$NVSHMEM_HIDDEN" && -e "$NVSHMEM_HIDDEN" && ! -e "$NVSHMEM_NAMESPACE" ]]; then
    mv "$NVSHMEM_HIDDEN" "$NVSHMEM_NAMESPACE"
  fi
  if [[ "$LD_LIBRARY_PATH_WAS_SET" -eq 1 ]]; then
    export LD_LIBRARY_PATH="$ORIGINAL_LD_LIBRARY_PATH"
  else
    unset LD_LIBRARY_PATH
  fi
}
trap restore_nvshmem EXIT INT TERM

if [[ "$ARCHITECTURE" == "sm80" ]]; then
  if [[ "$DRY_RUN" -eq 0 ]]; then
    if git -C "$DEEPEP_SOURCE" apply --unidiff-zero --check "$DEEPEP_PATCH" >/dev/null 2>&1; then
      git -C "$DEEPEP_SOURCE" apply --unidiff-zero "$DEEPEP_PATCH"
    elif ! git -C "$DEEPEP_SOURCE" apply --unidiff-zero --reverse --check "$DEEPEP_PATCH" >/dev/null 2>&1; then
      echo "DeepEP checkout is neither clean nor patched as registered" >&2
      exit 2
    fi
    NVSHMEM_NAMESPACE="$($PYTHON -c 'import importlib.util; s=importlib.util.find_spec("nvidia.nvshmem"); print(s.submodule_search_locations[0] if s and s.submodule_search_locations else "")')"
    if [[ -n "$NVSHMEM_NAMESPACE" && -d "$NVSHMEM_NAMESPACE" ]]; then
      NVSHMEM_HIDDEN="${NVSHMEM_NAMESPACE}.moeving-hidden-$$"
      mv "$NVSHMEM_NAMESPACE" "$NVSHMEM_HIDDEN"
      export LD_LIBRARY_PATH="$NVSHMEM_HIDDEN/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    DISABLE_SM90_FEATURES=1 TORCH_CUDA_ARCH_LIST=8.0 DISABLE_AGGRESSIVE_PTX_INSTRS=1 \
      "${PIP[@]}" install --no-build-isolation "$DEEPEP_SOURCE"
    restore_nvshmem
    NVSHMEM_HIDDEN=""
  else
    echo "[dry-run] apply registered A100 patch and build DeepEP with DISABLE_SM90_FEATURES=1"
  fi
else
  if [[ "$DRY_RUN" -eq 0 ]]; then
    TORCH_CUDA_ARCH_LIST=9.0 "${PIP[@]}" install --no-build-isolation "$DEEPEP_SOURCE"
  else
    echo "[dry-run] build DeepEP for TORCH_CUDA_ARCH_LIST=9.0"
  fi
fi

# Editable/legacy setuptools builds may leave generated metadata in either
# checkout. Move only these known products out of the registered source trees
# so the provenance gate can reject every other unregistered file or edit.
BUILD_ARTIFACTS="$WORKSPACE/build-artifacts/${FRAMEWORK}-${ARCHITECTURE}-$$"
GENERATED_PATHS=("$DEEPEP_SOURCE/deep_ep.egg-info" "$DEEPEP_SOURCE/build")
if [[ "$FRAMEWORK" == "sglang" ]]; then
  GENERATED_PATHS+=("$SGLANG_SOURCE/python/sglang.egg-info" "$SGLANG_SOURCE/python/build")
fi
for GENERATED in "${GENERATED_PATHS[@]}"; do
  if [[ -e "$GENERATED" ]]; then
    mkdir -p "$BUILD_ARTIFACTS"
    LABEL="deepep"
    if [[ "$GENERATED" == "$SGLANG_SOURCE"/* ]]; then
      LABEL="sglang"
    fi
    DESTINATION="$BUILD_ARTIFACTS/${LABEL}-$(basename -- "$GENERATED")"
    [[ ! -e "$DESTINATION" ]] || {
      echo "refusing to overwrite build artifact: $DESTINATION" >&2
      exit 2
    }
    mv "$GENERATED" "$DESTINATION"
  fi
done

NATIVE_SMOKE="$WORKSPACE/${FRAMEWORK}-${ARCHITECTURE}-native-deepep-smoke.json"
if [[ "$DRY_RUN" -eq 0 ]]; then
  RECORD_ARGS=(
    --framework "$FRAMEWORK"
    --architecture "$ARCHITECTURE"
    --deepep-source "$DEEPEP_SOURCE"
    --deepep-head "$DEEPEP_COMMIT"
    --output "$PROVENANCE"
  )
  if [[ "$ARCHITECTURE" == "sm80" ]]; then
    RECORD_ARGS+=(--deepep-patch "$DEEPEP_PATCH")
  fi
  if [[ "$FRAMEWORK" == "sglang" ]]; then
    RECORD_ARGS+=(
      --sglang-source "$SGLANG_SOURCE"
      --sglang-head "$SGLANG_COMMIT"
      --sglang-patch "$SGLANG_PATCH"
    )
  fi
    "$PYTHON" "$SCRIPT_DIR/record_environment.py" "${RECORD_ARGS[@]}"
  if [[ "$DEFER_RUNTIME_VALIDATION" -eq 1 ]]; then
    echo "runtime GPU validation deferred; container startup must run preflight and native smoke"
  else
        "$PYTHON" "$SCRIPT_DIR/preflight.py" \
        --framework "$FRAMEWORK" --architecture "$ARCHITECTURE" \
        --provenance "$PROVENANCE" --world-size 8 \
        --output "$WORKSPACE/${FRAMEWORK}-${ARCHITECTURE}-preflight.json"
    if [[ "$FRAMEWORK" == "vllm" || "$ARCHITECTURE" == "sm90" ]]; then
            "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=8 \
          "$SCRIPT_DIR/native_deepep_smoke.py" \
          --framework "$FRAMEWORK" --output "$NATIVE_SMOKE"
    else
      echo "native SGLang DeepEP smoke skipped on SM80: pinned fork couples it to SM90 DeepGEMM"
      echo "the controlled SGLang + common DeepEP path is verified by bench.py correctness"
    fi
  fi
else
  echo "[dry-run] record immutable environment provenance"
  if [[ "$DEFER_RUNTIME_VALIDATION" -eq 1 ]]; then
    echo "[dry-run] runtime GPU validation deferred; container startup must run preflight and native smoke"
  elif [[ "$FRAMEWORK" == "vllm" || "$ARCHITECTURE" == "sm90" ]]; then
    echo "[dry-run] run fail-closed package/NVLink preflight"
    echo "[dry-run] torchrun EP=8 native ${FRAMEWORK} DeepEP round-trip smoke -> $NATIVE_SMOKE"
  else
    echo "[dry-run] run fail-closed package/NVLink preflight"
    echo "[dry-run] skip native SGLang DeepEP smoke on SM80; formal controlled path has its own correctness gate"
  fi
fi

echo "environment ready: $ENV_DIR"
echo "provenance: $PROVENANCE"
if [[ "$DEFER_RUNTIME_VALIDATION" -eq 0 && ( "$FRAMEWORK" == "vllm" || "$ARCHITECTURE" == "sm90" ) ]]; then
  echo "native DeepEP smoke: $NATIVE_SMOKE"
fi
