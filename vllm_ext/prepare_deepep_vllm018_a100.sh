#!/usr/bin/env bash
set -euo pipefail

# Reproduce the DeepEP environment expected by vLLM 0.18.0 without trusting
# whichever DeepEP main branch happens to be current on the rental host.
#
# The pinned DeepEP setup.py decides whether to compile NVSHMEM by discovering
# the Python namespace, not by reading DISABLE_NVSHMEM.  PyTorch itself still
# needs the nvidia-nvshmem shared libraries.  During the build we therefore
# move only the namespace out of import discovery and keep its lib directory
# on LD_LIBRARY_PATH.  The EXIT trap restores both the namespace and the clean
# DeepEP checkout after success, ordinary failure, SIGINT, or SIGTERM.

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: PYTHON_BIN=/path/to/python $0 WORKSPACE [PROVENANCE_JSON]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE="$(realpath -m "$1")"
PROVENANCE="$(realpath -m "${2:-$SCRIPT_DIR/deepep_provenance.json}")"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
SOURCE_PATCH="$SCRIPT_DIR/deepep_a100_intranode.patch"
FINALIZER="$SCRIPT_DIR/finalize_deepep_a100_provenance.py"
SOURCE_DIR="$WORKSPACE/DeepEP"

VLLM_INSTALLER_URL="https://raw.githubusercontent.com/vllm-project/vllm/v0.18.0/tools/ep_kernels/install_python_libraries.sh"
VLLM_INSTALLER_SHA256="f9c0f3a4ef63f2bdb30c3c8f505bb29bce9d8a78cf8fa0bce709fc75446d9550"
DEEPEP_REF="73b6ea4"
# The official installer source input and vLLM/PyTorch runtime distribution
# are different version lines.  Never use the source pin to validate or
# replace the already-installed runtime shared libraries.
NVSHMEM_SOURCE_VERSION="3.3.24"
NVSHMEM_RUNTIME_VERSION="3.4.5"
INSTALLER_PATCH="a100-intranode-no-nvshmem-v2"
SOURCE_PATCH_SHA256="e8bac1ce057557042935e0769d0f6cc84963426d7e3acaeabd558d1f41936510"
PATCHED_CPP_SHA256="9e4dee3437ff705245f926522959c7e509b81c50f1632a7b059f8e991740c947"
INSTALLER_EXEC_SHA256="e87f13224b92109e3630cd0d93bb93a74aca90360e26716634e8f4258a1c0086"

RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
BUILD_ARTIFACTS="$WORKSPACE/a100-build-artifacts/$RUN_STAMP"
PATCHED_SOURCE_SHA256_FILE="$WORKSPACE/deepep-a100-patched-source-$RUN_STAMP.sha256"
NVSHMEM_NAMESPACE=""
NVSHMEM_NAMESPACE_HIDDEN=""
NAMESPACE_HIDE_REQUESTED=0
SOURCE_CLEANUP_ARMED=0
ORIGINAL_LD_LIBRARY_PATH_WAS_SET=0
ORIGINAL_LD_LIBRARY_PATH=""
if [[ -n "${LD_LIBRARY_PATH+x}" ]]; then
  ORIGINAL_LD_LIBRARY_PATH_WAS_SET=1
  ORIGINAL_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
fi

relocate_generated_source_artifact() {
  local source_path="$1"
  [[ -e "$source_path" ]] || return 0
  mkdir -p "$BUILD_ARTIFACTS"
  local destination="$BUILD_ARTIFACTS/$(basename -- "$source_path")"
  if [[ -e "$destination" ]]; then
    echo "refusing to overwrite saved DeepEP build artifact: $destination" >&2
    return 1
  fi
  mv "$source_path" "$destination"
}

restore_deepep_source() {
  [[ "$SOURCE_CLEANUP_ARMED" -eq 1 ]] || return 0
  [[ -d "$SOURCE_DIR/.git" ]] || return 0

  # Exactly one of these checks should hold: the registered patch is still
  # applied, or the source has already been restored by an earlier call.
  if git -C "$SOURCE_DIR" apply --reverse --check "$SOURCE_PATCH" >/dev/null 2>&1; then
    git -C "$SOURCE_DIR" apply --reverse "$SOURCE_PATCH"
  elif ! git -C "$SOURCE_DIR" apply --check "$SOURCE_PATCH" >/dev/null 2>&1; then
    echo "cannot safely determine DeepEP A100 patch state during cleanup" >&2
    return 1
  fi

  # setuptools leaves this metadata in the source checkout.  Preserve it for
  # debugging outside the repository rather than using an unconstrained
  # git-clean.  build/ is handled the same way if the local backend creates it.
  relocate_generated_source_artifact "$SOURCE_DIR/deep_ep.egg-info" || return 1
  relocate_generated_source_artifact "$SOURCE_DIR/build" || return 1

  local dirty
  dirty="$(git -C "$SOURCE_DIR" status --porcelain)"
  if [[ -n "$dirty" ]]; then
    echo "DeepEP checkout is not clean after registered cleanup:" >&2
    printf '%s\n' "$dirty" >&2
    return 1
  fi
  SOURCE_CLEANUP_ARMED=0
}

restore_nvshmem_namespace() {
  [[ "$NAMESPACE_HIDE_REQUESTED" -eq 1 ]] || return 0
  local status=0

  if [[ -e "$NVSHMEM_NAMESPACE_HIDDEN" ]]; then
    if [[ -e "$NVSHMEM_NAMESPACE" ]]; then
      echo "both hidden and restored NVSHMEM namespaces exist; refusing overwrite" >&2
      status=1
    else
      mv "$NVSHMEM_NAMESPACE_HIDDEN" "$NVSHMEM_NAMESPACE" || status=1
    fi
  elif [[ ! -e "$NVSHMEM_NAMESPACE" ]]; then
    echo "NVSHMEM namespace is missing from both build and runtime paths" >&2
    status=1
  fi

  if [[ "$ORIGINAL_LD_LIBRARY_PATH_WAS_SET" -eq 1 ]]; then
    export LD_LIBRARY_PATH="$ORIGINAL_LD_LIBRARY_PATH"
  else
    unset LD_LIBRARY_PATH
  fi
  if [[ "$status" -eq 0 ]]; then
    NAMESPACE_HIDE_REQUESTED=0
  fi
  return "$status"
}

cleanup_on_exit() {
  local original_status=$?
  local cleanup_status=0
  trap - EXIT INT TERM
  restore_deepep_source || cleanup_status=1
  restore_nvshmem_namespace || cleanup_status=1
  if [[ "$original_status" -eq 0 && "$cleanup_status" -ne 0 ]]; then
    original_status=70
  fi
  exit "$original_status"
}

trap cleanup_on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for command in curl date git realpath sha256sum tar uv; do
  command -v "$command" >/dev/null || {
    echo "missing required command: $command" >&2
    exit 2
  }
done
[[ -x "$PYTHON_BIN" ]] || {
  echo "PYTHON_BIN is not executable: $PYTHON_BIN" >&2
  exit 2
}
[[ -x "$CUDA_HOME/bin/nvcc" ]] || {
  echo "CUDA nvcc is missing: $CUDA_HOME/bin/nvcc" >&2
  exit 2
}
[[ -f "$SOURCE_PATCH" ]] || {
  echo "DeepEP A100 source patch is missing: $SOURCE_PATCH" >&2
  exit 2
}
echo "$SOURCE_PATCH_SHA256  $SOURCE_PATCH" | sha256sum --check --status || {
  echo "DeepEP A100 source patch SHA256 mismatch" >&2
  exit 2
}
[[ -f "$FINALIZER" ]] || {
  echo "DeepEP provenance finalizer is missing: $FINALIZER" >&2
  exit 2
}

NVSHMEM_NAMESPACE="$("$PYTHON_BIN" - "$NVSHMEM_RUNTIME_VERSION" <<'PY'
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import sys

if version("vllm") != "0.18.0":
    raise SystemExit(f'need vLLM 0.18.0 before DeepEP build, got {version("vllm")}')
if version("nvidia-nvshmem-cu12") != sys.argv[1]:
    raise SystemExit(
        "nvidia-nvshmem-cu12 must match registered version "
        f"{sys.argv[1]}, got {version('nvidia-nvshmem-cu12')}"
    )
import torch  # noqa: F401 - prove the original shared-library path works

spec = find_spec("nvidia.nvshmem")
locations = [] if spec is None else list(spec.submodule_search_locations or [])
if len(locations) != 1:
    raise SystemExit(f"expected one nvidia.nvshmem namespace, got {locations}")
namespace = Path(locations[0]).resolve()
libraries = sorted((namespace / "lib").glob("libnvshmem*.so*"))
if not libraries or not any(path.name.startswith("libnvshmem_host.so") for path in libraries):
    raise SystemExit(f"NVSHMEM host shared library is missing below {namespace / 'lib'}")
print(namespace)
PY
)"

mkdir -p "$WORKSPACE" "$(dirname -- "$PROVENANCE")"
INSTALLER="$WORKSPACE/install_python_libraries-vllm-0.18.0.sh"
curl -fsSL "$VLLM_INSTALLER_URL" -o "$INSTALLER.download"
echo "$VLLM_INSTALLER_SHA256  $INSTALLER.download" | sha256sum --check --status || {
  echo "vLLM 0.18.0 DeepEP installer SHA256 mismatch" >&2
  exit 2
}
mv -f "$INSTALLER.download" "$INSTALLER"
chmod 0755 "$INSTALLER"

# Authenticate the official bytes first, then derive a deterministic execution
# copy.  It must not reinstall torch, must not inject NVSHMEM_DIR, and must
# apply the registered A100 compile guard after clone but before build.
INSTALLER_EXEC="$WORKSPACE/install_python_libraries-vllm-0.18.0-a100-intranode.sh"
"$PYTHON_BIN" - "$INSTALLER" "$INSTALLER_EXEC" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
replacements = {
    '  uv pip install --system cmake torch ninja\n':
        '  uv pip install --system cmake ninja\n',
    '  uv pip install cmake torch ninja\n':
        '  uv pip install cmake ninja\n',
    '    "export NVSHMEM_DIR=$WORKSPACE/nvshmem; "\n':
        '    ""\n',
    '    cd "$name"\n\n': (
        '    cd "$name"\n\n'
        '    if [[ "$name" == "DeepEP" ]]; then\n'
        '        : "${DEEPEP_A100_SOURCE_PATCH:?DEEPEP_A100_SOURCE_PATCH is required}"\n'
        '        git apply --check "$DEEPEP_A100_SOURCE_PATCH"\n'
        '        git apply "$DEEPEP_A100_SOURCE_PATCH"\n'
        '    fi\n\n'
    ),
}
for needle, replacement in replacements.items():
    if source.count(needle) != 1:
        raise SystemExit(f"official installer hook changed: {needle!r}")
    source = source.replace(needle, replacement)
Path(sys.argv[2]).write_text(source)
PY
chmod 0755 "$INSTALLER_EXEC"
echo "$INSTALLER_EXEC_SHA256  $INSTALLER_EXEC" | sha256sum --check --status || {
  echo "deterministic A100 installer execution SHA256 mismatch" >&2
  exit 2
}

# The upstream helper reuses a clean existing checkout.  Refuse wrong or dirty
# state instead of silently building a different source tree.
if [[ -e "$SOURCE_DIR" ]]; then
  [[ -d "$SOURCE_DIR/.git" ]] || {
    echo "existing DeepEP path is not a git checkout: $SOURCE_DIR" >&2
    exit 2
  }
  [[ -z "$(git -C "$SOURCE_DIR" status --porcelain)" ]] || {
    echo "existing DeepEP checkout is dirty: $SOURCE_DIR" >&2
    exit 2
  }
  CURRENT_HEAD="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
  EXPECTED_HEAD="$(git -C "$SOURCE_DIR" rev-parse "$DEEPEP_REF^{commit}")"
  [[ "$CURRENT_HEAD" == "$EXPECTED_HEAD" ]] || {
    echo "existing DeepEP checkout is $CURRENT_HEAD, expected $EXPECTED_HEAD" >&2
    exit 2
  }
  git -C "$SOURCE_DIR" apply --check "$SOURCE_PATCH"
fi

ENV_PREFIX="$("$PYTHON_BIN" -c 'import sys; print(sys.prefix)')"
export VIRTUAL_ENV="$ENV_PREFIX"
export CUDA_HOME
export TORCH_CUDA_ARCH_LIST="8.0"
export DISABLE_SM90_FEATURES="1"
export DISABLE_NVSHMEM="1"
export DEEPEP_A100_SOURCE_PATCH="$SOURCE_PATCH"

NVSHMEM_NAMESPACE_HIDDEN="${NVSHMEM_NAMESPACE}.a100-build-hidden-${RUN_STAMP}"
[[ ! -e "$NVSHMEM_NAMESPACE_HIDDEN" ]] || {
  echo "temporary NVSHMEM namespace path already exists: $NVSHMEM_NAMESPACE_HIDDEN" >&2
  exit 2
}
NAMESPACE_HIDE_REQUESTED=1
mv "$NVSHMEM_NAMESPACE" "$NVSHMEM_NAMESPACE_HIDDEN"
export LD_LIBRARY_PATH="$NVSHMEM_NAMESPACE_HIDDEN/lib${ORIGINAL_LD_LIBRARY_PATH:+:$ORIGINAL_LD_LIBRARY_PATH}"

# This is the crucial A100 pre-build gate: torch must still import through the
# preserved .so path while DeepEP's setup.py must not discover NVSHMEM Python.
"$PYTHON_BIN" - <<'PY'
from importlib.util import find_spec
import torch

if find_spec("nvidia.nvshmem") is not None:
    raise SystemExit("nvidia.nvshmem remained importable during A100 build")
print(f"torch import passed with hidden NVSHMEM namespace: {torch.__version__}")
PY

SOURCE_CLEANUP_ARMED=1
bash "$INSTALLER_EXEC" \
  --workspace "$WORKSPACE" \
  --mode install \
  --deepep-ref "$DEEPEP_REF" \
  --nvshmem-ver "$NVSHMEM_SOURCE_VERSION"

CURRENT_HEAD="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
EXPECTED_HEAD="$(git -C "$SOURCE_DIR" rev-parse "$DEEPEP_REF^{commit}")"
[[ "$CURRENT_HEAD" == "$EXPECTED_HEAD" ]] || {
  echo "built DeepEP checkout is $CURRENT_HEAD, expected $EXPECTED_HEAD" >&2
  exit 2
}
git -C "$SOURCE_DIR" apply --reverse --check "$SOURCE_PATCH"
sha256sum "$SOURCE_DIR/csrc/deep_ep.cpp" > "$PATCHED_SOURCE_SHA256_FILE"
echo "$PATCHED_CPP_SHA256  $SOURCE_DIR/csrc/deep_ep.cpp" | sha256sum --check --status || {
  echo "patched DeepEP C++ source SHA256 mismatch" >&2
  exit 2
}

# Restore runtime state before importing the installed extension and sealing
# provenance.  The EXIT trap repeats these idempotent checks if finalization
# itself fails.
restore_deepep_source
restore_nvshmem_namespace

"$PYTHON_BIN" - "$NVSHMEM_RUNTIME_VERSION" <<'PY'
from importlib.metadata import version
from importlib.util import find_spec
import sys
import torch  # noqa: F401

if find_spec("nvidia.nvshmem") is None:
    raise SystemExit("nvidia.nvshmem namespace was not restored after build")
if version("nvidia-nvshmem-cu12") != sys.argv[1]:
    raise SystemExit("nvidia-nvshmem-cu12 distribution changed during build")
PY

PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" "$FINALIZER" \
  --source "$SOURCE_DIR" \
  --executed-installer "$INSTALLER_EXEC" \
  --source-patch "$SOURCE_PATCH" \
  --patched-source-sha256-file "$PATCHED_SOURCE_SHA256_FILE" \
  --output "$PROVENANCE"

echo "DeepEP vLLM-0.18.0 A100 intranode environment ready"
echo "source commit: $CURRENT_HEAD"
echo "provenance: $PROVENANCE"
