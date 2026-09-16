from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from moeving.vllm_ext.dbo import deepep_provenance as finalizer
from moeving.vllm_ext.dbo.runtime import (
    EXPECTED_A100_EXECUTED_INSTALLER_SHA256,
    EXPECTED_DEEPEP_A100_PATCHED_CPP_SHA256,
    EXPECTED_DEEPEP_A100_SOURCE_PATCH,
    EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256,
    EXPECTED_DEEPEP_V1_COMMIT,
    EXPECTED_INSTALLER_SHA256,
    EXPECTED_NVSHMEM_SOURCE_VERSION,
    EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION,
    EXPECTED_RUNTIME_NVSHMEM_VERSION,
    assert_dp_token_conservation,
    compare_natural_greedy_canaries,
    run_audit_then_measure,
    select_local_cuda_device,
    validate_deep_ep_legacy_v1,
    validate_deepep_provenance,
)


class _LegacyConfig:
    pass


class _LegacyEventOverlap:
    def current_stream_wait(self) -> None:
        pass


class _LegacyBuffer:
    @staticmethod
    def capture():
        return None

    @staticmethod
    def get_dispatch_config(_ranks: int):
        return _LegacyConfig()

    @staticmethod
    def get_combine_config(_ranks: int):
        return _LegacyConfig()

    @staticmethod
    def set_num_sms(_sms: int) -> None:
        pass

    def get_dispatch_layout(self):
        pass

    def dispatch(self):
        pass

    def combine(self):
        pass

    def destroy(self):
        pass


def _legacy_module(path: Path) -> SimpleNamespace:
    path.write_text("# fake legacy DeepEP module\n")
    (path.parent / "deep_ep_cpp.so").write_bytes(b"fake compiled DeepEP extension")
    return SimpleNamespace(
        __file__=str(path),
        __name__="deep_ep",
        Buffer=_LegacyBuffer,
        Config=_LegacyConfig,
        EventOverlap=_LegacyEventOverlap,
    )


def _runtime_nvshmem_evidence(tmp_path: Path) -> dict[str, object]:
    namespace = tmp_path / "site-packages/nvidia/nvshmem"
    library = namespace / "lib/libnvshmem_host.so.3"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"preserved torch NVSHMEM host library")
    records = [
        {
            "path": str(library.resolve()),
            "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        }
    ]
    bundle_payload = json.dumps(records, separators=(",", ":"), sort_keys=True).encode()
    return {
        "distribution": EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION,
        "version": EXPECTED_RUNTIME_NVSHMEM_VERSION,
        "namespace_path": str(namespace.resolve()),
        "shared_libraries": records,
        "shared_library_bundle_sha256": hashlib.sha256(bundle_payload).hexdigest(),
    }


def _valid_provenance_payload(
    tmp_path: Path, module_evidence: dict[str, object]
) -> dict[str, object]:
    return {
        "schema": "vllm-0.18.0-deepep-a100-provenance-v1",
        "vllm_version": "0.18.0",
        "deepep_source_commit": EXPECTED_DEEPEP_V1_COMMIT + "1234567890",
        "deepep_source_clean": True,
        "deepep_source_patch": EXPECTED_DEEPEP_A100_SOURCE_PATCH,
        "deepep_source_patch_sha256": EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256,
        "patched_deep_ep_cpp_sha256": EXPECTED_DEEPEP_A100_PATCHED_CPP_SHA256,
        "nvshmem_version": EXPECTED_NVSHMEM_SOURCE_VERSION,
        "runtime_nvshmem_python_version": EXPECTED_RUNTIME_NVSHMEM_VERSION,
        "runtime_nvshmem": _runtime_nvshmem_evidence(tmp_path),
        "official_installer_sha256": EXPECTED_INSTALLER_SHA256,
        "disable_sm90_features": "1",
        "disable_nvshmem": "1",
        "installer_execution_patch": "a100-intranode-no-nvshmem-v2",
        "executed_installer_sha256": EXPECTED_A100_EXECUTED_INSTALLER_SHA256,
        "deep_ep_module": module_evidence,
    }


def test_legacy_deepep_preflight_records_api_origin_hash_and_expected_pins(
    tmp_path: Path,
) -> None:
    module_path = tmp_path / "__init__.py"

    evidence = validate_deep_ep_legacy_v1(_legacy_module(module_path))

    assert evidence["api_family"] == "legacy_v1_buffer"
    assert evidence["module_path"] == str(module_path.resolve())
    assert evidence["module_sha256"] == hashlib.sha256(module_path.read_bytes()).hexdigest()
    assert len(evidence["compiled_extensions"]) == 1
    assert evidence["compiled_extensions"][0]["path"].endswith("deep_ep_cpp.so")
    assert len(evidence["compiled_extension_bundle_sha256"]) == 64
    assert evidence["expected_deepep_commit"] == EXPECTED_DEEPEP_V1_COMMIT
    assert evidence["expected_nvshmem_source_version"] == EXPECTED_NVSHMEM_SOURCE_VERSION
    assert evidence["expected_runtime_nvshmem_distribution"] == (
        EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION
    )
    assert evidence["expected_runtime_nvshmem_version"] == EXPECTED_RUNTIME_NVSHMEM_VERSION
    assert evidence["required_symbols"] == ["Buffer", "Config", "EventOverlap"]
    assert evidence["buffer_methods"] == [
        "capture",
        "combine",
        "destroy",
        "dispatch",
        "get_combine_config",
        "get_dispatch_config",
        "get_dispatch_layout",
        "set_num_sms",
    ]
    assert evidence["event_overlap_methods"] == ["current_stream_wait"]
    assert evidence["config_probe"] == {
        "combine_rank_count": 8,
        "combine_type": "_LegacyConfig",
        "dispatch_rank_count": 8,
        "dispatch_type": "_LegacyConfig",
    }
    assert evidence["v2_elastic_buffer_present"] is False


def test_deepep_preflight_rejects_v2_only_elastic_buffer(tmp_path: Path) -> None:
    module_path = tmp_path / "__init__.py"
    module_path.write_text("# fake DeepEP V2 module\n")
    module = SimpleNamespace(
        __file__=str(module_path),
        __name__="deep_ep",
        ElasticBuffer=type("ElasticBuffer", (), {}),
        EventOverlap=_LegacyEventOverlap,
    )

    with pytest.raises(RuntimeError, match="V2-only ElasticBuffer"):
        validate_deep_ep_legacy_v1(module)


def test_deepep_preflight_rejects_incomplete_legacy_buffer(tmp_path: Path) -> None:
    module = _legacy_module(tmp_path / "__init__.py")
    module.Buffer = type("IncompleteBuffer", (), {"dispatch": lambda self: None})

    with pytest.raises(RuntimeError, match="missing required legacy V1 API"):
        validate_deep_ep_legacy_v1(module)


def test_deepep_preflight_rejects_wrong_config_factory_result(tmp_path: Path) -> None:
    module = _legacy_module(tmp_path / "__init__.py")

    class WrongConfigBuffer(_LegacyBuffer):
        @staticmethod
        def get_dispatch_config(_ranks: int):
            return object()

    module.Buffer = WrongConfigBuffer

    with pytest.raises(RuntimeError, match="did not return Config"):
        validate_deep_ep_legacy_v1(module)


def test_deepep_provenance_binds_actual_source_and_loaded_module(
    tmp_path: Path,
) -> None:
    module_evidence = validate_deep_ep_legacy_v1(_legacy_module(tmp_path / "__init__.py"))
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps(_valid_provenance_payload(tmp_path, module_evidence)))

    evidence = validate_deepep_provenance(provenance, module_evidence)

    assert evidence["verified"] is True
    assert evidence["deepep_source_commit"].startswith(EXPECTED_DEEPEP_V1_COMMIT)
    assert evidence["module_sha256"] == module_evidence["module_sha256"]
    assert (
        evidence["compiled_extension_bundle_sha256"]
        == module_evidence["compiled_extension_bundle_sha256"]
    )
    assert evidence["deepep_source_patch_sha256"] == (EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256)
    assert evidence["nvshmem_source_version"] == EXPECTED_NVSHMEM_SOURCE_VERSION
    assert evidence["runtime_nvshmem_distribution"] == (
        EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION
    )
    assert evidence["runtime_nvshmem_version"] == EXPECTED_RUNTIME_NVSHMEM_VERSION
    assert evidence["nvshmem_source_version"] != evidence["runtime_nvshmem_version"]
    assert evidence["runtime_nvshmem_shared_library_bundle_sha256"]
    assert evidence["provenance_sha256"] == hashlib.sha256(provenance.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("deepep_source_commit", "deadbeef", "source commit"),
        ("deepep_source_clean", False, "clean"),
        ("deepep_source_patch", "wrong", "source patch"),
        ("deepep_source_patch_sha256", "0" * 64, "source patch SHA256"),
        ("patched_deep_ep_cpp_sha256", "bad", "patched source SHA256"),
        ("nvshmem_version", "9.9.9", "NVSHMEM source"),
        ("runtime_nvshmem_python_version", "9.9.9", "runtime NVSHMEM Python"),
        ("official_installer_sha256", "0" * 64, "installer SHA256"),
        ("disable_sm90_features", "0", "SM90-only"),
        ("disable_nvshmem", "0", "intranode-only"),
        ("installer_execution_patch", "wrong", "installer patch"),
        ("executed_installer_sha256", "bad", "executed installer SHA256"),
    ],
)
def test_deepep_provenance_rejects_wrong_actual_pin(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    module_evidence = validate_deep_ep_legacy_v1(_legacy_module(tmp_path / "__init__.py"))
    payload = _valid_provenance_payload(tmp_path, module_evidence)
    payload[field] = value
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match=message):
        validate_deepep_provenance(provenance, module_evidence)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("distribution", "wrong-runtime-package", "distribution is wrong"),
        ("version", EXPECTED_NVSHMEM_SOURCE_VERSION, "runtime NVSHMEM version"),
    ],
)
def test_deepep_provenance_rejects_runtime_nvshmem_as_source_pin(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    module_evidence = validate_deep_ep_legacy_v1(_legacy_module(tmp_path / "__init__.py"))
    payload = _valid_provenance_payload(tmp_path, module_evidence)
    payload["runtime_nvshmem"][field] = value
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match=message):
        validate_deepep_provenance(provenance, module_evidence)


def test_deepep_installer_wrapper_matches_runtime_pins() -> None:
    wrapper = (
        Path(__file__).resolve().parents[2]
        / "vllm_ext/prepare_deepep_vllm018_a100.sh"
    ).read_text()

    assert f'DEEPEP_REF="{EXPECTED_DEEPEP_V1_COMMIT}"' in wrapper
    assert f'NVSHMEM_SOURCE_VERSION="{EXPECTED_NVSHMEM_SOURCE_VERSION}"' in wrapper
    assert f'NVSHMEM_RUNTIME_VERSION="{EXPECTED_RUNTIME_NVSHMEM_VERSION}"' in wrapper
    assert EXPECTED_NVSHMEM_SOURCE_VERSION != EXPECTED_RUNTIME_NVSHMEM_VERSION
    assert wrapper.count('"$PYTHON_BIN" - "$NVSHMEM_RUNTIME_VERSION"') == 2
    assert '--nvshmem-ver "$NVSHMEM_SOURCE_VERSION"' in wrapper
    assert '"$PYTHON_BIN" - "$NVSHMEM_SOURCE_VERSION"' not in wrapper
    assert f'VLLM_INSTALLER_SHA256="{EXPECTED_INSTALLER_SHA256}"' in wrapper
    assert 'export TORCH_CUDA_ARCH_LIST="8.0"' in wrapper
    assert 'export DISABLE_SM90_FEATURES="1"' in wrapper
    assert 'export DISABLE_NVSHMEM="1"' in wrapper
    assert 'INSTALLER_PATCH="a100-intranode-no-nvshmem-v2"' in wrapper
    assert 'SOURCE_PATCH_SHA256="' + EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256 + '"' in wrapper
    assert 'PATCHED_CPP_SHA256="' + EXPECTED_DEEPEP_A100_PATCHED_CPP_SHA256 + '"' in wrapper
    assert 'INSTALLER_EXEC_SHA256="' + EXPECTED_A100_EXECUTED_INSTALLER_SHA256 + '"' in wrapper
    assert "${NVSHMEM_NAMESPACE}.a100-build-hidden-" in wrapper
    assert 'export LD_LIBRARY_PATH="$NVSHMEM_NAMESPACE_HIDDEN/lib' in wrapper
    assert "uv pip install --system cmake torch ninja" in wrapper
    assert "uv pip install --system cmake ninja" in wrapper
    assert "uv pip install cmake torch ninja" in wrapper
    assert "uv pip install cmake ninja" in wrapper
    assert '"export NVSHMEM_DIR=$WORKSPACE/nvshmem; "' in wrapper
    assert 'git apply "$DEEPEP_A100_SOURCE_PATCH"' in wrapper
    assert 'apply --reverse "$SOURCE_PATCH"' in wrapper
    assert "deep_ep.egg-info" in wrapper
    assert "SOURCE_CLEANUP_ARMED=1" in wrapper
    assert "trap cleanup_on_exit EXIT" in wrapper
    assert "trap 'exit 130' INT" in wrapper
    assert "trap 'exit 143' TERM" in wrapper
    assert "finalize_deepep_a100_provenance.py" in wrapper


def test_registered_a100_source_patch_and_nvshmem_evidence_are_hash_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_patch = (
        Path(__file__).resolve().parents[2] / "vllm_ext/patches/deepep_a100_intranode.patch"
    )
    assert hashlib.sha256(source_patch.read_bytes()).hexdigest() == (
        EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256
    )

    namespace = tmp_path / "site-packages/nvidia/nvshmem"
    library = namespace / "lib/libnvshmem_host.so.3"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"runtime NVSHMEM library")
    monkeypatch.setattr(
        finalizer,
        "version",
        lambda distribution: (
            EXPECTED_RUNTIME_NVSHMEM_VERSION
            if distribution == EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION
            else "unused"
        ),
    )
    monkeypatch.setattr(
        finalizer.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(submodule_search_locations=[str(namespace)]),
    )

    evidence = finalizer.runtime_nvshmem_evidence()

    assert evidence["distribution"] == EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION
    assert evidence["version"] == EXPECTED_RUNTIME_NVSHMEM_VERSION
    assert evidence["namespace_path"] == str(namespace.resolve())
    assert evidence["shared_libraries"] == [
        {
            "path": str(library.resolve()),
            "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        }
    ]
    assert len(evidence["shared_library_bundle_sha256"]) == 64


def test_finalizer_rejects_source_nvshmem_version_as_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(finalizer, "version", lambda _distribution: EXPECTED_NVSHMEM_SOURCE_VERSION)

    with pytest.raises(SystemExit, match="unexpected nvidia-nvshmem-cu12 version: 3.3.24"):
        finalizer.runtime_nvshmem_evidence()


def test_deepep_provenance_rejects_modified_preserved_nvshmem_library(
    tmp_path: Path,
) -> None:
    module_evidence = validate_deep_ep_legacy_v1(_legacy_module(tmp_path / "__init__.py"))
    payload = _valid_provenance_payload(tmp_path, module_evidence)
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps(payload))
    library = Path(payload["runtime_nvshmem"]["shared_libraries"][0]["path"])
    library.write_bytes(b"modified after provenance")

    with pytest.raises(RuntimeError, match="runtime NVSHMEM shared library SHA256"):
        validate_deepep_provenance(provenance, module_evidence)


def test_cuda_device_is_selected_before_any_inventory_query() -> None:
    events: list[str] = []

    class FakeCuda:
        def set_device(self, rank: int) -> None:
            events.append(f"set:{rank}")

        def device_count(self) -> int:
            events.append("count")
            return 3

        def get_device_name(self, rank: int) -> str:
            events.append(f"name:{rank}")
            return f"GPU{rank}"

    names = select_local_cuda_device(SimpleNamespace(cuda=FakeCuda()), local_rank=2)

    assert names == ["GPU0", "GPU1", "GPU2"]
    assert events == ["set:2", "count", "name:0", "name:1", "name:2"]


def test_dp_token_conservation_requires_exact_global_sum_and_local_shard() -> None:
    evidence = assert_dp_token_conservation(
        global_output_tokens=8192,
        dp_output_tokens=(4090, 4102),
        data_parallel_rank=1,
        local_output_tokens=4102,
    )

    assert evidence == {
        "global_output_tokens": 8192,
        "dp_output_tokens": [4090, 4102],
        "sum_matches_global": True,
        "local_matches_dp_plan": True,
    }

    with pytest.raises(RuntimeError, match="DP token sum"):
        assert_dp_token_conservation(
            global_output_tokens=8192,
            dp_output_tokens=(4090, 4101),
            data_parallel_rank=1,
            local_output_tokens=4101,
        )
    with pytest.raises(RuntimeError, match="local DP token plan"):
        assert_dp_token_conservation(
            global_output_tokens=8192,
            dp_output_tokens=(4090, 4102),
            data_parallel_rank=1,
            local_output_tokens=4101,
        )


def test_strict_audit_is_complete_before_low_disturbance_timing_starts() -> None:
    events: list[str] = []
    clock_values = iter((10.0, 12.5))

    def audit():
        events.append("strict-audit")
        return "audit-output"

    def measured():
        events.append("measured-no-audit")
        return "measured-output"

    def barrier() -> None:
        events.append("barrier")

    def synchronize() -> None:
        events.append("synchronize")

    def clock() -> float:
        events.append("clock")
        return next(clock_values)

    result = run_audit_then_measure(
        run_strict_audit=audit,
        run_low_disturbance_measured=measured,
        barrier=barrier,
        synchronize=synchronize,
        clock=clock,
    )

    assert result.strict_audit_output == "audit-output"
    assert result.measured_output == "measured-output"
    assert result.measured_seconds == 2.5
    assert events == [
        "strict-audit",
        "synchronize",
        "barrier",
        "synchronize",
        "clock",
        "measured-no-audit",
        "synchronize",
        "clock",
    ]


def test_natural_greedy_canary_requires_identical_pre_and_post_map_tokens() -> None:
    evidence = compare_natural_greedy_canaries([[1, 2], [3]], [[1, 2], [3]])
    assert evidence["matches"] is True
    assert evidence["before_sha256"] == evidence["after_sha256"]
    assert evidence["request_count"] == 2

    with pytest.raises(RuntimeError, match="natural greedy canary changed"):
        compare_natural_greedy_canaries([[1, 2], [3]], [[1, 4], [3]])
