"""vLLM worker extension for installing an arbitrary static zero-replica map.

The extension intentionally drives vLLM's native synchronous EPLB rearrange
path.  Updating mapping tensors without moving expert weights is incorrect and
is therefore not exposed here.

Pass the class to vLLM as::

    worker_extension_cls=(
        "moeving.vllm_ext.static_map_worker.StaticMapWorkerExtension"
    )

Then call ``LLM.collective_rpc("install_static_map", ...)`` while the engine is
quiescent.  Every worker must see the same map file.

vLLM 0.18.0 private surface this extension depends on (none of it is public
API; the runners pin the version for that reason):

* ``worker.model_runner.eplb_state`` -- ``model_states``, ``policy``,
  ``is_async``, ``_allreduce_list``, ``rearrange()``;
* ``worker.model_runner.eep_eplb_suppressed``;
* ``model_state.physical_to_logical_map``, ``logical_to_physical_map``,
  ``logical_replica_count``, ``model_state.model.num_logical_experts``,
  ``model_state.model.expert_weights``;
* ``vllm.distributed.eplb.eplb_state.rearrange_expert_weights_inplace``;
* ``vllm.distributed.parallel_state.get_ep_group``.
"""

from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path

import numpy as np

from moeving.vllm_ext.names import (
    WORKER_EXTENSION_FQCN as WORKER_EXTENSION_FQCN,  # re-exported for callers
)


def validate_static_map(
    physical_to_logical: np.ndarray,
    *,
    expected_layers: int,
    expected_experts: int,
) -> np.ndarray:
    mapping = np.asarray(physical_to_logical, dtype=np.int64)
    expected_shape = (expected_layers, expected_experts)
    if mapping.shape != expected_shape:
        raise ValueError(f"static map shape {mapping.shape} does not match {expected_shape}")
    expected = np.arange(expected_experts, dtype=np.int64)
    for layer, row in enumerate(mapping):
        if not np.array_equal(np.sort(row), expected):
            raise ValueError(
                f"layer {layer} is not a strict permutation of 0..{expected_experts - 1}"
            )
    return np.ascontiguousarray(mapping)


def inverse_zero_replica_map(mapping: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    layers, experts = mapping.shape
    logical_to_physical = np.empty((layers, experts, 1), dtype=np.int64)
    physical = np.broadcast_to(np.arange(experts, dtype=np.int64), mapping.shape)
    layer = np.arange(layers, dtype=np.int64)[:, None]
    logical_to_physical[layer, mapping, 0] = physical
    replica_count = np.ones((layers, experts), dtype=np.int64)
    return logical_to_physical, replica_count


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(mapping: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mapping).tobytes()).hexdigest()


def _mapping_state(worker):
    runner = worker.model_runner
    state = runner.eplb_state
    if state is None or not state.model_states:
        raise RuntimeError("enable_eplb=True is required before map installation")
    if state.is_async:
        raise RuntimeError("static map installation requires synchronous EPLB")
    if len(state.model_states) != 1:
        raise RuntimeError(
            f"expected exactly one EPLB model state, found {len(state.model_states)}"
        )
    return runner, state, next(iter(state.model_states.values()))


class StaticMapWorkerExtension:
    """Methods mixed into each vLLM GPU worker for collective RPC use."""

    def collect_expert_load(self, steps: int | None = None) -> dict:
        """Per-layer *logical* expert token counts over vLLM's own sliding load window.

        vLLM's EPLB state records, every forward pass, the token count each
        physical expert processed (``expert_load_window`` of shape
        ``[window_size, moe_layers, physical_experts]``).  The last ``steps``
        recorded passes (all of them when ``None``) are summed and folded back
        onto logical experts through the installed ``physical_to_logical_map``.
        """

        runner, state, model_state = _mapping_state(self)
        window = model_state.expert_load_window
        if window is None:
            raise RuntimeError("EPLB load window is not available")
        window_size = int(window.shape[0])
        recorded = int(min(getattr(state, "expert_load_window_step", window_size), window_size))
        take = window_size if steps is None else int(min(max(steps, 1), window_size))
        loads = window.detach().to("cpu")
        if take < window_size:
            position = int(getattr(state, "expert_load_window_step", 0)) % window_size
            index = [(position - 1 - i) % window_size for i in range(take)]
            loads = loads[index]
        summed = loads.sum(dim=0).numpy()  # [moe_layers, physical]
        mapping = model_state.physical_to_logical_map.detach().cpu().numpy()
        layers, physical = mapping.shape
        logical = int(model_state.model.num_logical_experts)
        counts = np.zeros((layers, logical), dtype=np.int64)
        for layer in range(layers):
            np.add.at(counts[layer], mapping[layer], summed[layer].astype(np.int64))
        return {
            "rank": int(self.rank),
            "steps_summed": int(take),
            "steps_recorded": recorded,
            "window_size": window_size,
            "counts": counts.tolist(),
            "map_sha256": _sha256_array(mapping),
        }

    def inspect_static_map(self) -> dict:
        runner = self.model_runner
        state = runner.eplb_state
        if state is None or not state.model_states:
            raise RuntimeError("vLLM EPLB state is not initialized")
        models = {}
        for name, model_state in state.model_states.items():
            mapping = model_state.physical_to_logical_map.detach().cpu().numpy()
            models[str(name)] = {
                "shape": list(mapping.shape),
                "array_sha256": _sha256_array(mapping),
            }
        return {
            "rank": int(self.rank),
            "eplb_suppressed": bool(runner.eep_eplb_suppressed),
            "models": models,
        }

    def prepare_static_map(
        self,
        map_path: str,
        expected_file_sha256: str | None = None,
    ) -> dict:
        started = time.perf_counter()
        path = Path(map_path)
        payload = path.read_bytes()
        file_sha256 = hashlib.sha256(payload).hexdigest()
        if expected_file_sha256 and file_sha256 != expected_file_sha256:
            raise ValueError(f"map file SHA256 mismatch: {file_sha256} != {expected_file_sha256}")
        read_finished = time.perf_counter()

        _, _, model_state = _mapping_state(self)
        current = model_state.physical_to_logical_map
        layers, physical_experts = (int(current.shape[0]), int(current.shape[1]))
        logical_experts = int(model_state.model.num_logical_experts)
        if physical_experts != logical_experts:
            raise RuntimeError(
                "this extension only supports zero-replica maps: "
                f"physical={physical_experts}, logical={logical_experts}"
            )
        target_np = validate_static_map(
            np.load(io.BytesIO(payload), allow_pickle=False),
            expected_layers=layers,
            expected_experts=logical_experts,
        )
        array_sha256 = _sha256_array(target_np)
        self._moeving_prepared_static_map = {
            "map_path": str(path.resolve()),
            "file_sha256": file_sha256,
            "array_sha256": array_sha256,
            "mapping": target_np,
        }
        validated = time.perf_counter()
        return {
            "rank": int(self.rank),
            "map_path": str(path.resolve()),
            "file_sha256": file_sha256,
            "array_sha256": array_sha256,
            "shape": [layers, physical_experts],
            "timing_seconds": {
                "read_and_hash": read_finished - started,
                "load_and_validate": validated - read_finished,
                "total": validated - started,
            },
        }

    def commit_static_map(
        self,
        expected_array_sha256: str,
        freeze: bool = True,
        profile_timings: bool = False,
    ) -> dict:
        import torch

        started = time.perf_counter()
        prepared = getattr(self, "_moeving_prepared_static_map", None)
        if prepared is None:
            raise RuntimeError("prepare_static_map must succeed before commit_static_map")
        if prepared["array_sha256"] != expected_array_sha256:
            raise RuntimeError(
                "prepared map SHA256 mismatch: "
                f"{prepared['array_sha256']} != {expected_array_sha256}"
            )

        runner, state, model_state = _mapping_state(self)
        current = model_state.physical_to_logical_map
        previous_array_sha256 = _sha256_array(current.detach().cpu().numpy())
        layers, physical_experts = (int(current.shape[0]), int(current.shape[1]))
        logical_experts = int(model_state.model.num_logical_experts)
        local_expert_weight_bytes = sum(
            int(weight.numel()) * int(weight.element_size())
            for layer_weights in model_state.model.expert_weights
            for weight in layer_weights
        )
        target_np = prepared["mapping"]
        if target_np.shape != (layers, logical_experts):
            raise RuntimeError("prepared map shape no longer matches the EPLB model state")
        logical_to_physical_np, replica_count_np = inverse_zero_replica_map(target_np)
        target_cpu = torch.from_numpy(target_np)
        logical_to_physical_cpu = torch.from_numpy(logical_to_physical_np)
        replica_count_cpu = torch.from_numpy(replica_count_np)
        host_mapping_ready = time.perf_counter()

        if profile_timings:
            # Profiling mode intentionally serializes the phase boundaries.
            # The default install path below retains the original single-sync
            # ordering and therefore does not pay this instrumentation tax.
            torch.cuda.synchronize()
            quiescent = time.perf_counter()
            target = target_cpu.to(device=current.device)
            logical_to_physical = logical_to_physical_cpu.to(device=current.device)
            replica_count = replica_count_cpu.to(device=current.device)
            torch.cuda.synchronize()
            mapping_uploaded = time.perf_counter()
        else:
            target = target_cpu.to(device=current.device)
            logical_to_physical = logical_to_physical_cpu.to(device=current.device)
            replica_count = replica_count_cpu.to(device=current.device)
            torch.cuda.synchronize()
            quiescent = host_mapping_ready
            mapping_uploaded = host_mapping_ready

        profile_data = {
            "state_count_allreduce": 0.0,
            "static_policy_callback": 0.0,
            "expert_weight_move": 0.0,
        }

        class StaticPolicy:
            @classmethod
            def rebalance_experts(
                cls,
                weight,
                num_replicas,
                num_groups,
                num_nodes,
                num_ranks,
                old_global_expert_indices=None,
            ):
                del cls, weight, num_groups, num_nodes, num_ranks
                policy_started = time.perf_counter()
                if int(num_replicas) != physical_experts:
                    raise RuntimeError(
                        f"vLLM requested {num_replicas} replicas, expected {physical_experts}"
                    )
                result = (target, logical_to_physical, replica_count)
                if profile_timings:
                    profile_data["static_policy_callback"] += (
                        time.perf_counter() - policy_started
                    )
                return result

        previous_policy = state.policy
        previous_suppressed = bool(runner.eep_eplb_suppressed)
        original_allreduce = state._allreduce_list
        eplb_state_module = None
        original_move = None

        if profile_timings:
            import importlib

            def timed_allreduce(tensor_list):
                phase_started = time.perf_counter()
                result = original_allreduce(tensor_list)
                torch.cuda.synchronize()
                profile_data["state_count_allreduce"] += (
                    time.perf_counter() - phase_started
                )
                return result

            eplb_state_module = importlib.import_module(state.__class__.__module__)
            original_move = eplb_state_module.rearrange_expert_weights_inplace

            def timed_move(*args, **kwargs):
                phase_started = time.perf_counter()
                result = original_move(*args, **kwargs)
                torch.cuda.synchronize()
                profile_data["expert_weight_move"] += time.perf_counter() - phase_started
                return result

            state._allreduce_list = timed_allreduce
            eplb_state_module.rearrange_expert_weights_inplace = timed_move

        runner.eep_eplb_suppressed = False
        state.policy = StaticPolicy
        rearrange_started = time.perf_counter()
        try:
            state.rearrange()
            torch.cuda.synchronize()
        except Exception:
            runner.eep_eplb_suppressed = previous_suppressed
            raise
        finally:
            state.policy = previous_policy
            if profile_timings:
                state._allreduce_list = original_allreduce
                assert eplb_state_module is not None and original_move is not None
                eplb_state_module.rearrange_expert_weights_inplace = original_move
        rearranged = time.perf_counter()
        state_rearrange_total = rearranged - rearrange_started

        actual = model_state.physical_to_logical_map.detach().cpu().numpy()
        expected_array_sha256 = _sha256_array(target_np)
        actual_array_sha256 = _sha256_array(actual)
        if actual_array_sha256 != expected_array_sha256:
            runner.eep_eplb_suppressed = previous_suppressed
            raise RuntimeError(
                f"vLLM committed a different map: {actual_array_sha256} != {expected_array_sha256}"
            )
        runner.eep_eplb_suppressed = bool(freeze)
        actual_l2p = model_state.logical_to_physical_map.detach().cpu().numpy()
        actual_replica_count = model_state.logical_replica_count.detach().cpu().numpy()
        del self._moeving_prepared_static_map
        verified = time.perf_counter()
        report = {
            "rank": int(self.rank),
            "map_path": prepared["map_path"],
            "file_sha256": prepared["file_sha256"],
            "array_sha256": actual_array_sha256,
            "previous_array_sha256": previous_array_sha256,
            "map_changed": previous_array_sha256 != actual_array_sha256,
            "logical_to_physical_sha256": _sha256_array(actual_l2p),
            "replica_count_sha256": _sha256_array(actual_replica_count),
            "shape": [layers, physical_experts],
            "frozen": bool(freeze),
            "local_expert_weight_bytes": local_expert_weight_bytes,
        }
        if profile_timings:
            report["timing_seconds"] = {
                "host_mapping_prepare": host_mapping_ready - started,
                "quiescence_wait": quiescent - host_mapping_ready,
                "mapping_tensor_upload": mapping_uploaded - quiescent,
                "state_count_allreduce": profile_data["state_count_allreduce"],
                "static_policy_callback": profile_data["static_policy_callback"],
                "expert_weight_move": profile_data["expert_weight_move"],
                "state_rearrange_total": state_rearrange_total,
                "verification": verified - rearranged,
                "total": verified - started,
            }
        return report

    def fingerprint_static_expert_weights(self, samples_per_tensor: int = 16) -> dict:
        """Return sparse raw-byte fingerprints keyed by logical expert.

        This is a correctness sentinel, not a full cryptographic hash of every
        parameter byte.  The sampled byte positions are deterministic and move
        with each expert tensor, so A -> target -> A can verify that weights and
        mapping remain associated after vLLM's native rearrangement.
        """
        import torch
        from vllm.distributed.parallel_state import get_ep_group

        if samples_per_tensor <= 0:
            raise ValueError("samples_per_tensor must be positive")
        _, _, model_state = _mapping_state(self)
        mapping = model_state.physical_to_logical_map
        ep_group = get_ep_group().device_group
        ep_rank = int(ep_group.rank())
        weights_by_layer = model_state.model.expert_weights
        local_experts = int(weights_by_layer[0][0].shape[0])
        physical_start = ep_rank * local_experts
        physical_stop = physical_start + local_experts
        if physical_stop > int(mapping.shape[1]):
            raise RuntimeError("local expert range exceeds global physical map")

        records: list[list[object]] = []
        for layer, weight_group in enumerate(weights_by_layer):
            hashes = [hashlib.sha256() for _ in range(local_experts)]
            for tensor_index, weight in enumerate(weight_group):
                if int(weight.shape[0]) != local_experts:
                    raise RuntimeError(
                        f"layer {layer} tensor {tensor_index} has unexpected "
                        f"expert dimension {weight.shape[0]} != {local_experts}"
                    )
                raw = weight.detach().contiguous().view(torch.uint8).reshape(local_experts, -1)
                sample_count = min(samples_per_tensor, int(raw.shape[1]))
                indices = (
                    torch.linspace(
                        0,
                        int(raw.shape[1]) - 1,
                        sample_count,
                        device=raw.device,
                        dtype=torch.float64,
                    )
                    .round()
                    .long()
                )
                sampled = raw.index_select(1, indices).cpu().numpy()
                metadata = (f"{tensor_index}:{tuple(weight.shape)}:{weight.dtype};").encode()
                for local_slot in range(local_experts):
                    hashes[local_slot].update(metadata)
                    hashes[local_slot].update(sampled[local_slot].tobytes())
            logical = mapping[layer, physical_start:physical_stop].detach().cpu().tolist()
            records.extend(
                [layer, int(logical[slot]), hashes[slot].hexdigest()]
                for slot in range(local_experts)
            )
        return {
            "rank": int(self.rank),
            "ep_rank": ep_rank,
            "records": records,
        }


# Passed to ``LLM(worker_extension_cls=...)``; vLLM imports it on every worker.
