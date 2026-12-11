# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Strict loader for the immutable Alpamayo 1.5 TorchAO W8 checkpoint.

This module is deliberately self-contained: it does not import any code from
``alpasim_jm``.  The only conversion it performs at runtime is placement of
the original BF16 input embedding on CPU.  Calling TorchAO's quantizer while
restoring the checkpoint is treated as a hard error.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

import torch
import torch.nn.functional as F

ARTIFACT_SCHEMA_VERSION = 1
ARTIFACT_TYPE = "alpamayo1_5_torchao_w8_bf16_lm_head"
MANIFEST_FILENAME = "prequantized_w8_manifest.json"
COMPLETED_FILENAME = "COMPLETED"
# Release note (alpamayo-closed-loop): the submitted images accept only the submitted manifest (d14a050f...). That
# manifest records the exporting machine (its path, GPU id and kernel), so this repository publishes it with those
# three values replaced (environment/w8_manifest.json), and the check accepts both. A W8 artifact exported again
# passes if its 29 listed files are identical and that manifest is put in (check_artifact.py does this). When the
# re-exported files differ, set ALPAMAYO15_W8_MANIFEST_SHA256 to the new manifest's SHA-256 (printed by
# check_artifact.py). Unset, only the submitted and the released manifest pass.
SUBMITTED_MANIFEST_SHA256 = "d14a050fd8b8190d1b9020121393bae89dd7653d110e9ea66c7fa40a187ef89c"
RELEASED_MANIFEST_SHA256 = "e92973749a7f588f840d2306b3d6735568ef433b591e0698e1f9c01f8f01e702"
EXPECTED_MANIFEST_SHA256 = os.environ.get("ALPAMAYO15_W8_MANIFEST_SHA256", SUBMITTED_MANIFEST_SHA256)
ARTIFACT_DIRNAME = "alpamayo15_w8_bf16_lm_head_prequantized"
CONSTRUCTOR_ASSET_RELATIVE_PATH = Path("assets/cosmos_reason2_8b_constructor")
PROCESSOR_ASSET_RELATIVE_PATH = Path("assets/qwen3_vl_2b_processor")

EXPECTED_LINEAR_COUNT = 36 * 7
EXPECTED_VISION_LINEAR_COUNT = 116
QUANTIZED_SCOPE = "vlm.model.language_model.layers.*"
SKIP_MODULES = (
    "expert",
    "action_space",
    "diffusion",
    "action_in_proj",
    "action_out_proj",
    "vlm.model.visual",
    "vlm.lm_head",
)
QWEN_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
EXPECTED_QUANTIZED_LINEAR_NAMES = tuple(
    f"vlm.model.language_model.layers.{layer_index}.{projection}"
    for layer_index in range(36)
    for projection in QWEN_PROJECTIONS
)

_VERSION_PACKAGES = (
    "accelerate",
    "alpamayo1_5",
    "huggingface-hub",
    "torchao",
    "transformers",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a small runtime report outside the artifact."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "torch": torch.__version__}
    for package in _VERSION_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    return versions


def expected_quantization_config() -> dict[str, Any]:
    return {
        "quant_method": "torchao",
        "quant_type": "Int8WeightOnlyConfig",
        "quant_type_version": 1,
        "group_size": None,
        "set_inductor_config": True,
        "include_input_output_embeddings": False,
        "untie_embedding_weights": False,
        "modules_to_not_convert": list(SKIP_MODULES),
    }


def validate_serialized_quantization_config(config: dict[str, Any]) -> None:
    actual = config.get("quantization_config")
    if not isinstance(actual, dict):
        raise TypeError("checkpoint config has no quantization_config object")
    quant_type = actual.get("quant_type")
    default = quant_type.get("default") if isinstance(quant_type, dict) else None
    data = default.get("_data") if isinstance(default, dict) else None
    observed = {
        "quant_method": actual.get("quant_method"),
        "quant_type": default.get("_type") if isinstance(default, dict) else None,
        "quant_type_version": (
            default.get("_version") if isinstance(default, dict) else None
        ),
        "group_size": data.get("group_size") if isinstance(data, dict) else None,
        "set_inductor_config": (
            data.get("set_inductor_config") if isinstance(data, dict) else None
        ),
        "include_input_output_embeddings": actual.get(
            "include_input_output_embeddings"
        ),
        "untie_embedding_weights": actual.get("untie_embedding_weights"),
        "modules_to_not_convert": actual.get("modules_to_not_convert"),
    }
    expected = expected_quantization_config()
    mismatches = {
        key: {"observed": observed.get(key), "expected": value}
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"unexpected serialized TorchAO contract: {mismatches}")


def _safe_artifact_member(artifact_dir: Path, relative_path: str) -> Path:
    pure_path = PurePosixPath(relative_path)
    if pure_path.is_absolute() or not pure_path.parts or ".." in pure_path.parts:
        raise RuntimeError(f"unsafe artifact member path: {relative_path!r}")
    unresolved = artifact_dir / Path(*pure_path.parts)
    for parent in (unresolved, *unresolved.parents):
        if parent == artifact_dir.parent:
            break
        if parent.is_symlink():
            raise RuntimeError(f"artifact member uses a symlink: {relative_path!r}")
    path = unresolved.resolve()
    if not path.is_relative_to(artifact_dir):
        raise RuntimeError(f"artifact member escapes root: {relative_path!r}")
    return path


def _validate_package_versions(manifest: dict[str, Any]) -> None:
    expected = manifest.get("environment", {}).get("packages")
    if not isinstance(expected, dict):
        raise TypeError("artifact manifest has no package version contract")
    observed = package_versions()
    mismatches = {
        package: {"artifact": version, "runtime": observed.get(package)}
        for package, version in expected.items()
        if observed.get(package) != version
    }
    if mismatches:
        raise RuntimeError(
            "prequantized TorchAO checkpoint requires the export-time package "
            f"versions; mismatches={mismatches}"
        )


def verify_artifact(
    artifact_path: str | Path,
    *,
    verify_hashes: bool = True,
    strict_versions: bool = True,
    require_release_manifest: bool = True,
) -> dict[str, Any]:
    """Validate every checkpoint invariant before unpickling a weight shard."""
    artifact_dir = Path(artifact_path).expanduser().resolve()
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"artifact directory is missing: {artifact_dir}")
    manifest_path = artifact_dir / MANIFEST_FILENAME
    completed_path = artifact_dir / COMPLETED_FILENAME
    if not manifest_path.is_file() or not completed_path.is_file():
        raise RuntimeError(f"artifact is incomplete: {artifact_dir}")
    if manifest_path.is_symlink() or completed_path.is_symlink():
        raise RuntimeError("artifact control files may not be symlinks")
    manifest_digest = sha256_file(manifest_path)
    if require_release_manifest and manifest_digest not in (
        EXPECTED_MANIFEST_SHA256,
        RELEASED_MANIFEST_SHA256,
    ):
        raise RuntimeError(
            "artifact manifest is not the approved release manifest: "
            f"observed={manifest_digest} expected={EXPECTED_MANIFEST_SHA256}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_header = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "status": "complete",
    }
    mismatches = {
        key: {"observed": manifest.get(key), "expected": value}
        for key, value in expected_header.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"artifact manifest contract mismatch: {mismatches}")

    config_path = artifact_dir / "config.json"
    if not config_path.is_file() or config_path.is_symlink():
        raise RuntimeError("artifact config.json is missing or is a symlink")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_serialized_quantization_config(config)

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise RuntimeError("artifact manifest has no file inventory")
    declared: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise TypeError(f"invalid artifact file entry: {entry!r}")
        relative = entry["path"]
        if relative in declared:
            raise RuntimeError(f"duplicate artifact file entry: {relative}")
        declared.add(relative)
        path = _safe_artifact_member(artifact_dir, relative)
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(
                f"artifact member is missing or is a symlink: {relative}"
            )
        if path.stat().st_size != entry.get("bytes"):
            raise RuntimeError(f"artifact member size mismatch: {relative}")
        if verify_hashes and sha256_file(path) != entry.get("sha256"):
            raise RuntimeError(f"artifact member SHA256 mismatch: {relative}")

    actual = {
        path.relative_to(artifact_dir).as_posix()
        for path in artifact_dir.rglob("*")
        if path.is_file()
        and path.relative_to(artifact_dir).as_posix()
        not in {MANIFEST_FILENAME, COMPLETED_FILENAME}
    }
    if actual != declared:
        raise RuntimeError(
            "artifact file inventory mismatch: "
            f"missing={sorted(declared - actual)}, "
            f"unexpected={sorted(actual - declared)}"
        )
    weight_files = sorted(path for path in declared if path.endswith(".bin"))
    if len(weight_files) != 4 or "pytorch_model.bin.index.json" not in declared:
        raise RuntimeError(
            "artifact must contain exactly four PyTorch shards and their index"
        )
    for relative in (
        CONSTRUCTOR_ASSET_RELATIVE_PATH,
        PROCESSOR_ASSET_RELATIVE_PATH,
    ):
        if not (artifact_dir / relative / "config.json").is_file():
            raise RuntimeError(f"artifact is missing bundled metadata: {relative}")
    if strict_versions:
        _validate_package_versions(manifest)
    manifest["verified_manifest_sha256"] = manifest_digest
    manifest["verified_file_count"] = len(declared)
    manifest["verified_hashes"] = verify_hashes
    return manifest


def _is_torchao_quantized_weight(weight: torch.Tensor) -> bool:
    return type(weight).__module__.startswith("torchao.") and hasattr(
        weight, "__tensor_flatten__"
    )


def model_storage_summary(model: torch.nn.Module) -> dict[str, Any]:
    """Measure real tensor-subclass leaves without creating a state_dict copy."""

    def storage_leaves(tensor: torch.Tensor) -> list[torch.Tensor]:
        flatten = getattr(tensor, "__tensor_flatten__", None)
        if flatten is None:
            return [tensor]
        attribute_names, _ = flatten()
        leaves: list[torch.Tensor] = []
        for attribute_name in attribute_names:
            leaves.extend(storage_leaves(getattr(tensor, attribute_name)))
        return leaves

    dtype_bytes: Counter[str] = Counter()
    parameter_bytes = 0
    buffer_bytes = 0
    for parameter in model.parameters():
        for leaf in storage_leaves(parameter):
            size = leaf.numel() * leaf.element_size()
            parameter_bytes += size
            dtype_bytes[str(leaf.dtype)] += size
    for buffer in model.buffers():
        for leaf in storage_leaves(buffer):
            size = leaf.numel() * leaf.element_size()
            buffer_bytes += size
            dtype_bytes[str(leaf.dtype)] += size
    total_bytes = parameter_bytes + buffer_bytes
    return {
        "model_storage_bytes": total_bytes,
        "model_storage_gib": round(total_bytes / 1024**3, 4),
        "parameter_bytes": parameter_bytes,
        "buffer_bytes": buffer_bytes,
        "storage_gib_by_dtype": {
            dtype: round(size / 1024**3, 4)
            for dtype, size in sorted(dtype_bytes.items())
        },
    }


def validate_w8_bf16_model(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Require exactly 252 text projections in W8 and all exclusions in BF16."""
    modules = dict(model.named_modules())
    expected_names = set(EXPECTED_QUANTIZED_LINEAR_NAMES)
    missing_modules = sorted(expected_names.difference(modules))
    if missing_modules:
        raise RuntimeError(
            f"checkpoint is missing target modules: {missing_modules[:5]}"
        )
    quantized_names = {
        name
        for name, module in modules.items()
        if type(module) is torch.nn.Linear
        and _is_torchao_quantized_weight(module.weight)
    }
    if quantized_names != expected_names:
        raise RuntimeError(
            "unexpected TorchAO Linear set: "
            f"missing={sorted(expected_names - quantized_names)[:5]}, "
            f"outside={sorted(quantized_names - expected_names)[:5]}"
        )

    lm_head = getattr(model.vlm, "lm_head", None)
    if type(lm_head) is not torch.nn.Linear:
        raise RuntimeError("vlm.lm_head must be a plain torch.nn.Linear")
    if _is_torchao_quantized_weight(lm_head.weight) or lm_head.weight.dtype != dtype:
        raise RuntimeError(
            f"vlm.lm_head must be unquantized {dtype}, got {lm_head.weight.dtype}"
        )

    vision_names = [
        name
        for name, module in modules.items()
        if name.startswith("vlm.model.visual.") and type(module) is torch.nn.Linear
    ]
    if len(vision_names) != EXPECTED_VISION_LINEAR_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_VISION_LINEAR_COUNT} vision Linears, "
            f"got {len(vision_names)}"
        )
    bad_vision = [
        name
        for name in vision_names
        if _is_torchao_quantized_weight(modules[name].weight)
        or modules[name].weight.dtype != dtype
    ]
    if bad_vision:
        raise RuntimeError(f"vision Linears are not plain {dtype}: {bad_vision[:5]}")

    embedding = model.vlm.get_input_embeddings()
    if type(embedding) is not torch.nn.Embedding:
        raise RuntimeError("input embedding must be a plain torch.nn.Embedding")
    if embedding.weight.dtype != dtype or embedding.weight.device.type != "cuda":
        raise RuntimeError(
            "unexpected BF16 embedding before CPU offload: "
            f"dtype={embedding.weight.dtype}, device={embedding.weight.device}"
        )

    summary = model_storage_summary(model)
    summary.update(
        {
            "quantized_linear_count": len(quantized_names),
            "quantized_scope": QUANTIZED_SCOPE,
            "vision_linear_count": len(vision_names),
            "vision_dtype": str(dtype),
            "lm_head_quantized": False,
            "lm_head_dtype": str(lm_head.weight.dtype),
            "embedding_quantized": False,
            "embedding_dtype": str(embedding.weight.dtype),
            "embedding_storage_device_before_offload": str(embedding.weight.device),
        }
    )
    return summary


class CpuOffloadedEmbedding(torch.nn.Module):
    """Keep the exact BF16 embedding table on CPU and return rows to CUDA."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        output_device: torch.device,
        padding_idx: int | None,
        max_norm: float | None,
        norm_type: float,
        scale_grad_by_freq: bool,
        sparse: bool,
    ) -> None:
        super().__init__()
        if weight.device.type != "cpu":
            raise ValueError(
                f"offloaded embedding weight must be on CPU, got {weight.device}"
            )
        if weight.dtype != torch.bfloat16 or weight.ndim != 2:
            raise ValueError(
                "offloaded embedding requires a 2-D BF16 weight, "
                f"got shape={tuple(weight.shape)} dtype={weight.dtype}"
            )
        if output_device.type not in {"cpu", "cuda"}:
            raise ValueError(f"unsupported embedding output device: {output_device}")
        self.weight = torch.nn.Parameter(weight.contiguous(), requires_grad=False)
        self.num_embeddings = int(weight.shape[0])
        self.embedding_dim = int(weight.shape[1])
        self.padding_idx = padding_idx
        self.max_norm = max_norm
        self.norm_type = norm_type
        self.scale_grad_by_freq = scale_grad_by_freq
        self.sparse = sparse
        self.output_device = torch.device(output_device)
        self.reset_runtime_stats()

    @classmethod
    def from_embedding(
        cls,
        embedding: torch.nn.Embedding,
        *,
        output_device: torch.device,
    ) -> CpuOffloadedEmbedding:
        cpu_weight = embedding.weight.detach().to(
            device="cpu", dtype=torch.bfloat16, copy=True
        )
        return cls(
            cpu_weight,
            output_device=output_device,
            padding_idx=embedding.padding_idx,
            max_norm=embedding.max_norm,
            norm_type=embedding.norm_type,
            scale_grad_by_freq=embedding.scale_grad_by_freq,
            sparse=embedding.sparse,
        )

    def reset_runtime_stats(self) -> None:
        self._runtime_stats: dict[str, float | int] = {
            "call_count": 0,
            "prefill_call_count": 0,
            "decode_call_count": 0,
            "token_count": 0,
            "logical_output_bytes": 0,
            "input_id_d2h_bytes": 0,
            "output_h2d_bytes": 0,
            "input_id_d2h_wall_ms": 0.0,
            "cpu_lookup_wall_ms": 0.0,
            "output_h2d_wall_ms": 0.0,
            "total_wall_ms": 0.0,
        }

    def runtime_summary(self) -> dict[str, float | int | str | bool]:
        summary: dict[str, float | int | str | bool] = {
            key: round(value, 3) if isinstance(value, float) else value
            for key, value in self._runtime_stats.items()
        }
        summary.update(
            {
                "enabled": True,
                "weight_device": str(self.weight.device),
                "weight_dtype": str(self.weight.dtype),
                "output_device": str(self.output_device),
                "transfer_mode": "blocking CPU lookup and BF16 output copy",
            }
        )
        return summary

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.weight.device.type != "cpu" or self.weight.dtype != torch.bfloat16:
            raise RuntimeError(
                "CPU embedding silently moved or changed dtype: "
                f"device={self.weight.device} dtype={self.weight.dtype}"
            )
        if input_ids.dtype not in {torch.int32, torch.int64}:
            raise TypeError(
                f"embedding input_ids must be integer, got {input_ids.dtype}"
            )

        total_started = time.perf_counter()
        transfer_started = time.perf_counter()
        cpu_ids = input_ids.detach().to(device="cpu", dtype=torch.long)
        input_id_d2h_ms = (time.perf_counter() - transfer_started) * 1_000.0
        lookup_started = time.perf_counter()
        cpu_output = F.embedding(
            cpu_ids,
            self.weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )
        cpu_lookup_ms = (time.perf_counter() - lookup_started) * 1_000.0
        output_started = time.perf_counter()
        output = cpu_output.to(
            device=self.output_device, dtype=torch.bfloat16, non_blocking=False
        )
        output_h2d_ms = (time.perf_counter() - output_started) * 1_000.0
        total_ms = (time.perf_counter() - total_started) * 1_000.0

        token_count = int(input_ids.numel())
        output_bytes = int(output.numel() * output.element_size())
        self._runtime_stats["call_count"] += 1
        call_kind = (
            "prefill_call_count" if input_ids.shape[-1] > 1 else "decode_call_count"
        )
        self._runtime_stats[call_kind] += 1
        self._runtime_stats["token_count"] += token_count
        self._runtime_stats["logical_output_bytes"] += output_bytes
        if input_ids.device.type == "cuda":
            self._runtime_stats["input_id_d2h_bytes"] += int(
                input_ids.numel() * input_ids.element_size()
            )
        if self.output_device.type == "cuda":
            self._runtime_stats["output_h2d_bytes"] += output_bytes
        self._runtime_stats["input_id_d2h_wall_ms"] += input_id_d2h_ms
        self._runtime_stats["cpu_lookup_wall_ms"] += cpu_lookup_ms
        self._runtime_stats["output_h2d_wall_ms"] += output_h2d_ms
        self._runtime_stats["total_wall_ms"] += total_ms
        return output


@torch.inference_mode()
def offload_input_embedding_to_cpu(
    model: torch.nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[CpuOffloadedEmbedding, dict[str, Any]]:
    original = model.vlm.get_input_embeddings()
    if type(original) is not torch.nn.Embedding:
        raise RuntimeError(
            "CPU embedding offload requires a plain nn.Embedding, "
            f"got {type(original)!r}"
        )
    weight = original.weight
    if weight.device.type != "cuda" or weight.dtype != dtype:
        raise RuntimeError(
            "unexpected input embedding placement before offload: "
            f"device={weight.device} dtype={weight.dtype}"
        )
    if dtype != torch.bfloat16 or original.max_norm is not None:
        raise RuntimeError("CPU embedding offload requires immutable BF16 weights")
    lm_head = model.vlm.lm_head
    if type(lm_head) is not torch.nn.Linear or lm_head.weight.dtype != dtype:
        raise RuntimeError("CPU embedding offload requires a plain BF16 lm_head")
    if weight is lm_head.weight or weight.data_ptr() == lm_head.weight.data_ptr():
        raise RuntimeError("refusing to offload an embedding tied to lm_head")
    if bool(getattr(model.vlm.config.text_config, "tie_word_embeddings", False)):
        raise RuntimeError("Qwen unexpectedly declares tied input/output embeddings")

    output_device = torch.device(weight.device)
    verification_ids = torch.tensor(
        [0, 1, max(0, original.num_embeddings - 1)],
        dtype=torch.long,
        device=output_device,
    )
    expected = original(verification_ids).detach().to(device="cpu", copy=True)
    offloaded_bytes = int(weight.numel() * weight.element_size())
    shape = [int(dimension) for dimension in weight.shape]
    replacement = CpuOffloadedEmbedding.from_embedding(
        original, output_device=output_device
    )
    model.vlm.set_input_embeddings(replacement)
    if model.vlm.get_input_embeddings() is not replacement:
        raise RuntimeError("Qwen did not install the CPU-offloaded embedding")
    actual = replacement(verification_ids).detach().to(device="cpu", copy=True)
    bitwise_equal = torch.equal(actual, expected)
    max_abs_error = float((actual.float() - expected.float()).abs().max().item())
    replacement.reset_runtime_stats()
    if not bitwise_equal or max_abs_error != 0.0:
        raise RuntimeError(
            "CPU embedding roundtrip changed BF16 values: "
            f"equal={bitwise_equal} max_abs_error={max_abs_error}"
        )
    if replacement.weight.device.type != "cpu":
        raise RuntimeError("CPU-offloaded embedding weight did not remain on CPU")

    del actual, expected, verification_ids, weight, original
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return replacement, {
        "embedding_offloaded_to_cpu": True,
        "embedding_quantized": False,
        "embedding_dtype": str(replacement.weight.dtype),
        "embedding_storage_device": str(replacement.weight.device),
        "embedding_output_device": str(replacement.output_device),
        "embedding_shape": shape,
        "embedding_offloaded_bytes": offloaded_bytes,
        "embedding_offloaded_gib": round(offloaded_bytes / 1024**3, 6),
        "embedding_transfer_mode": "blocking exact CPU BF16 lookup to CUDA",
        "embedding_bitwise_verification": {
            "token_count": 3,
            "equal": bitwise_equal,
            "max_abs_error": max_abs_error,
        },
    }


@contextlib.contextmanager
def forbid_runtime_quantization() -> Iterator[dict[str, int]]:
    """Raise if a restore path attempts any TorchAO in-place quantization."""
    import torchao.quantization as torchao_quantization
    from torchao.quantization import quant_api

    counter = {"calls": 0}
    original_public = torchao_quantization.quantize_
    original_api = quant_api.quantize_

    def forbidden(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        counter["calls"] += 1
        raise RuntimeError(
            "runtime quantization is forbidden for this prequantized checkpoint"
        )

    torchao_quantization.quantize_ = forbidden
    quant_api.quantize_ = forbidden
    try:
        yield counter
    finally:
        torchao_quantization.quantize_ = original_public
        quant_api.quantize_ = original_api


def _install_offline_config_guard() -> None:
    """Prevent config repr/default construction from resolving remote models."""
    from alpamayo1_5.config import Alpamayo1_5Config
    from alpamayo1_5.models.base_model import ReasoningVLAConfig

    Alpamayo1_5Config.has_no_defaults_at_init = True
    ReasoningVLAConfig.has_no_defaults_at_init = True


def validate_alpamayo15_w8_bf16_model(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Validate the exact W8 scope and every preserved A1.5 BF16 domain."""
    summary = validate_w8_bf16_model(model, dtype=dtype)
    preserved_prefixes = {
        "vision": "vlm.model.visual.",
        "action_expert": "expert.",
        "action_input": "action_in_proj.",
        "action_output": "action_out_proj.",
    }
    preserved_counts: dict[str, int] = {}
    for domain, prefix in preserved_prefixes.items():
        parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if name.startswith(prefix)
        ]
        if not parameters:
            raise RuntimeError(f"Alpamayo 1.5 has no {domain} parameters")
        bad = [
            (name, str(parameter.dtype))
            for name, parameter in parameters
            if parameter.dtype != dtype
        ]
        if bad:
            raise RuntimeError(
                f"Alpamayo 1.5 {domain} is not entirely {dtype}: {bad[:5]}"
            )
        preserved_counts[f"{domain}_bf16_parameter_count"] = len(parameters)

    embedding = model.vlm.get_input_embeddings()
    if embedding.weight.dtype != dtype:
        raise RuntimeError(f"input embedding is not {dtype}: {embedding.weight.dtype}")
    summary.update(
        {
            **preserved_counts,
            "action_path_dtype": str(dtype),
            "kv_cache_dtype": str(dtype),
            "preserved_domains_validated": True,
        }
    )
    return summary


def load_prequantized_checkpoint(
    artifact_path: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    verify_hashes: bool = False,
    strict_versions: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Restore saved A1.5 W8 tensor subclasses and reapply CPU placement."""
    if device.type != "cuda":
        raise RuntimeError("the Alpamayo 1.5 W8 runtime requires a CUDA device")
    if dtype != torch.bfloat16:
        raise RuntimeError(f"the W8 runtime requires BF16 activations, got {dtype}")
    artifact_dir = Path(artifact_path).expanduser().resolve()
    manifest = verify_artifact(
        artifact_dir,
        verify_hashes=verify_hashes,
        strict_versions=strict_versions,
    )

    _install_offline_config_guard()
    from alpamayo1_5.config import Alpamayo1_5Config
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from torchao.quantization.utils import recommended_inductor_config_setter

    constructor_assets = (artifact_dir / CONSTRUCTOR_ASSET_RELATIVE_PATH).resolve()
    raw_config = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    raw_config["vlm_name_or_path"] = str(constructor_assets)
    # Alpamayo 1.5 turns a missing backend back into flash_attention_2. Pass
    # this as a from_dict kwarg so both public and private attributes stay SDPA.
    raw_config.pop("attn_implementation", None)
    config = Alpamayo1_5Config.from_dict(
        raw_config,
        attn_implementation="sdpa",
    )
    if config.attn_implementation != "sdpa" or config._attn_implementation != "sdpa":
        raise RuntimeError(
            "Alpamayo 1.5 attention backend is not SDPA: "
            f"{config.attn_implementation!r}/{config._attn_implementation!r}"
        )
    recommended_inductor_config_setter()
    target_device: int | torch.device = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    load_started = time.perf_counter()
    with forbid_runtime_quantization() as quantize_counter:
        model = Alpamayo1_5.from_pretrained(
            artifact_dir,
            config=config,
            dtype=dtype,
            device_map={"": target_device},
            low_cpu_mem_usage=True,
            local_files_only=True,
            weights_only=True,
        )
    hf_quantizer = getattr(model, "hf_quantizer", None)
    if hf_quantizer is None or getattr(hf_quantizer, "pre_quantized", None) is not True:
        raise RuntimeError("Transformers did not recognize a prequantized checkpoint")
    if quantize_counter["calls"] != 0:
        raise RuntimeError("TorchAO quantize_ was called while restoring the artifact")

    summary = validate_alpamayo15_w8_bf16_model(model, dtype=dtype)
    embedding, embedding_metadata = offload_input_embedding_to_cpu(
        model, device=device, dtype=dtype
    )
    if not isinstance(embedding, CpuOffloadedEmbedding):
        raise TypeError("CPU embedding wrapper was not installed")
    torch.cuda.synchronize(device)
    summary.update(embedding_metadata)
    summary.update(
        {
            "mode": "alpamayo1_5_w8_bf16_lm_head_cpu_embedding",
            "backend": "TorchAO prequantized weight-only tensor subclass",
            "algorithm": "symmetric per-output-channel INT8 weight-only",
            "weight_bits": 8,
            "weight_group_size": None,
            "activation_dtype": str(dtype),
            "activation_quantization": None,
            "prequantized_checkpoint_loaded": True,
            "hf_quantizer_pre_quantized": True,
            "runtime_quantization_performed": False,
            "runtime_quantize_calls": quantize_counter["calls"],
            "offline_quantization_during_load": False,
            "load_seconds": round(time.perf_counter() - load_started, 3),
            "artifact_path": str(artifact_dir),
            "artifact_manifest_sha256": manifest["verified_manifest_sha256"],
            "artifact_schema_version": manifest["schema_version"],
            "constructor_assets": str(constructor_assets),
            "processor_assets": str(
                (artifact_dir / PROCESSOR_ASSET_RELATIVE_PATH).resolve()
            ),
        }
    )
    return model, summary
