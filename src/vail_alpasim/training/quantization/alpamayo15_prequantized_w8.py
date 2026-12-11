# SPDX-License-Identifier: Apache-2.0

"""Prequantized TorchAO W8 support for Alpamayo 1.5.

This keeps the release JM contract unchanged: exactly the 252 projections in
the 36 Qwen text blocks are W8, while Vision, ``lm_head``, the input embedding,
KV cache, and the complete action path remain BF16.  The BF16 input embedding
is moved to CPU only after the serialized W8 checkpoint has been restored.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import torch
from w8_bf16_lm_head_bundle.runtime.loader import (
    CpuOffloadedEmbedding,
    model_storage_summary,
    offload_input_embedding_to_cpu,
    validate_serialized_quantization_config,
    validate_w8_bf16_model,
)

ARTIFACT_SCHEMA_VERSION = 1
ARTIFACT_TYPE = "alpamayo1_5_torchao_w8_bf16_lm_head"
MANIFEST_FILENAME = "prequantized_w8_manifest.json"
COMPLETED_FILENAME = "COMPLETED"
DEFAULT_MAX_SHARD_SIZE = "4GB"
DEFAULT_SOURCE_REPO = "nvidia/Alpamayo-1.5-10B"
DEFAULT_SOURCE_REVISION = "7aba8293c09993f2e125c6819df05d7fa3e873ea"
DEFAULT_CONSTRUCTOR_REPO = "nvidia/Cosmos-Reason2-8B"
DEFAULT_CONSTRUCTOR_REVISION = "a9fae2cf89dc64db96b12860417f0eb403013bb9"
DEFAULT_PROCESSOR_REPO = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_PROCESSOR_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"

JM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = JM_ROOT / "artifacts/alpamayo15_w8_bf16_lm_head_prequantized"
CONSTRUCTOR_ASSET_RELATIVE_PATH = Path("assets/cosmos_reason2_8b_constructor")
PROCESSOR_ASSET_RELATIVE_PATH = Path("assets/qwen3_vl_2b_processor")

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
_MODEL_WEIGHT_SUFFIXES = (
    ".bin",
    ".gguf",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _safe_member(root: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise RuntimeError(f"unsafe artifact path: {relative!r}")
    path = (root / Path(*pure.parts)).resolve()
    if not path.is_relative_to(root):
        raise RuntimeError(f"artifact member escapes root: {relative!r}")
    return path


def _is_model_weight_file(path: Path) -> bool:
    lower = path.name.lower()
    return lower.endswith(_MODEL_WEIGHT_SUFFIXES) or (
        "model" in lower and "index" in lower
    )


def _copy_metadata(source: Path, target: Path) -> list[str]:
    source = source.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"metadata source is missing: {source}")
    target.mkdir(parents=True, exist_ok=False)
    copied: list[str] = []
    for item in sorted(source.iterdir()):
        if not item.is_file() or _is_model_weight_file(item):
            continue
        if item.stat().st_size > 128 * 1024 * 1024:
            raise RuntimeError(f"unexpectedly large metadata file: {item}")
        shutil.copy2(item, target / item.name, follow_symlinks=True)
        copied.append(item.name)
    required = {
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    missing = required.difference(copied)
    if missing:
        raise RuntimeError(f"metadata source is incomplete: {sorted(missing)}")
    return copied


def _file_entries(root: Path) -> list[dict[str, Any]]:
    excluded = {MANIFEST_FILENAME, COMPLETED_FILENAME}
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(item for item in root.rglob("*") if item.is_file())
        if path.relative_to(root).as_posix() not in excluded
    ]


def validate_source_checkpoint(source: Path) -> dict[str, Any]:
    source = source.expanduser().resolve()
    index_path = source / "model.safetensors.index.json"
    config_path = source / "config.json"
    if not index_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"incomplete Alpamayo 1.5 checkpoint: {source}")
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    expected = {f"{name}.weight" for name in EXPECTED_QUANTIZED_LINEAR_NAMES}
    missing = sorted(expected.difference(weight_map))
    if missing:
        raise RuntimeError(f"source checkpoint is missing W8 targets: {missing[:5]}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "alpamayo1_5":
        raise RuntimeError(f"unexpected source model_type: {config.get('model_type')}")
    return {
        "source": str(source),
        "config_sha256": sha256_file(config_path),
        "target_count": len(expected),
        "vlm_name_or_path": config.get("vlm_name_or_path"),
    }


def verify_artifact(
    artifact_path: str | Path,
    *,
    verify_hashes: bool = True,
    strict_versions: bool = True,
) -> dict[str, Any]:
    root = Path(artifact_path).expanduser().resolve()
    manifest_path = root / MANIFEST_FILENAME
    completed_path = root / COMPLETED_FILENAME
    if not root.is_dir() or not manifest_path.is_file() or not completed_path.is_file():
        raise RuntimeError(f"artifact is incomplete: {root}")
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
        raise RuntimeError(f"artifact header mismatch: {mismatches}")
    config_path = root / "config.json"
    if not config_path.is_file() or config_path.is_symlink():
        raise RuntimeError("artifact config.json is missing or unsafe")
    validate_serialized_quantization_config(
        json.loads(config_path.read_text(encoding="utf-8"))
    )
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise RuntimeError("artifact manifest has no file inventory")
    declared: set[str] = set()
    for entry in files:
        relative = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(relative, str) or relative in declared:
            raise RuntimeError(f"invalid artifact entry: {entry!r}")
        declared.add(relative)
        path = _safe_member(root, relative)
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"artifact member is missing or unsafe: {relative}")
        if path.stat().st_size != entry.get("bytes"):
            raise RuntimeError(f"artifact size mismatch: {relative}")
        if verify_hashes and sha256_file(path) != entry.get("sha256"):
            raise RuntimeError(f"artifact hash mismatch: {relative}")
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.relative_to(root).as_posix()
        not in {MANIFEST_FILENAME, COMPLETED_FILENAME}
    }
    if actual != declared:
        raise RuntimeError(
            f"artifact inventory mismatch: missing={sorted(declared - actual)}, "
            f"unexpected={sorted(actual - declared)}"
        )
    if not (root / CONSTRUCTOR_ASSET_RELATIVE_PATH / "config.json").is_file():
        raise RuntimeError("artifact has no local Cosmos constructor metadata")
    if not (root / PROCESSOR_ASSET_RELATIVE_PATH / "config.json").is_file():
        raise RuntimeError("artifact has no local Qwen processor metadata")
    if strict_versions:
        expected_versions = manifest.get("environment", {}).get("packages")
        observed_versions = package_versions()
        version_mismatches = {
            name: {"artifact": value, "runtime": observed_versions.get(name)}
            for name, value in (expected_versions or {}).items()
            if observed_versions.get(name) != value
        }
        if version_mismatches:
            raise RuntimeError(f"artifact package mismatch: {version_mismatches}")
    manifest["verified_manifest_sha256"] = sha256_file(manifest_path)
    manifest["verified_file_count"] = len(declared)
    manifest["verified_hashes"] = verify_hashes
    return manifest


@contextlib.contextmanager
def forbid_runtime_quantization() -> Iterator[dict[str, int]]:
    import torchao.quantization as torchao_quantization
    from torchao.quantization import quant_api

    counter = {"calls": 0}
    original_public = torchao_quantization.quantize_
    original_api = quant_api.quantize_

    def forbidden(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        counter["calls"] += 1
        raise RuntimeError("runtime TorchAO quantization is forbidden")

    torchao_quantization.quantize_ = forbidden
    quant_api.quantize_ = forbidden
    try:
        yield counter
    finally:
        torchao_quantization.quantize_ = original_public
        quant_api.quantize_ = original_api


def _install_offline_config_guard() -> None:
    from alpamayo1_5.config import Alpamayo1_5Config
    from alpamayo1_5.models.base_model import ReasoningVLAConfig

    # Transformers config repr constructs a default instance unless this
    # supported class flag is set.  A default Alpamayo 1.5 config would attempt
    # to resolve a remote Qwen ID even when the real config is fully local.
    Alpamayo1_5Config.has_no_defaults_at_init = True
    ReasoningVLAConfig.has_no_defaults_at_init = True


def validate_alpamayo15_w8_bf16_model(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Validate the golden W8 scope plus every A1.5 preserved BF16 domain."""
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

    # The input table remains exact BF16 until the explicit post-load CPU move;
    # text norms and the final head are likewise excluded from W8 conversion.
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
    if device.type != "cuda" or dtype != torch.bfloat16:
        raise RuntimeError("Alpamayo 1.5 W8 requires CUDA with BF16 activations")
    artifact = Path(artifact_path).expanduser().resolve()
    manifest = verify_artifact(
        artifact,
        verify_hashes=verify_hashes,
        strict_versions=strict_versions,
    )
    _install_offline_config_guard()
    from alpamayo1_5.config import Alpamayo1_5Config
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from torchao.quantization.utils import recommended_inductor_config_setter

    constructor = (artifact / CONSTRUCTOR_ASSET_RELATIVE_PATH).resolve()
    raw_config = json.loads((artifact / "config.json").read_text(encoding="utf-8"))
    raw_config["vlm_name_or_path"] = str(constructor)
    # ``PretrainedConfig.from_dict`` overwrites ``config_dict["attn_implementation"]``
    # with its own kwarg, and Alpamayo 1.5 turns the resulting ``None`` back into
    # ``flash_attention_2``.  The attention backend therefore has to be handed to
    # ``from_dict`` itself so that both ``config.attn_implementation`` (read when
    # the VLM backbone is built) and ``config._attn_implementation`` stay SDPA,
    # exactly as during export.
    raw_config.pop("attn_implementation", None)
    config = Alpamayo1_5Config.from_dict(raw_config, attn_implementation="sdpa")
    if config.attn_implementation != "sdpa" or config._attn_implementation != "sdpa":
        raise RuntimeError(
            f"attention backend is not SDPA: {config.attn_implementation!r}/"
            f"{config._attn_implementation!r}"
        )
    recommended_inductor_config_setter()
    target_device: int | torch.device = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    with forbid_runtime_quantization() as counter:
        model = Alpamayo1_5.from_pretrained(
            artifact,
            config=config,
            dtype=dtype,
            device_map={"": target_device},
            low_cpu_mem_usage=True,
            local_files_only=True,
            weights_only=True,
        )
    hf_quantizer = getattr(model, "hf_quantizer", None)
    if hf_quantizer is None or getattr(hf_quantizer, "pre_quantized", None) is not True:
        raise RuntimeError("Transformers did not restore a prequantized checkpoint")
    if counter["calls"] != 0:
        raise RuntimeError("runtime quantization was invoked")
    summary = validate_alpamayo15_w8_bf16_model(model, dtype=dtype)
    embedding, embedding_metadata = offload_input_embedding_to_cpu(
        model,
        device=device,
        dtype=dtype,
    )
    if not isinstance(embedding, CpuOffloadedEmbedding):
        raise TypeError("CPU embedding wrapper was not installed")
    summary.update(embedding_metadata)
    summary["cuda_resident_model_storage_estimate_bytes"] = (
        summary["model_storage_bytes"] - embedding_metadata["embedding_offloaded_bytes"]
    )
    summary["cuda_resident_model_storage_estimate_gib"] = round(
        summary["cuda_resident_model_storage_estimate_bytes"] / 1024**3,
        4,
    )
    summary.update(
        {
            "mode": "alpamayo1_5_w8_bf16_lm_head_cpu_embedding",
            "backend": "TorchAO prequantized weight-only tensor subclass",
            "algorithm": "symmetric per-output-channel INT8 weight-only",
            "weight_bits": 8,
            "activation_dtype": str(dtype),
            "activation_quantization": None,
            "prequantized_checkpoint_loaded": True,
            "hf_quantizer_pre_quantized": True,
            "runtime_quantization_performed": False,
            "runtime_quantize_calls": counter["calls"],
            "artifact_path": str(artifact),
            "artifact_manifest_sha256": manifest["verified_manifest_sha256"],
            "artifact_schema_version": manifest["schema_version"],
            "constructor_assets": str(constructor),
            "processor_assets": str(
                (artifact / PROCESSOR_ASSET_RELATIVE_PATH).resolve()
            ),
        }
    )
    return model, summary


def export_prequantized_checkpoint(
    source_checkpoint: str | Path,
    output_path: str | Path,
    *,
    constructor_metadata_path: str | Path,
    processor_metadata_path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    max_shard_size: str = DEFAULT_MAX_SHARD_SIZE,
) -> dict[str, Any]:
    if device.type != "cuda" or dtype != torch.bfloat16:
        raise RuntimeError("export requires CUDA with BF16 source weights")
    source = Path(source_checkpoint).expanduser().resolve()
    source_validation = validate_source_checkpoint(source)
    output = Path(output_path).expanduser().resolve()
    if not output.is_relative_to(JM_ROOT):
        raise ValueError(f"artifact must stay below {JM_ROOT}: {output}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite artifact: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.incomplete-{os.getpid()}")
    staging.mkdir(parents=False)

    _install_offline_config_guard()
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from torchao.quantization import Int8WeightOnlyConfig
    from transformers import TorchAoConfig

    quantization_config = TorchAoConfig(
        Int8WeightOnlyConfig(group_size=None, set_inductor_config=True),
        modules_to_not_convert=list(SKIP_MODULES),
    )
    target_device: int | torch.device = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    model = Alpamayo1_5.from_pretrained(
        source,
        dtype=dtype,
        attn_implementation="sdpa",
        device_map={"": target_device},
        low_cpu_mem_usage=True,
        local_files_only=True,
        quantization_config=quantization_config,
    )
    validation = validate_alpamayo15_w8_bf16_model(model, dtype=dtype)
    if validation["quantized_linear_count"] != len(EXPECTED_QUANTIZED_LINEAR_NAMES):
        raise RuntimeError(f"unexpected quantized count: {validation}")
    model.save_pretrained(
        staging,
        safe_serialization=False,
        max_shard_size=max_shard_size,
    )
    _copy_metadata(
        Path(constructor_metadata_path),
        staging / CONSTRUCTOR_ASSET_RELATIVE_PATH,
    )
    _copy_metadata(
        Path(processor_metadata_path),
        staging / PROCESSOR_ASSET_RELATIVE_PATH,
    )
    validate_serialized_quantization_config(
        json.loads((staging / "config.json").read_text(encoding="utf-8"))
    )
    files = _file_entries(staging)
    manifest: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "status": "complete",
        "created_at": utc_now(),
        "source": {
            **source_validation,
            "repo_id": DEFAULT_SOURCE_REPO,
            "revision": source.name,
        },
        "format": {
            "transformers_pretrained_directory": True,
            "safe_serialization": False,
            "weights_only_load": True,
            "max_shard_size": max_shard_size,
        },
        "quantization": {
            **expected_quantization_config(),
            "algorithm": "symmetric per-output-channel INT8 weight-only",
            "scope": "vlm.model.language_model.layers.*",
            "quantized_linear_count": len(EXPECTED_QUANTIZED_LINEAR_NAMES),
            "quantized_linear_names": list(EXPECTED_QUANTIZED_LINEAR_NAMES),
            "vision_dtype": str(dtype),
            "lm_head_dtype": str(dtype),
            "lm_head_quantized": False,
            "embedding_dtype": str(dtype),
            "embedding_quantized": False,
            "cpu_embedding_offload_reapplied_after_load": True,
            "action_path_dtype": str(dtype),
            "kv_cache_dtype": str(dtype),
        },
        "assets": {
            "constructor": {
                "repo_id": DEFAULT_CONSTRUCTOR_REPO,
                "revision": Path(constructor_metadata_path).resolve().name,
                "path": CONSTRUCTOR_ASSET_RELATIVE_PATH.as_posix(),
            },
            "processor": {
                "repo_id": DEFAULT_PROCESSOR_REPO,
                "revision": Path(processor_metadata_path).resolve().name,
                "path": PROCESSOR_ASSET_RELATIVE_PATH.as_posix(),
            },
        },
        "environment": {
            "packages": package_versions(),
            "platform": platform.platform(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_device_name": torch.cuda.get_device_name(device),
        },
        "export_validation": {
            "quantized_linear_count": validation["quantized_linear_count"],
            "vision_linear_count": validation["vision_linear_count"],
            "lm_head_dtype": validation["lm_head_dtype"],
            "embedding_dtype": validation["embedding_dtype"],
            **model_storage_summary(model),
        },
        "files": files,
        "total_file_bytes": sum(entry["bytes"] for entry in files),
    }
    write_json(staging / MANIFEST_FILENAME, manifest)
    (staging / COMPLETED_FILENAME).write_text(utc_now() + "\n", encoding="utf-8")
    verify_artifact(staging, verify_hashes=True, strict_versions=True)
    staging.rename(output)
    manifest["artifact_path"] = str(output)
    manifest["manifest_sha256"] = sha256_file(output / MANIFEST_FILENAME)
    return manifest


if len(EXPECTED_QUANTIZED_LINEAR_NAMES) != 252:
    raise AssertionError("Alpamayo 1.5 W8 target contract must contain 252 names")
