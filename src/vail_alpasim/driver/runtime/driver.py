#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Start AlpaSim with the standalone Alpamayo 1.5 W8 model registered."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

BUNDLE_ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = BUNDLE_ROOT / "vendor"
DEFAULT_ARTIFACT = BUNDLE_ROOT / "artifacts/alpamayo15_w8_bf16_lm_head_prequantized"
DEFAULT_CONFIG = BUNDLE_ROOT / "config"
EXPECTED_ALPASIM_DISTRIBUTIONS = {
    "alpasim-driver": "0.51.0",
    "alpasim-grpc": "0.54.0",
    "alpasim-plugins": "0.1.0",
}
EXPECTED_ALPASIM_PRIVATE_API_SHA256 = {
    "alpasim_driver.main": (
        "16e086ece281ac026076c131893fdb4ff2c86893a46c8dae842e9ddbc9962aaa"
    ),
    "alpasim_driver.frame_cache": (
        "cbd5c23f199b9cd9129535979f6815330124765d0aa9101aa05886cf372ee6d4"
    ),
    "alpasim_driver.models.alpamayo_base": (
        "7a1a77d69282e41a7f8974014c1c0838ad095462a2ad6f63c648ec0c252dd0c9"
    ),
    "alpasim_driver.models.base": (
        "9c15c3f081440f73dc13528c545a95a3429540fc7371f37bfe50fcbbc2c85b7e"
    ),
    "alpasim_driver.models.alpamayo1_5_model": (
        "453b8dafb6664c265af9037a3b10d60586552a33afa4c1bdab65ab35c2ee0e29"
    ),
}


def _bootstrap() -> None:
    if not VENDOR_ROOT.is_dir():
        raise RuntimeError(f"bundled runtime packages are missing: {VENDOR_ROOT}")
    import_roots = [VENDOR_ROOT]
    if not __package__:
        import_roots.insert(0, BUNDLE_ROOT)
    for import_root in import_roots:
        import_path = str(import_root)
        if import_path not in sys.path:
            sys.path.insert(0, import_path)
    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "UV_OFFLINE",
    ):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    os.environ.setdefault("MPLCONFIGDIR", f"/tmp/jm_a15_w8_mpl_{os.getpid()}")
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(name, "1")
    sys.dont_write_bytecode = True
    os.environ.setdefault("JM_A15_W8_ARTIFACT", str(DEFAULT_ARTIFACT.resolve()))
    os.environ.setdefault(
        "JM_A15_W8_GUARD_REPORT",
        f"/tmp/jm_a15_w8_guard_{os.getpid()}.json",
    )


_bootstrap()

if __package__:
    from .alpamayo15_runtime.adaptive_model import AdaptivePrequantizedW8AlpamayoModel
    from .alpamayo15_runtime.loader import verify_artifact, write_json
    from .alpamayo15_runtime.model import MODEL_NAME, PrequantizedW8AlpamayoModel
    from .alpamayo15_runtime.vendor import verify_torchao_vendor
else:
    from alpamayo15_runtime.adaptive_model import AdaptivePrequantizedW8AlpamayoModel
    from alpamayo15_runtime.loader import verify_artifact, write_json
    from alpamayo15_runtime.model import MODEL_NAME, PrequantizedW8AlpamayoModel
    from alpamayo15_runtime.vendor import verify_torchao_vendor


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _report_path() -> Path:
    return Path(os.environ["JM_A15_W8_GUARD_REPORT"]).expanduser().resolve()


def _read_report() -> dict[str, Any]:
    path = _report_path()
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _update_report(**values: Any) -> None:
    payload = _read_report()
    payload.update(values)
    write_json(_report_path(), payload)


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no", "off", ""}


def _prepare_adaptive_environment() -> bool:
    """Install and enforce the release temporal/image cache contract."""
    os.environ.setdefault("JM_ADAPTIVE_CACHE", "1")
    os.environ.setdefault("JM_ADAPTIVE_IMAGE_PREWARM", "1")
    os.environ.setdefault("JM_ADAPTIVE_TARGET_DRIVE_S", "0.08")
    os.environ.setdefault("JM_FIXED_CACHE_TICKS", "32")
    os.environ.setdefault("JM_ADAPTIVE_PLAN_TAIL_TICKS", "7")
    os.environ.setdefault("JM_ADAPTIVE_PREWARM_QUEUE_GROUPS", "8")
    enabled = _env_flag("JM_ADAPTIVE_CACHE", True)
    image_prewarm_enabled = _env_flag("JM_ADAPTIVE_IMAGE_PREWARM", True)
    if not enabled:
        raise RuntimeError(
            "JM_ADAPTIVE_CACHE=0 violates this release's required temporal "
            "action-cache contract"
        )
    if not image_prewarm_enabled:
        raise RuntimeError(
            "JM_ADAPTIVE_IMAGE_PREWARM=0 violates this release's required "
            "CPU image-cache contract"
        )
    if "JM_ADAPTIVE_METRICS_PATH" not in os.environ:
        output = os.environ.get("JM_A15_W8_DRIVER_OUTPUT")
        if output:
            metrics = Path(output).expanduser().resolve() / "adaptive-cache.jsonl"
        else:
            metrics = _report_path().with_name("adaptive-cache.jsonl")
        os.environ["JM_ADAPTIVE_METRICS_PATH"] = str(metrics)
    return enabled


def _verify_alpasim_runtime_contract() -> dict[str, Any]:
    """Pin the private stock APIs used by the adaptive service/model adapter."""
    distributions = {name: version(name) for name in EXPECTED_ALPASIM_DISTRIBUTIONS}
    if distributions != EXPECTED_ALPASIM_DISTRIBUTIONS:
        raise RuntimeError(
            "AlpaSim distribution contract mismatch: "
            f"expected={EXPECTED_ALPASIM_DISTRIBUTIONS}, actual={distributions}"
        )

    sources: dict[str, dict[str, str]] = {}
    for module_name, expected_sha256 in EXPECTED_ALPASIM_PRIVATE_API_SHA256.items():
        module = import_module(module_name)
        source_value = getattr(module, "__file__", None)
        if not source_value:
            raise RuntimeError(f"could not locate AlpaSim module source: {module_name}")
        source = Path(source_value).resolve()
        actual_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"AlpaSim private API source mismatch for {module_name}: "
                f"expected={expected_sha256}, actual={actual_sha256}"
            )
        sources[module_name] = {
            "path": str(source),
            "sha256": actual_sha256,
        }
    return {
        "status": "pass",
        "distributions": distributions,
        "private_api_sources": sources,
    }


def _install_lifetime_quantize_tripwire() -> tuple[Any, Any]:
    import torchao.quantization as torchao_quantization
    from torchao.quantization import quant_api

    original_public = torchao_quantization.quantize_
    original_api = quant_api.quantize_

    def forbidden(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        payload = _read_report()
        payload.update(
            {
                "status": "quantize_violation",
                "quantize_calls": int(payload.get("quantize_calls", 0)) + 1,
                "runtime_quantization_performed": True,
                "quantize_violation_at": _utc_now(),
            }
        )
        write_json(_report_path(), payload)
        raise RuntimeError("TorchAO quantize_ is forbidden in this release driver")

    torchao_quantization.quantize_ = forbidden
    quant_api.quantize_ = forbidden
    return original_public, original_api


def _restore_quantize(original_public: Any, original_api: Any) -> None:
    import torchao.quantization as torchao_quantization
    from torchao.quantization import quant_api

    torchao_quantization.quantize_ = original_public
    quant_api.quantize_ = original_api


def _prepare_hydra_arguments() -> None:
    has_config_path = any(arg.startswith("--config-path") for arg in sys.argv[1:])
    has_config_name = any(arg.startswith("--config-name") for arg in sys.argv[1:])
    if not has_config_path:
        sys.argv.append(f"--config-path={DEFAULT_CONFIG}")
    if not has_config_name:
        sys.argv.append("--config-name=driver")


def _run_registered_driver(
    *,
    driver_main: Any,
    adaptive_enabled: bool,
    adaptive_service: Any | None,
) -> None:
    """Install process-local registry/service overrides and always restore them."""
    available = driver_main.model_registry.get_available()
    existing = available.get(MODEL_NAME)
    allowed_models = {
        None,
        PrequantizedW8AlpamayoModel,
        AdaptivePrequantizedW8AlpamayoModel,
    }
    if existing not in allowed_models:
        raise RuntimeError(f"model registry name collision: {MODEL_NAME}")
    selected_model = (
        AdaptivePrequantizedW8AlpamayoModel
        if adaptive_enabled
        else PrequantizedW8AlpamayoModel
    )
    original_service = driver_main.EgoDriverService
    try:
        available[MODEL_NAME] = selected_model
        if adaptive_service is not None:
            driver_main.EgoDriverService = adaptive_service
        _prepare_hydra_arguments()
        driver_main.main()
    finally:
        driver_main.EgoDriverService = original_service
        if existing is None:
            available.pop(MODEL_NAME, None)
        else:
            available[MODEL_NAME] = existing


def main() -> None:
    artifact = Path(os.environ["JM_A15_W8_ARTIFACT"]).expanduser().resolve()
    os.environ["JM_A15_W8_ARTIFACT"] = str(artifact)
    adaptive_enabled = _prepare_adaptive_environment()
    vendor_verification = verify_torchao_vendor(VENDOR_ROOT)
    _update_report(
        schema_version=2,
        status="verifying_artifact",
        started_at=_utc_now(),
        artifact_path=str(artifact),
        guard_installed=False,
        quantize_calls=0,
        runtime_quantization_performed=False,
        torchao_vendor_verification=vendor_verification,
        adaptive_runtime_contract={
            "enabled": adaptive_enabled,
            "dynamic_temporal_cache": False,
            "fixed_temporal_cache": adaptive_enabled,
            "fixed_interval_ticks": int(os.environ["JM_FIXED_CACHE_TICKS"]),
            "cpu_image_prewarm": adaptive_enabled
            and _env_flag("JM_ADAPTIVE_IMAGE_PREWARM", True),
            "vision_feature_cache": False,
            "target_drive_seconds": float(os.environ["JM_ADAPTIVE_TARGET_DRIVE_S"]),
            "max_interval_ticks": int(os.environ["JM_FIXED_CACHE_TICKS"]),
            "plan_tail_ticks": int(os.environ["JM_ADAPTIVE_PLAN_TAIL_TICKS"]),
            "metrics_path": os.environ.get("JM_ADAPTIVE_METRICS_PATH"),
        },
    )
    manifest = verify_artifact(
        artifact,
        verify_hashes=_env_flag("JM_A15_W8_VERIFY_HASHES", True),
        strict_versions=True,
    )
    _update_report(
        status="artifact_verified",
        artifact_verified_at=_utc_now(),
        artifact_manifest_sha256=manifest["verified_manifest_sha256"],
        artifact_file_count=manifest["verified_file_count"],
        artifact_hashes_verified=manifest["verified_hashes"],
    )

    original_public, original_api = _install_lifetime_quantize_tripwire()
    _update_report(
        status="guard_armed",
        guard_installed=True,
        guard_armed_at=_utc_now(),
    )
    try:
        from alpasim_driver import main as driver_main

        alpasim_contract = _verify_alpasim_runtime_contract()
        _update_report(alpasim_runtime_contract=alpasim_contract)
        adaptive_service = None
        if adaptive_enabled:
            # Import after driver_main so the subclass captures the unpatched
            # stock service, then replace the constructor used by Hydra main.
            if __package__:
                from .alpamayo15_runtime.adaptive_service import (
                    AdaptiveCachingEgoDriverService,
                )
            else:
                from alpamayo15_runtime.adaptive_service import (
                    AdaptiveCachingEgoDriverService,
                )

            adaptive_service = AdaptiveCachingEgoDriverService
        _run_registered_driver(
            driver_main=driver_main,
            adaptive_enabled=adaptive_enabled,
            adaptive_service=adaptive_service,
        )
    finally:
        _restore_quantize(original_public, original_api)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        try:
            _update_report(
                status="failed",
                failed_at=_utc_now(),
                error_type=type(exc).__name__,
                error=str(exc),
            )
        except Exception as report_error:  # noqa: BLE001
            print(f"could not update guard report: {report_error}", file=sys.stderr)
        raise
