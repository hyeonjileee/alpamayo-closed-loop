# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Challenge entry point for the immutable W8/BF16-lm-head release bundle.

This module deliberately contains no heavyweight imports at module import time.  It
first redirects runtime writes to the challenge-provided tmpfs, bridges the
``ALPASIM_DRIVER_*`` environment variables, and starts the gRPC server.  Artifact
verification and CUDA model construction then run in a background thread.  Until
that work finishes every RPC returns ``UNAVAILABLE``; in particular this lets the
runtime's version probe wait without racing model initialization.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import logging
import os
import signal
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

LOGGER = logging.getLogger("jm_w8_challenge")

_CACHE_ENV_DEFAULTS = {
    "XDG_CACHE_HOME": "/tmp/.cache",
    "TORCH_HOME": "/tmp/torch",
    "TORCH_EXTENSIONS_DIR": "/tmp/torch-extensions",
    "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor",
    "HF_HOME": "/tmp/huggingface",
    "HUGGINGFACE_HUB_CACHE": "/tmp/huggingface/hub",
    "TRANSFORMERS_CACHE": "/tmp/huggingface/transformers",
    "HF_DATASETS_CACHE": "/tmp/huggingface/datasets",
    "MPLCONFIGDIR": "/tmp/matplotlib",
    "CUDA_CACHE_PATH": "/tmp/cuda-cache",
    "CUPY_CACHE_DIR": "/tmp/cupy",
    "TRITON_CACHE_DIR": "/tmp/triton",
    "NUMBA_CACHE_DIR": "/tmp/numba",
    "JOBLIB_TEMP_FOLDER": "/tmp/joblib",
    "ALPASIM_DRIVER_LOG_DIR": "/tmp/jm-w8-driver/logs",
    "JM_A15_W8_DRIVER_OUTPUT": "/tmp/jm-w8-driver/output",
    "TMPDIR": "/tmp",
}

_THREAD_ENV_DEFAULTS = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TORCH_NUM_THREADS": "1",
    "TORCH_NUM_INTEROP_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}

_OFFLINE_ENV_DEFAULTS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "UV_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def configure_environment(env: dict[str, str] | None = None) -> dict[str, str]:
    """Install challenge-safe defaults and bridge the evaluator's endpoint.

    Existing values win so the same image remains debuggable locally.  The
    returned mapping contains the effective host and port and is convenient for
    tests and startup logging.
    """

    target = os.environ if env is None else env
    for key, value in {
        **_CACHE_ENV_DEFAULTS,
        **_THREAD_ENV_DEFAULTS,
        **_OFFLINE_ENV_DEFAULTS,
    }.items():
        target.setdefault(key, value)

    challenge_host = target.get(
        "ALPASIM_DRIVER_HOST", target.get("JM_A15_W8_DRIVER_HOST", "0.0.0.0")
    )
    challenge_port = target.get(
        "ALPASIM_DRIVER_PORT", target.get("JM_A15_W8_DRIVER_PORT", "6789")
    )
    try:
        port = int(challenge_port)
    except ValueError as exc:
        raise ValueError(
            f"ALPASIM_DRIVER_PORT must be an integer, got {challenge_port!r}"
        ) from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"ALPASIM_DRIVER_PORT is out of range: {port}")

    # The evaluator-provided contract is authoritative.  ``JM_*`` remains a
    # convenient local override only when the challenge variable is absent.
    target["JM_A15_W8_DRIVER_HOST"] = challenge_host
    target["JM_A15_W8_DRIVER_PORT"] = str(port)
    target.setdefault("JM_A15_W8_GUARD_REPORT", "/tmp/jm-w8-driver/guard-report.json")
    target.setdefault(
        "JM_ADAPTIVE_METRICS_PATH", "/tmp/jm-w8-driver/adaptive-cache.jsonl"
    )
    target.setdefault("JM_FIXED_CACHE_TICKS", "32")
    return {
        "host": target["JM_A15_W8_DRIVER_HOST"],
        "port": target["JM_A15_W8_DRIVER_PORT"],
    }


def resolve_bundle_root(explicit: str | None = None) -> Path:
    """Find the golden bundle in both the repository and submission image."""

    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("JM_A15_W8_BUNDLE_ROOT"):
        candidates.append(Path(os.environ["JM_A15_W8_BUNDLE_ROOT"]))
    candidates.extend(
        [
            Path(__file__).resolve().parent,
            Path("/app/alpamayo15_w8_bf16_lm_head_bundle"),
        ]
    )
    for candidate in candidates:
        root = candidate.expanduser().resolve()
        if (root / "driver.py").is_file() and (root / "config/driver.yaml").is_file():
            return root
    rendered = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"could not locate W8 bundle; checked: {rendered}")


def prepare_write_directories(env: dict[str, str] | None = None) -> None:
    """Create only bounded writable directories under ``/tmp``."""

    target = os.environ if env is None else env
    keys = tuple(_CACHE_ENV_DEFAULTS) + (
        "JM_A15_W8_DRIVER_OUTPUT",
        "JM_ADAPTIVE_METRICS_PATH",
        "JM_A15_W8_GUARD_REPORT",
    )
    for key in keys:
        value = target.get(key)
        if not value:
            continue
        path = Path(value)
        directory = path.parent if path.suffix else path
        directory.mkdir(parents=True, exist_ok=True)


def _load_golden_driver(bundle_root: Path) -> ModuleType:
    """Import the release driver without copying or modifying golden code."""

    root_value = str(bundle_root)
    if root_value not in sys.path:
        sys.path.insert(0, root_value)
    module_name = "_jm_w8_golden_driver"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(
        module_name, bundle_root / "driver.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import golden driver from {bundle_root}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _load_config(bundle_root: Path) -> Any:
    """Load the release YAML without Hydra's writable run-directory machinery."""

    from alpasim_driver.schema import DriverConfig
    from omegaconf import OmegaConf

    raw = OmegaConf.load(bundle_root / "config/driver.yaml")
    cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig), raw)
    cfg.host = os.environ["JM_A15_W8_DRIVER_HOST"]
    cfg.port = int(os.environ["JM_A15_W8_DRIVER_PORT"])
    cfg.output_dir = os.environ["JM_A15_W8_DRIVER_OUTPUT"]
    OmegaConf.resolve(cfg)
    return cfg


@dataclass
class LoadedRuntime:
    """The live stock service and process-level patches that it owns."""

    service: Any
    golden_driver: ModuleType
    original_quantize_public: Any
    original_quantize_api: Any

    async def close(self) -> None:
        try:
            await self.service.stop_worker()
        finally:
            self.golden_driver._restore_quantize(
                self.original_quantize_public,
                self.original_quantize_api,
            )


def load_runtime(bundle_root: Path, loop: asyncio.AbstractEventLoop) -> LoadedRuntime:
    """Verify the artifact and construct one adaptive GPU service.

    This is intentionally synchronous: ``serve`` runs it with
    :func:`asyncio.to_thread` after the gRPC listener is active.
    """

    golden = _load_golden_driver(bundle_root)
    artifact = Path(os.environ["JM_A15_W8_ARTIFACT"]).expanduser().resolve()
    adaptive_enabled = golden._prepare_adaptive_environment()
    if not adaptive_enabled:
        raise RuntimeError("challenge release requires JM_ADAPTIVE_CACHE=1")

    vendor_verification = golden.verify_torchao_vendor(golden.VENDOR_ROOT)
    golden._update_report(
        schema_version=2,
        status="verifying_artifact",
        started_at=_utc_now(),
        artifact_path=str(artifact),
        guard_installed=False,
        quantize_calls=0,
        runtime_quantization_performed=False,
        torchao_vendor_verification=vendor_verification,
        challenge_adapter={
            "server_first": True,
            "background_model_load": True,
            "host": os.environ["JM_A15_W8_DRIVER_HOST"],
            "port": int(os.environ["JM_A15_W8_DRIVER_PORT"]),
        },
    )
    manifest = golden.verify_artifact(
        artifact,
        verify_hashes=golden._env_flag("JM_A15_W8_VERIFY_HASHES", True),
        strict_versions=True,
    )
    golden._update_report(
        status="artifact_verified",
        artifact_verified_at=_utc_now(),
        artifact_manifest_sha256=manifest["verified_manifest_sha256"],
        artifact_file_count=manifest["verified_file_count"],
        artifact_hashes_verified=manifest["verified_hashes"],
    )

    original_public, original_api = golden._install_lifetime_quantize_tripwire()
    golden._update_report(
        status="guard_armed",
        guard_installed=True,
        guard_armed_at=_utc_now(),
    )
    try:
        import torch
        from alpamayo15_runtime.adaptive_model import (
            AdaptivePrequantizedW8AlpamayoModel,
        )
        from alpamayo15_runtime.adaptive_service import AdaptiveCachingEgoDriverService
        from alpamayo15_runtime.model import MODEL_NAME, PrequantizedW8AlpamayoModel
        from alpasim_driver import main as driver_main

        torch.set_num_threads(max(1, int(os.environ["TORCH_NUM_THREADS"])))
        torch.set_num_interop_threads(
            max(1, int(os.environ["TORCH_NUM_INTEROP_THREADS"]))
        )
        contract = golden._verify_alpasim_runtime_contract()
        golden._update_report(
            alpasim_runtime_contract=contract,
        )

        cfg = _load_config(bundle_root)
        available = driver_main.model_registry.get_available()
        existing = available.get(MODEL_NAME)
        allowed = {
            None,
            PrequantizedW8AlpamayoModel,
            AdaptivePrequantizedW8AlpamayoModel,
        }
        if existing not in allowed:
            raise RuntimeError(f"model registry name collision: {MODEL_NAME}")
        try:
            available[MODEL_NAME] = AdaptivePrequantizedW8AlpamayoModel
            service = AdaptiveCachingEgoDriverService(cfg=cfg, loop=loop)
        finally:
            if existing is None:
                available.pop(MODEL_NAME, None)
            else:
                available[MODEL_NAME] = existing

        golden._update_report(
            status="ready",
            ready_at=_utc_now(),
            challenge_adapter_ready=True,
        )
        return LoadedRuntime(
            service=service,
            golden_driver=golden,
            original_quantize_public=original_public,
            original_quantize_api=original_api,
        )
    except BaseException:
        golden._restore_quantize(original_public, original_api)
        raise


class ReadinessProxy:
    """gRPC servicer that exposes a stable endpoint while the model loads."""

    def __init__(self, unavailable_code: Any) -> None:
        self._unavailable_code = unavailable_code
        self._runtime: LoadedRuntime | None = None
        self._load_error: BaseException | None = None

    @property
    def runtime(self) -> LoadedRuntime | None:
        return self._runtime

    def install(self, runtime: LoadedRuntime) -> None:
        if self._runtime is not None or self._load_error is not None:
            raise RuntimeError("readiness proxy was already resolved")
        self._runtime = runtime

    def fail(self, exc: BaseException) -> None:
        if self._runtime is not None or self._load_error is not None:
            raise RuntimeError("readiness proxy was already resolved")
        self._load_error = exc

    async def _call(self, name: str, request: Any, context: Any) -> Any:
        if self._load_error is not None:
            await context.abort(
                self._unavailable_code,
                f"JM W8 model failed to load: {self._load_error}",
            )
        if self._runtime is None:
            await context.abort(
                self._unavailable_code,
                "JM W8 model is still loading",
            )
        runtime = self._runtime
        if runtime is None:  # pragma: no cover - abort() should always raise
            raise RuntimeError("gRPC abort returned unexpectedly")
        return await getattr(runtime.service, name)(request, context)

    async def start_session(self, request: Any, context: Any) -> Any:
        return await self._call("start_session", request, context)

    async def close_session(self, request: Any, context: Any) -> Any:
        return await self._call("close_session", request, context)

    async def submit_image_observation(self, request: Any, context: Any) -> Any:
        return await self._call("submit_image_observation", request, context)

    async def submit_egomotion_observation(self, request: Any, context: Any) -> Any:
        return await self._call("submit_egomotion_observation", request, context)

    async def submit_route(self, request: Any, context: Any) -> Any:
        return await self._call("submit_route", request, context)

    async def submit_recording_ground_truth(self, request: Any, context: Any) -> Any:
        return await self._call("submit_recording_ground_truth", request, context)

    async def drive(self, request: Any, context: Any) -> Any:
        return await self._call("drive", request, context)

    async def get_version(self, request: Any, context: Any) -> Any:
        return await self._call("get_version", request, context)


async def _load_after_server_start(
    bundle_root: Path,
    loop: asyncio.AbstractEventLoop,
    proxy: ReadinessProxy,
) -> None:
    try:
        runtime = await asyncio.to_thread(load_runtime, bundle_root, loop)
    except BaseException as exc:
        proxy.fail(exc)
        LOGGER.exception("JM W8 model load failed")
        return
    proxy.install(runtime)
    LOGGER.info("JM W8 model is ready")


async def serve(bundle_root: Path) -> None:
    """Start the endpoint first, then load the model in the background."""

    endpoint = configure_environment()
    from alpasim_grpc.v0.egodriver_pb2_grpc import (
        add_EgodriverServiceServicer_to_server,
    )

    import grpc

    server = grpc.aio.server()
    proxy = ReadinessProxy(grpc.StatusCode.UNAVAILABLE)
    add_EgodriverServiceServicer_to_server(proxy, server)
    address = f"{endpoint['host']}:{endpoint['port']}"
    bound_port = server.add_insecure_port(address)
    if bound_port == 0:
        raise RuntimeError(f"could not bind gRPC server to {address}")
    await server.start()
    LOGGER.info("JM W8 challenge endpoint listening on %s", address)

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass

    loader_task = asyncio.create_task(
        _load_after_server_start(bundle_root, loop, proxy),
        name="jm-w8-model-loader",
    )
    server_task = asyncio.create_task(
        server.wait_for_termination(),
        name="jm-w8-grpc-server",
    )
    signal_task = asyncio.create_task(stop_event.wait(), name="jm-w8-signal-wait")
    try:
        await asyncio.wait(
            {server_task, signal_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        signal_task.cancel()
        if not server_task.done():
            await server.stop(grace=5.0)
        server_task.cancel()
        if not loader_task.done():
            loader_task.cancel()
        await asyncio.gather(
            server_task, loader_task, signal_task, return_exceptions=True
        )
        if proxy.runtime is not None:
            await proxy.runtime.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-root",
        help="override JM_A15_W8_BUNDLE_ROOT (primarily for local validation)",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the resolved endpoint and bundle root without importing CUDA",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    endpoint = configure_environment()
    sys.dont_write_bytecode = True
    prepare_write_directories()
    bundle_root = resolve_bundle_root(args.bundle_root)
    os.environ.setdefault("JM_A15_W8_BUNDLE_ROOT", str(bundle_root))
    os.environ.setdefault(
        "JM_A15_W8_ARTIFACT",
        str(
            (
                bundle_root / "artifacts/alpamayo15_w8_bf16_lm_head_prequantized"
            ).resolve()
        ),
    )

    if args.print_config:
        print(
            f"bundle_root={bundle_root}\n"
            f"host={endpoint['host']}\n"
            f"port={endpoint['port']}\n"
            f"artifact={os.environ['JM_A15_W8_ARTIFACT']}"
        )
        return 0

    logging.basicConfig(
        level=getattr(logging, os.environ.get("JM_A15_W8_LOG_LEVEL", "INFO").upper()),
        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    asyncio.run(serve(bundle_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
