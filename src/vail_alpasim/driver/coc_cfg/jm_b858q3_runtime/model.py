"""Adaptive fixed-32 Alpamayo with route-conditioned B858 Q3 CoC-CFG."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from alpamayo1_5.models.token_utils import to_special_token
from alpasim_driver.models.alpamayo_base import CAMERA_NAME_TO_INDEX

from alpamayo15_runtime.adaptive_image_cache import ImageCacheResult
from alpamayo15_runtime.adaptive_model import (
    _ACTIVE_SESSION,
    AdaptivePrequantizedW8AlpamayoModel,
)
from alpamayo15_runtime.model import _update_runtime_report
from q2b04 import modeling
from q2b04.q_policy import QEnsemblePolicy
from q2b04.q_policy import make_state as canonical_make_state
from route_nav.alpamayo15 import (
    CONTINUE_STRAIGHT,
    create_navigation_message,
    replace_cached_navigation_tokens,
)
from route_nav.prompt_context import current_navigation_text

SCHEMA = "jm_b858_q3_route_fixed32_v1"
GENERATION_SEEDS = (42, 123, 1042, 2042, 3042)
GENERATION_TOP_P = 0.8
GENERATION_TEMPERATURE = 0.8
GENERATION_MAX_TOKENS = 128
DIFFUSION_SEED = 42
SPECIAL_TOKEN = re.compile(r"<\|[^>]+?\|>")
# Release note (alpamayo-closed-loop): checksums of the released seed files. They are the submitted files with the
# server paths in their stored training record replaced by placeholders (weights unchanged); the submitted images
# check the original files: 31761d4a..., 97121632..., 411c2a24..., 8355e534... (environment/layouts/v1.tsv).
EXPECTED_CHECKPOINT_SHA256 = (
    "210f4b46bb0e6e924a5f6adc0d91aee6f76f3a67750cb907763e29c70079af64",
    "4eeb13bd87cb2e03988b1cfc35ed30cba90c0dd011179f3697099c4d223807a4",
    "ca1edcf0c8405fcaf918f2444acb24396de95d12c21803270a777f56d302e907",
    "9452528dbbba1bf1068c868e20f20a3fe8183013285ac8de5473a7d872e3ca05",
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_coc_text(text: str) -> str:
    return " ".join(SPECIAL_TOKEN.sub(" ", text).split())


def _append_jsonl(path: Path, payload: dict[str, Any], lock: threading.Lock) -> None:
    encoded = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    with lock:
        descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            if os.write(descriptor, encoded) != len(encoded):
                raise OSError("short JSONL write")
        finally:
            os.close(descriptor)


def q_command(nav_text: str) -> str:
    normalized = nav_text.strip().lower()
    if normalized == "continue straight":
        return "Go Straight"
    if normalized.startswith("turn left in "):
        return "Turn Left"
    if normalized.startswith("turn right in "):
        return "Turn Right"
    raise ValueError(f"route navigator emitted unsupported text: {nav_text!r}")


def make_command_state(
    command: str,
    step_idx: int,
    n_steps: int,
    t_value: float,
    dt_value: float,
    base_weight: float,
    previous_weight: float,
    x: torch.Tensor,
    v_coc: torch.Tensor,
    v_prompt: torch.Tensor,
) -> np.ndarray:
    state = canonical_make_state(
        command,
        step_idx,
        n_steps,
        t_value,
        dt_value,
        base_weight,
        previous_weight,
        x.detach().cpu(),
        v_coc.detach().cpu(),
        v_prompt.detach().cpu(),
    )
    if state.shape != (293,) or not np.isfinite(state).all():
        raise RuntimeError(f"invalid Q state: shape={state.shape}")
    return state


modeling.make_state = make_command_state


class Float32QEnsemblePolicy(QEnsemblePolicy):
    """Keep the small Q networks in FP32 inside the BF16 inference scope."""

    def predict(
        self, scene_feature: float, raw_state: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        with torch.autocast(device_type=self.device.type, enabled=False):
            return super().predict(scene_feature, raw_state)


def validate_q_root(root: Path) -> tuple[list[Path], dict[str, Any]]:
    root = root.expanduser().resolve()
    manifest_path = root / "experiment_manifest.json"
    validation_path = root / "validation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    checkpoints = sorted(root.glob("seed*.pt"))
    hashes = tuple(_sha256_file(path) for path in checkpoints)
    if not (
        manifest.get("status") == "complete"
        and manifest.get("arm") == "B858"
        and manifest.get("stage") == "q3"
        and validation.get("status") == "valid"
        and validation.get("members") == 4
        and len(checkpoints) == 4
        and tuple(manifest.get("checkpoint_sha256", ())) == hashes
        and hashes == EXPECTED_CHECKPOINT_SHA256
        and manifest.get("inference", {}).get("action_penalty") == 0.0
    ):
        raise RuntimeError("B858 Q3 checkpoint contract mismatch")
    for path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        normalization = checkpoint.get("normalization", {})
        decision = checkpoint.get("decision_config", {})
        if (
            normalization.get("scene_feature_mode") != "raw_perplexity"
            or decision.get("action_penalty") != 0.0
        ):
            raise RuntimeError(f"invalid B858 Q3 inference metadata: {path.name}")
    return checkpoints, {
        "arm": "B858",
        "stage": "q3",
        "manifest_sha256": _sha256_file(manifest_path),
        "validation_sha256": _sha256_file(validation_path),
        "checkpoint_sha256": list(hashes),
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _RouteAwareContextImageCache:
    """Reuse cached image tensors while replacing only the current route text."""

    def __init__(self, base_cache: Any, tokenizer: Any) -> None:
        self._base_cache = base_cache
        self._tokenizer = tokenizer

    def prepare(self, frames: list[tuple[str, int, Any]]) -> ImageCacheResult:
        result = self._base_cache.prepare(frames)
        tokenized = replace_cached_navigation_tokens(
            result.tokenized_data,
            tokenizer=self._tokenizer,
            nav_text=current_navigation_text(),
            template_nav_text=CONTINUE_STRAIGHT,
        )
        return ImageCacheResult(
            tokenized_data=tokenized,
            stages_ms=result.stages_ms,
            cache=result.cache,
        )


class B858Q3RouteAdaptiveModel(AdaptivePrequantizedW8AlpamayoModel):
    """Successful fixed-32 runtime plus online route and B858 Q3 CoC-CFG."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        audit_value = os.environ.get(
            "JM_COC_Q_AUDIT_PATH", "/tmp/jm-w8-driver/b858-q3-audit.jsonl"
        )
        self._audit_path = Path(audit_value).expanduser().resolve()
        if not self._audit_path.is_relative_to(Path("/tmp")):
            raise RuntimeError("B858 Q3 audit path must remain under /tmp")
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._audit_lock = threading.Lock()
        self._inference_call_index = 0

        super().__init__(*args, **kwargs)

        q_root_value = os.environ.get("JM_B858_Q3_ROOT")
        if not q_root_value:
            raise RuntimeError("JM_B858_Q3_ROOT is required")
        checkpoints, contract = validate_q_root(Path(q_root_value))
        self._policy = Float32QEnsemblePolicy(
            checkpoints,
            device=self._device,
            action_penalty=0.0,
        )
        self._context_image_cache = _RouteAwareContextImageCache(
            self._context_image_cache,
            self._model.tokenizer,
        )
        attention = getattr(self._model.config, "_attn_implementation", None)
        if attention != "sdpa":
            raise RuntimeError(f"model must use SDPA, got {attention!r}")
        runtime_contract = {
            "schema": SCHEMA,
            "arm": "B858",
            "q_stage": "q3",
            "q_contract": contract,
            "route_conditioning": "route RPC polyline to dynamic Alpamayo prompt",
            "fixed_temporal_cache_ticks": int(os.environ["JM_FIXED_CACHE_TICKS"]),
            "same_generation_coc_and_perplexity": True,
            "generation_seeds": list(GENERATION_SEEDS),
            "generation_top_p": GENERATION_TOP_P,
            "generation_temperature": GENERATION_TEMPERATURE,
            "generation_max_tokens": GENERATION_MAX_TOKENS,
            "diffusion_seed": DIFFUSION_SEED,
            "q_action_penalty": 0.0,
            "attention_implementation": attention,
        }
        _update_runtime_report(b858_q3_route_runtime=runtime_contract)
        self._append_audit(
            {
                "schema": SCHEMA,
                "event": "model_loaded",
                "status": "complete",
                "created_at": _utc_now(),
                **runtime_contract,
            }
        )

    def _append_audit(self, payload: dict[str, Any]) -> None:
        _append_jsonl(self._audit_path, payload, self._audit_lock)

    def _create_cached_message(self, flattened_frames: torch.Tensor) -> list[Any]:
        return create_navigation_message(
            helper_module=self._helper,
            flattened_frames=flattened_frames,
            camera_ids=list(self._camera_ids),
            camera_name_to_index=CAMERA_NAME_TO_INDEX,
            context_length=self.context_length,
            nav_text=CONTINUE_STRAIGHT,
        )

    def _prompt_audit(
        self, model_inputs: dict[str, Any], nav_text: str
    ) -> dict[str, Any]:
        input_ids = model_inputs["tokenized_data"]["input_ids"].detach().cpu()[0]
        route_start = self._model.tokenizer.convert_tokens_to_ids(
            to_special_token("route_start")
        )
        route_end = self._model.tokenizer.convert_tokens_to_ids(
            to_special_token("route_end")
        )
        starts = torch.nonzero(input_ids == route_start).flatten().tolist()
        ends = torch.nonzero(input_ids == route_end).flatten().tolist()
        if len(starts) != 1 or len(ends) != 1 or int(ends[0]) <= int(starts[0]):
            raise RuntimeError(f"invalid route marker span: {starts=}, {ends=}")
        decoded = self._model.tokenizer.decode(
            input_ids[int(starts[0]) + 1 : int(ends[0])].tolist(),
            skip_special_tokens=False,
        ).strip()
        if decoded != nav_text:
            raise RuntimeError(f"route prompt mismatch: {decoded!r} != {nav_text!r}")
        values = np.asarray(input_ids.numpy(), dtype=np.int64)
        return {
            "nav_text": nav_text,
            "q_command": q_command(nav_text),
            "route_start_token_count": 1,
            "route_end_token_count": 1,
            "input_ids_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        }

    def _generate_valid_coc(
        self, model_inputs: dict[str, Any]
    ) -> tuple[str, float, int, int]:
        attempts: list[dict[str, Any]] = []
        for seed in GENERATION_SEEDS:
            _seed_everything(seed)
            text, perplexity, extra = modeling.generate_coc(
                self._model,
                model_inputs,
                seed=seed,
                top_p=GENERATION_TOP_P,
                temperature=GENERATION_TEMPERATURE,
                max_tokens=GENERATION_MAX_TOKENS,
            )
            cleaned = _clean_coc_text(text)
            ppl = float(perplexity) if perplexity is not None else math.nan
            token_count = int(extra.get("generated_token_count", 0))
            attempts.append(
                {
                    "seed": seed,
                    "nonempty": bool(cleaned),
                    "perplexity": ppl if math.isfinite(ppl) else None,
                    "generated_token_count": token_count,
                }
            )
            if cleaned and math.isfinite(ppl) and ppl > 0.0 and token_count > 0:
                return cleaned, ppl, seed, token_count
        raise RuntimeError(f"all same-generation CoC/PPL attempts failed: {attempts}")

    def _run_inference(
        self, model_inputs: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        started = time.perf_counter()
        call_index = self._inference_call_index
        self._inference_call_index += 1
        nav_text = current_navigation_text()
        prompt: dict[str, Any] = {}
        try:
            prompt = self._prompt_audit(model_inputs, nav_text)
            coc_text, perplexity, generation_seed, token_count = (
                self._generate_valid_coc(model_inputs)
            )
            context = modeling.prepare_forced_coc(
                self._model,
                model_inputs,
                coc_text,
                str(self._device),
                max_tokens=GENERATION_MAX_TOKENS,
            )
            _seed_everything(DIFFUSION_SEED)
            normalized_action, guidance = modeling.sample_with_policy(
                context,
                prompt["q_command"],
                perplexity,
                policy=self._policy,
                seed=DIFFUSION_SEED,
                fixed_weight=1.0,
            )
            pred_xyz, pred_rot = self._model.action_space.action_to_traj(
                normalized_action,
                context.history_xyz,
                context.history_rot,
            )
            if pred_xyz.ndim == 3 and pred_xyz.shape[0] == 1:
                pred_xyz = pred_xyz[:, None, None, :, :]
            if pred_rot.ndim == 4 and pred_rot.shape[0] == 1:
                pred_rot = pred_rot[:, None, None, :, :, :]
            if pred_xyz.ndim != 5 or pred_xyz.shape[:3] != (1, 1, 1):
                raise RuntimeError(f"unexpected prediction shape: {tuple(pred_xyz.shape)}")
            if pred_rot.ndim != 6 or pred_rot.shape[:3] != (1, 1, 1):
                raise RuntimeError(f"unexpected rotation shape: {tuple(pred_rot.shape)}")
            if not torch.isfinite(pred_xyz).all() or not torch.isfinite(pred_rot).all():
                raise RuntimeError("prediction contains non-finite values")
            selected_weights = [float(row["weight"]) for row in guidance]
            if len(selected_weights) != 10:
                raise RuntimeError(f"expected ten guidance steps: {selected_weights}")
            active = _ACTIVE_SESSION.get()
            native = pred_xyz.detach().float().cpu().numpy()
            self._append_audit(
                {
                    "schema": SCHEMA,
                    "event": "inference",
                    "status": "complete",
                    "created_at": _utc_now(),
                    "call_index": call_index,
                    "session_uuid": None if active is None else active[0],
                    "session_epoch": None if active is None else active[1],
                    "prompt": prompt,
                    "generation_seed": generation_seed,
                    "diffusion_seed": DIFFUSION_SEED,
                    "coc_sha256": hashlib.sha256(coc_text.encode()).hexdigest(),
                    "raw_perplexity": perplexity,
                    "generated_token_count": token_count,
                    "same_generation_coc_and_ppl": True,
                    "selected_weights": selected_weights,
                    "guidance": guidance,
                    "prediction_shape": list(native.shape),
                    "prediction_sha256": hashlib.sha256(native.tobytes()).hexdigest(),
                    "prediction_finite": True,
                    "inference_elapsed_s": time.perf_counter() - started,
                    "torch_peak_allocated_mib": torch.cuda.max_memory_allocated()
                    / 1024**2,
                    "torch_peak_reserved_mib": torch.cuda.max_memory_reserved()
                    / 1024**2,
                }
            )
            return pred_xyz, pred_rot, {
                "cot": np.asarray([[coc_text]], dtype=object),
                "perplexity": perplexity,
                "guidance": guidance,
            }
        except Exception as error:
            self._append_audit(
                {
                    "schema": SCHEMA,
                    "event": "inference",
                    "status": "failed",
                    "created_at": _utc_now(),
                    "call_index": call_index,
                    "prompt": prompt,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            raise


def self_test() -> dict[str, Any]:
    q_root = Path(os.environ["JM_B858_Q3_ROOT"])
    checkpoints, contract = validate_q_root(q_root)
    state = np.zeros(293, dtype=np.float32)
    state[0] = 1.0
    policy = Float32QEnsemblePolicy(checkpoints, device="cpu", action_penalty=0.0)
    selected, details = policy.select(1.2, state)
    if selected not in policy.actions or len(details["q_mean"]) != 7:
        raise RuntimeError("B858 Q3 CPU policy self-test failed")
    return {"status": "pass", "q_contract": contract, "selected_weight": selected}
