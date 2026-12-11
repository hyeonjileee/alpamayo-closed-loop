# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""AlpaSim Alpamayo 1.5 wrapper backed only by the bundled W8 artifact."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from alpamayo1_5 import helper
from alpasim_driver.models.alpamayo1_5_model import Alpamayo15Model
from transformers import AutoProcessor

from .loader import (
    PROCESSOR_ASSET_RELATIVE_PATH,
    CpuOffloadedEmbedding,
    load_prequantized_checkpoint,
    write_json,
)

MODEL_NAME = "jm_alpamayo15_w8_bundle"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _update_runtime_report(**values: Any) -> None:
    value = os.environ.get("JM_A15_W8_GUARD_REPORT")
    if not value:
        return
    path = Path(value).expanduser().resolve()
    payload: dict[str, Any] = {}
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
    payload.update(values)
    write_json(path, payload)


class PrequantizedW8AlpamayoModel(Alpamayo15Model):
    """Stock Alpamayo 1.5 inference with strict saved-W8 initialization."""

    def __init__(
        self,
        checkpoint_path: str,
        device: torch.device,
        camera_ids: list[str],
        context_length: int = Alpamayo15Model.DEFAULT_CONTEXT_LENGTH,
        num_traj_samples: int = 1,
        top_p: float = 0.98,
        temperature: float = 0.6,
        use_classifier_free_guidance_nav: bool = False,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("the Alpamayo 1.5 W8 bundle requires a CUDA device")
        if use_classifier_free_guidance_nav:
            raise RuntimeError("CFG navigation is outside the fixed bundle contract")
        artifact = Path(checkpoint_path).expanduser().resolve()
        seed = int(os.environ.get("JM_A15_W8_SEED", "42"))
        verify_hashes = os.environ.get(
            "JM_A15_W8_VERIFY_HASHES_ON_LOAD", "0"
        ).lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        load_started = time.perf_counter()
        model, summary = load_prequantized_checkpoint(
            artifact,
            device=device,
            dtype=self.DTYPE,
            verify_hashes=verify_hashes,
            strict_versions=True,
        )

        processor_assets = (artifact / PROCESSOR_ASSET_RELATIVE_PATH).resolve()
        processor = AutoProcessor.from_pretrained(
            processor_assets,
            min_pixels=helper.MIN_PIXELS,
            max_pixels=helper.MAX_PIXELS,
            local_files_only=True,
        )
        processor.tokenizer = model.tokenizer
        embedding = model.vlm.get_input_embeddings()
        if not isinstance(embedding, CpuOffloadedEmbedding):
            raise TypeError("the loader did not preserve CPU embedding offload")

        self._use_classifier_free_guidance_nav = False
        self._quantization_summary = summary
        self._cpu_offloaded_embedding = embedding
        self._init_common(
            model=model,
            processor=processor,
            helper_module=helper,
            device=device,
            camera_ids=camera_ids,
            context_length=context_length,
            num_traj_samples=num_traj_samples,
            top_p=top_p,
            temperature=temperature,
        )

        # Model construction may consume RNG.  Reset after loading so every
        # teammate starts the exact same inference stream.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize(device)
        summary.update(
            {
                "seed": seed,
                "complete_initialization_seconds": round(
                    time.perf_counter() - load_started, 3
                ),
                "processor_assets": str(processor_assets),
                "stock_inference_wrapper": "Alpamayo15Model",
                "camera_prompt_format": "Alpamayo1.5 indexed-camera message",
            }
        )
        _update_runtime_report(
            status="model_loaded",
            model_loaded_at=_utc_now(),
            runtime_quantization_performed=False,
            load_summary=summary,
        )
