"""The existing JM W8 artifact, shared by collection and later deployment."""

import json
from pathlib import Path

import torch

EXPERIMENT = Path(__file__).resolve().parents[4]
JM_ROOT = EXPERIMENT.parent.parent
ARTIFACT = JM_ROOT / "artifacts/alpamayo15_w8_bf16_lm_head_prequantized"
ARTIFACT_SHA = "d14a050fd8b8190d1b9020121393bae89dd7653d110e9ea66c7fa40a187ef89c"
GPU_UUID = "<GPU_UUID>"
MODEL_REVISION = "7aba8293c09993f2e125c6819df05d7fa3e873ea"
SCALE_SOURCE = (
    JM_ROOT
    / "experiments/0903_nurec_2601_gt_timed_coc_cfg_ade/outputs/reward_scales.json"
)


def load_w8(device="cuda:0", attention="sdpa"):
    from alpamayo1_5 import helper
    from alpasim_jm.alpamayo15_prequantized_w8 import (
        PROCESSOR_ASSET_RELATIVE_PATH,
        CpuOffloadedEmbedding,
        load_prequantized_checkpoint,
    )
    from transformers import AutoProcessor

    from .common import MODEL_ID, sha256, verify_gpu_contract

    if device != "cuda:0" or attention != "sdpa":
        raise ValueError("W8 is locked to GPU1/cuda:0 and SDPA")
    placement = verify_gpu_contract()
    manifest = ARTIFACT / "prequantized_w8_manifest.json"
    if sha256(manifest) != ARTIFACT_SHA:
        raise RuntimeError("JM W8 artifact manifest changed")
    source = json.loads(manifest.read_text())["source"]
    if source["revision"] != MODEL_REVISION or source["repo_id"] != MODEL_ID:
        raise RuntimeError("W8 source model/revision mismatch")
    model, summary = load_prequantized_checkpoint(
        ARTIFACT,
        device=torch.device(device),
        dtype=torch.bfloat16,
        verify_hashes=True,
        strict_versions=True,
    )
    if (
        summary["artifact_manifest_sha256"] != ARTIFACT_SHA
        or summary["quantized_linear_count"] != 252
        or summary["runtime_quantize_calls"] != 0
        or not summary["preserved_domains_validated"]
    ):
        raise RuntimeError("JM W8 loading contract mismatch")
    if not isinstance(model.vlm.get_input_embeddings(), CpuOffloadedEmbedding):
        raise TypeError("JM BF16 CPU embedding offload is missing")
    if getattr(model.config, "_attn_implementation", None) != "sdpa":
        raise RuntimeError("W8 attention is not SDPA")
    model.eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(
        ARTIFACT / PROCESSOR_ASSET_RELATIVE_PATH,
        min_pixels=helper.MIN_PIXELS,
        max_pixels=helper.MAX_PIXELS,
        local_files_only=True,
    )
    processor.tokenizer = model.tokenizer
    placement.update(
        {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "quantization": "W8_JM",
            "artifact": str(ARTIFACT),
            "artifact_manifest_sha256": ARTIFACT_SHA,
            "attention": attention,
            "dtype": "BF16 with 252 LLM INT8 weight-only projections",
            "nav_cfg": False,
            "backbone_trainable_parameters": 0,
            "load_summary": summary,
        }
    )
    return model, processor, helper, placement
