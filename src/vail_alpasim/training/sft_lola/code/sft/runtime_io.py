"""Load the submission model and build its inputs — inside the submission image.

Everything here imports the runtime's own code so training sees exactly what
inference sees. It must run inside `jm-a15-b858q3-route:20260923-v1`, which has
the bundle (/app/jm_fixed32), the B858 overlay (/app/jm_b858q3), the W8 artifact
(/app/alpamayo15_w8_bundle/artifacts/...), the vendored torchao, and the library
versions the artifact manifest pins (accelerate 1.14.0, transformers 4.57.1,
torch 2.8.0+cu128).

What it gives the trainer:

  load_model()        the W8 Alpamayo 1.5 with the B858 Q3 runtime's own loader
  build_inputs()      images + ego history + nav text -> the model_inputs dict
                      the driver passes to inference (chat template, traj tokens)
  make_context()      model_inputs + CoC text -> DiffusionContext, i.e. the two
                      prefilled KV caches (forced-CoC and prompt-only) and the
                      expert step functions. The VLM prefill runs under no_grad;
                      the expert steps do not, so gradients reach the expert only.
  gt_action()         GT future trajectory -> normalized (64, 2) action label
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

BUNDLE = Path(os.environ.get("JM_A15_W8_BUNDLE_ROOT", "/app/jm_fixed32"))
OVERLAY = Path("/app/jm_b858q3")
ARTIFACT = Path(os.environ.get("JM_A15_W8_ARTIFACT",
                               "/app/alpamayo15_w8_bundle/artifacts/alpamayo15_w8_bf16_lm_head_prequantized"))
for p in (OVERLAY, BUNDLE, BUNDLE / "vendor"):  # vendor first for torchao, as the driver does
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import torch  # noqa: E402

CAMERAS = ["camera_cross_left_120fov", "camera_front_wide_120fov",
           "camera_cross_right_120fov", "camera_front_tele_30fov"]
CONTEXT_LENGTH = 4
NUM_HISTORY_STEPS = 16
HISTORY_TIME_STEP = 0.1


def load_model(device: str = "cuda:0", *, strict_versions: bool = True, with_report: bool = False):
    """The same model object the driver serves from, without the gRPC layer.

    The loader returns (model, report); the report records the manifest and
    quantization audit, which we keep for provenance.
    """
    import torchao  # noqa: F401  (vendored; must import before transformers quantization paths)
    from alpamayo15_runtime.loader import load_prequantized_checkpoint

    model, report = load_prequantized_checkpoint(
        ARTIFACT, device=torch.device(device), dtype=torch.bfloat16, strict_versions=strict_versions)
    model.eval()
    return (model, report) if with_report else model


def load_processor(model=None):
    """The runtime's processor: the artifact's own assets, with the model's
    tokenizer swapped in (alpamayo15_runtime/model.py:86-93)."""
    from transformers import AutoProcessor
    from alpamayo1_5.helper import MAX_PIXELS, MIN_PIXELS
    from alpamayo15_runtime.loader import PROCESSOR_ASSET_RELATIVE_PATH

    processor = AutoProcessor.from_pretrained(
        (ARTIFACT / PROCESSOR_ASSET_RELATIVE_PATH).resolve(),
        min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, local_files_only=True)
    if model is not None:
        processor.tokenizer = model.tokenizer
    return processor


def build_inputs(model, processor, images: dict[str, list[np.ndarray]],
                 ego_history_xyz: torch.Tensor, ego_history_rot: torch.Tensor,
                 nav_text: str, device: str) -> dict[str, Any]:
    """images: camera id -> CONTEXT_LENGTH uint8 HWC frames, oldest first.

    Follows AlpamayoBaseModel.predict (alpasim_driver/models/alpamayo_base.py:376-483)
    and the B858 route prompt (route_nav.alpamayo15.create_navigation_message):
    cameras sorted by CAMERA_NAME_TO_INDEX, frames stacked (n_cam, n_frame, C, H, W)
    as uint8 and flattened, the 1.5 chat template with camera ids and frame numbers,
    and nav_text inside the <|route_start|>..<|route_end|> span.
    """
    from alpamayo1_5 import helper
    from alpasim_driver.models.alpamayo_base import CAMERA_NAME_TO_INDEX
    from route_nav.alpamayo15 import create_navigation_message

    order = sorted(CAMERAS, key=lambda c: CAMERA_NAME_TO_INDEX[c])
    stacked = []
    for cam in order:
        got = images[cam]
        if len(got) != CONTEXT_LENGTH:
            raise ValueError(f"{cam}: expected {CONTEXT_LENGTH} frames, got {len(got)}")
        stacked.append(torch.stack([torch.from_numpy(img).permute(2, 0, 1) for img in got]))
    image_frames = torch.stack(stacked)                      # (n_cam, n_frame, C, H, W) uint8
    messages = create_navigation_message(
        helper_module=helper, flattened_frames=image_frames.flatten(0, 1),
        camera_ids=list(CAMERAS), camera_name_to_index=CAMERA_NAME_TO_INDEX,
        context_length=CONTEXT_LENGTH, nav_text=nav_text)
    tokenized = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, continue_final_message=True,
        return_dict=True, return_tensors="pt")
    model_inputs = {"tokenized_data": tokenized,
                    "ego_history_xyz": ego_history_xyz,
                    "ego_history_rot": ego_history_rot}
    return helper.to_device(model_inputs, device)


def check_route_span(model, model_inputs: dict[str, Any], nav_text: str) -> str:
    """The driver asserts the route span decodes back to nav_text
    (jm_b858q3_runtime/model.py _prompt_audit). Same check, same failure mode."""
    from alpamayo1_5.models.token_utils import to_special_token

    ids = model_inputs["tokenized_data"]["input_ids"].detach().cpu()[0]
    start = model.tokenizer.convert_tokens_to_ids(to_special_token("route_start"))
    end = model.tokenizer.convert_tokens_to_ids(to_special_token("route_end"))
    s = torch.nonzero(ids == start).flatten().tolist()
    e = torch.nonzero(ids == end).flatten().tolist()
    if len(s) != 1 or len(e) != 1 or e[0] <= s[0]:
        raise RuntimeError(f"invalid route marker span: {s=}, {e=}")
    decoded = model.tokenizer.decode(ids[s[0] + 1:e[0]].tolist(), skip_special_tokens=False).strip()
    if decoded != nav_text:
        raise RuntimeError(f"route prompt mismatch: {decoded!r} != {nav_text!r}")
    return decoded


def make_context(model, model_inputs: dict[str, Any], coc_text: str, device: str):
    """Prefill both CFG branches. The VLM runs under no_grad inside."""
    from q2b04 import modeling
    return modeling.prepare_forced_coc(model, model_inputs, coc_text, device, max_tokens=128)


def reset_cache(context, branch: str = "coc") -> None:
    """Crop a prefilled cache back to its prompt and cut it loose from autograd.

    The expert appends its own K/V to the cache each forward. `crop` restores the
    length, but the restored slice is still a node of that forward's graph, so a
    second backward would walk a freed graph. The prefill itself was built under
    no_grad, so detaching loses nothing and makes each step independent.
    """
    cache, prefill = ((context.cache_coc, context.coc_prefill) if branch == "coc"
                      else (context.cache_prompt, context.prompt_prefill))
    cache.crop(prefill)
    for layer in getattr(cache, "layers", []):
        if getattr(layer, "keys", None) is not None:
            layer.keys = layer.keys.detach()
        if getattr(layer, "values", None) is not None:
            layer.values = layer.values.detach()


def velocity(context, x: torch.Tensor, t: torch.Tensor, branch: str = "coc") -> torch.Tensor:
    """One expert forward on a prefilled branch, leaving the cache reusable."""
    reset_cache(context, branch)
    v = (context.step_coc if branch == "coc" else context.step_prompt)(x, t)
    reset_cache(context, branch)
    return v


def gt_action(model, history_xyz: torch.Tensor, history_rot: torch.Tensor,
              future_xyz: torch.Tensor, future_rot: torch.Tensor) -> torch.Tensor:
    """GT future -> normalized (B, 64, 2) action, the training label.

    traj_to_action runs in float32 with autocast off (Cholesky solves inside).
    """
    with torch.autocast("cuda", enabled=False), torch.no_grad():
        action = model.action_space.traj_to_action(
            traj_history_xyz=history_xyz.float(), traj_history_rot=history_rot.float(),
            traj_future_xyz=future_xyz.float(), traj_future_rot=future_rot.float(),
        )
    return action.reshape(-1, *model.action_space.get_action_space_dims())


def action_to_traj(model, action: torch.Tensor, history_xyz: torch.Tensor, history_rot: torch.Tensor):
    with torch.no_grad():
        return model.action_space.action_to_traj(action, history_xyz, history_rot)
