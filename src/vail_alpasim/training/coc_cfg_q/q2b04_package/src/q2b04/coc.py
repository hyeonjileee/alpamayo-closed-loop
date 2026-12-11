"""Generate the two scene inputs used by Q2B04.

The forced CoC text comes from the Qwen VLM backbone with a front-camera-only
prompt.  The scalar scene feature is the perplexity of Alpamayo's separate,
native CoC rollout.  The two generations must not be conflated.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import torch
from PIL import Image

from .data import load_scene
from .modeling import generate_coc, load_alpamayo, scene_to_model_input
from .utils import write_json

FRONT_CAMERA = "camera_front_wide_120fov"
PROMPT = """Navigation command: {command}

Based only on the {camera} video above, write a concise chain-of-causation reasoning for the ego vehicle's next 5 seconds safe driving action. The frame interval is {frame_interval_s:.2f} seconds; frames are ordered from oldest to current with timestamps {timestamps}. Mention relevant traffic, lane, object, and motion cues visible from the front camera. Do not output coordinates, trajectory tokens, XML tags, or headings. Use one or two sentences only."""
RETRY_SUFFIX = (
    '\n\nThis is a retry because a one-word answer is invalid. Do not answer with "Low" '
    "or any single driving label. Write exactly one complete sentence of at least 12 words "
    "explaining visible front-camera cues and the safe next action for the ego vehicle."
)
FALLBACK = {
    "Go Straight": "The ego vehicle should continue forward while maintaining its lane and adjusting speed for visible traffic, road alignment, and nearby obstacles.",
    "Turn Left": "The ego vehicle should prepare for a safe left turn while checking the lane, oncoming traffic, pedestrians, and visible road boundaries.",
    "Turn Right": "The ego vehicle should prepare for a safe right turn while checking the curb, lane boundary, nearby vehicles, pedestrians, and forward traffic.",
}


def _qwen_messages(scene, prompt_suffix: str = "") -> tuple[list[dict], dict]:
    frames = np.asarray(scene.images_pai[FRONT_CAMERA])[-4:]
    if len(frames) < 4:
        frames = np.concatenate([np.repeat(frames[:1], 4 - len(frames), axis=0), frames])
    timestamps = [-0.3, -0.2, -0.1, 0.0]
    timestamp_text = ", ".join(
        f"frame {index}: t={value:+.2f}s" for index, value in enumerate(timestamps)
    )
    video_metadata = {
        "total_num_frames": 4,
        "fps": 10.0,
        "duration": 0.4,
        "frames_indices": [0, 1, 2, 3],
        "height": int(frames.shape[1]),
        "width": int(frames.shape[2]),
    }
    content = [
        {
            "type": "text",
            "text": (
                "Front camera video only. Frames are ordered from oldest to newest. "
                "The interval between adjacent frames is 0.10 seconds (10.00 FPS). "
                f"Relative timestamps are: {timestamp_text}. "
            ),
        },
        {"type": "video", "video": [Image.fromarray(frame) for frame in frames]},
        {
            "type": "text",
            "text": PROMPT.format(
                command=scene.command or "Go Straight",
                camera="Front camera",
                frame_interval_s=0.1,
                timestamps=timestamp_text,
            ) + prompt_suffix,
        },
    ]
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a driving assistant that reasons about safe ego-vehicle behavior from front-camera driving video."}],
        },
        {"role": "user", "content": content},
    ]
    return messages, video_metadata


def _clean_qwen_text(text: str) -> str:
    value = str(text or "")
    cuts = [index for marker in ("<|cot_end|>", "<|traj_future_start|>") if (index := value.find(marker)) >= 0]
    trajectory_token = re.search(r"<i\d+>", value)
    if trajectory_token:
        cuts.append(trajectory_token.start())
    if cuts:
        value = value[: min(cuts)]
    return " ".join(value.replace("<|cot_start|>", " ").replace("<|cot_end|>", " ").split())


def generate_external_qwen_coc(model, processor, scene, prompt_suffix: str = "") -> str:
    """Generate the official front-video external CoC from ``model.vlm``."""
    messages, video_metadata = _qwen_messages(scene, prompt_suffix)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        video_metadata=[[video_metadata]],
        do_sample_frames=False,
        add_generation_prompt=True,
    )
    device = next(model.vlm.parameters()).device
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    with torch.no_grad():
        generated = model.vlm.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.6,
            top_p=0.98,
        )
    input_length = int(inputs["input_ids"].shape[1])
    text = processor.batch_decode(
        generated[:, input_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0]
    return _clean_qwen_text(text)


def load_coc(path: str | Path) -> tuple[str, float]:
    import json

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    text = str(payload.get("coc_text") or payload.get("cot_text") or "")
    perplexity = float(payload["perplexity"])
    if not text or not np.isfinite(perplexity):
        raise ValueError(f"Invalid CoC/PPL record: {path}")
    return text, perplexity


def generate_directory(
    scene_dir: str | Path,
    output_dir: str | Path,
    model_id: str,
    device: str = "cuda:0",
    attention: str | None = None,
    overwrite: bool = False,
    max_scenes: int | None = None,
) -> dict:
    scenes = sorted(Path(scene_dir).glob("*.npz"))
    if max_scenes is not None:
        scenes = scenes[:max_scenes]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model, processor, helper = load_alpamayo(model_id, device=device, attention=attention)
    complete = skipped = errors = 0
    for scene_path in scenes:
        target = output / f"{scene_path.stem}.json"
        if target.exists() and not overwrite:
            skipped += 1
            continue
        try:
            scene = load_scene(scene_path)
            model_input = scene_to_model_input(scene, processor, helper, device)
            text = generate_external_qwen_coc(model, processor, scene)
            attempts = [{"attempt": 0, "text": text, "invalid": text.strip() == "Low"}]
            if text.strip() == "Low":
                text = generate_external_qwen_coc(model, processor, scene, RETRY_SUFFIX)
                attempts.append({"attempt": 1, "text": text, "invalid": text.strip() == "Low"})
            fallback_used = not text or text.strip() == "Low"
            if fallback_used:
                text = FALLBACK.get(scene.command, FALLBACK["Go Straight"])
            _native_text, perplexity, native_extra = generate_coc(model, model_input)
            if perplexity is None or not np.isfinite(perplexity):
                raise RuntimeError("Alpamayo did not return a finite generated-token perplexity")
            write_json(
                target,
                {
                    "scene_id": scene.scene_id, "command": scene.command, "coc_text": text,
                    "perplexity": perplexity,
                    "source_model": "Qwen/Qwen3-VL-8B-Instruct (Alpamayo VLM backbone)",
                    "perplexity_source": "Alpamayo native CoC generated-token logits",
                    "generation": {
                        "seed": 42, "top_p": 0.98, "temperature": 0.6, "max_tokens": 128,
                        "camera": FRONT_CAMERA, "n_frames": 4, "retry_attempts": attempts,
                        "fallback_used": fallback_used,
                        "native_perplexity_top_p": 0.8,
                        "native_perplexity_temperature": 0.8,
                        "native_generated_token_count": native_extra.get("generated_token_count"),
                    },
                },
            )
            complete += 1
        except Exception as error:
            errors += 1
            write_json(output / f"{scene_path.stem}.error.json", {"scene_id": scene_path.stem, "error": repr(error)})
    summary = {"requested": len(scenes), "complete": complete, "skipped": skipped, "errors": errors}
    write_json(output / "manifest.json", summary)
    return summary
