"""Alpamayo 1.5 loading, forced-CoC prefills, and CoC-CFG diffusion."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from .constants import NUM_DIFFUSION_STEPS
from .q_policy import QEnsemblePolicy, make_state
from .types import Scene
from .view_transform.calibrations import PAI_CAM_INDICES, PAI_CAM_NAMES

_SPECIAL_TOKEN = re.compile(r"<\|[^>]+?\|>")


def load_alpamayo(
    model_id: str, device: str = "cuda:0", attention: str | None = None, revision: str | None = None
):
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    kwargs = {"dtype": torch.bfloat16}
    if revision is not None:
        kwargs["revision"] = revision
    if attention:
        kwargs["attn_implementation"] = attention
    model = Alpamayo1_5.from_pretrained(model_id, **kwargs).to(device)
    model.eval()
    return model, helper.get_processor(model.tokenizer), helper


def scene_to_model_input(
    scene: Scene, processor, helper, device: str, frames_per_camera: int = 4
) -> dict[str, Any]:
    frames, camera_indices = [], []
    for camera, camera_index in zip(PAI_CAM_NAMES, PAI_CAM_INDICES):
        if camera not in scene.images_pai:
            continue
        images = scene.images_pai[camera]
        if images.ndim == 3:
            images = images[None]
        if len(images) < frames_per_camera:
            images = np.concatenate(
                [np.repeat(images[-1:], frames_per_camera - len(images), axis=0), images]
            )
        frames.append(torch.from_numpy(images[-frames_per_camera:]).permute(0, 3, 1, 2))
        camera_indices.append(camera_index)
    if len(frames) < 2:
        raise ValueError(f"Scene {scene.scene_id} has fewer than two transformed cameras")
    flat_frames = torch.stack(frames).flatten(0, 1)
    messages = helper.create_message(
        frames=flat_frames,
        camera_indices=torch.asarray(camera_indices, dtype=torch.long),
        num_frames_per_camera=frames_per_camera,
        nav_text=scene.command,
    )
    tokenized = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
    )
    history_xyz = torch.from_numpy(scene.ego_history_xyz).float().unsqueeze(0).unsqueeze(0)
    history_rot = torch.from_numpy(scene.ego_history_rot).float().unsqueeze(0).unsqueeze(0)
    return helper.to_device(
        {
            "tokenized_data": tokenized,
            "ego_history_xyz": history_xyz,
            "ego_history_rot": history_rot,
        },
        device,
    )


def generate_coc(
    model,
    model_input: dict[str, Any],
    seed: int | None = 42,
    top_p: float = 0.8,
    temperature: float = 0.8,
    max_tokens: int = 128,
) -> tuple[str, float | None, dict[str, Any]]:
    """Generate Alpamayo's native CoC and its generated-token perplexity.

    The public Alpamayo checkpoint does not expose perplexity in its returned
    ``extra`` dictionary.  Q2B04 calculated it directly from the generation
    logits, so this implementation performs only the native VLM generation
    (no unused diffusion rollout) and applies that exact calculation.
    """
    from transformers import LogitsProcessorList, StoppingCriteriaList
    from alpamayo1_5.models.alpamayo1_5 import ExpertLogitsProcessor
    from alpamayo1_5.models.token_utils import (
        StopAfterEOS,
        extract_text_tokens,
        replace_padding_after_eos,
        to_special_token,
    )

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    data = copy.deepcopy(model_input)
    history_xyz = data["ego_history_xyz"]
    history_rot = data["ego_history_rot"]
    tokenized = data["tokenized_data"]
    input_ids = tokenized.pop("input_ids")
    input_ids = model.fuse_traj_tokens(
        input_ids,
        {"ego_history_xyz": history_xyz, "ego_history_rot": history_rot},
    )
    prompt_length = int(input_ids.shape[1])
    generation_config = copy.deepcopy(model.vlm.generation_config)
    generation_config.top_p = top_p
    generation_config.temperature = temperature
    generation_config.do_sample = True
    generation_config.num_return_sequences = 1
    generation_config.max_new_tokens = max_tokens
    generation_config.output_logits = True
    generation_config.return_dict_in_generate = True
    generation_config.top_k = None
    generation_config.pad_token_id = model.tokenizer.pad_token_id
    stop_id = model.tokenizer.convert_tokens_to_ids(to_special_token("traj_future_start"))
    with torch.no_grad():
        output = model.vlm.generate(
            input_ids=input_ids,
            generation_config=generation_config,
            stopping_criteria=StoppingCriteriaList([StopAfterEOS(eos_token_id=stop_id)]),
            logits_processor=LogitsProcessorList(
                [
                    ExpertLogitsProcessor(
                        traj_token_offset=model.config.traj_token_start_idx,
                        traj_vocab_size=model.config.traj_vocab_size,
                    )
                ]
            ),
            **tokenized,
        )
    sequences = replace_padding_after_eos(
        output.sequences,
        eos_token_id=stop_id,
        pad_token_id=model.tokenizer.pad_token_id,
    )
    extra = extract_text_tokens(model.tokenizer, sequences)
    cot = np.asarray(extra.get("cot", []), dtype=object).reshape(-1)
    text = str(cot[0]) if cot.size else ""
    logits = tuple(output.logits or ())
    perplexity = None
    if logits:
        logits_stack = torch.stack(logits, dim=1)
        generated = sequences[:, prompt_length : prompt_length + logits_stack.shape[1]]
        log_probability = torch.nn.functional.log_softmax(logits_stack.float(), dim=-1)
        token_log_probability = log_probability.gather(2, generated.unsqueeze(-1)).squeeze(-1)
        valid = generated != model.tokenizer.pad_token_id
        mean_log_probability = (token_log_probability * valid).sum(dim=-1) / valid.sum(
            dim=-1
        ).clamp(min=1)
        perplexity = float(torch.exp(-mean_log_probability)[0].detach().cpu())
    extra["perplexity"] = perplexity
    extra["generated_token_count"] = len(logits)
    del output, logits
    return text, perplexity, extra


def _move_cache(cache, device: str):
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys.to(device)
            if getattr(layer, "values", None) is not None:
                layer.values = layer.values.to(device)
    elif hasattr(cache, "key_cache"):
        cache.key_cache = [value.to(device) for value in cache.key_cache]
        cache.value_cache = [value.to(device) for value in cache.value_cache]
    return cache


def _step_function(
    model,
    cache,
    prefill: int,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    device: str,
):
    token_count = model.action_space.get_action_space_dims()[0]
    dtype = next(model.parameters()).dtype
    extra = {"is_causal": False} if model.config.expert_non_causal_attention else {}

    def step(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        embedding = model.action_in_proj(x.to(device, dtype), t.to(device, dtype))
        if embedding.dim() == 2:
            embedding = embedding.view(batch, token_count, -1)
        output = model.expert(
            inputs_embeds=embedding,
            position_ids=position_ids,
            past_key_values=cache,
            attention_mask=attention_mask,
            use_cache=True,
            **extra,
        )
        cache.crop(prefill)
        return model.action_out_proj(output.last_hidden_state[:, -token_count:]).view(
            -1, *model.action_space.get_action_space_dims()
        )

    return step


@dataclass
class DiffusionContext:
    model: Any
    cache_coc: Any
    cache_prompt: Any
    coc_prefill: int
    prompt_prefill: int
    step_coc: Callable
    step_prompt: Callable
    history_xyz: torch.Tensor
    history_rot: torch.Tensor
    device: str

    def velocities(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.cache_coc.crop(self.coc_prefill)
        self.cache_prompt.crop(self.prompt_prefill)
        conditional = self.step_coc(x, t)
        self.cache_coc.crop(self.coc_prefill)
        unconditional = self.step_prompt(x, t)
        self.cache_prompt.crop(self.prompt_prefill)
        return conditional, unconditional

    def trajectory(self, normalized_action: torch.Tensor) -> np.ndarray:
        xyz, _ = self.model.action_space.action_to_traj(
            normalized_action, self.history_xyz, self.history_rot
        )
        return xyz.detach().float().cpu().numpy()[0]


def prepare_forced_coc(
    model, model_input: dict[str, Any], coc_text: str, device: str, max_tokens: int = 128
) -> DiffusionContext:
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from alpamayo1_5.models.token_utils import to_special_token

    data = copy.deepcopy(model_input)
    history_xyz = data["ego_history_xyz"].to(device)
    history_rot = data["ego_history_rot"].to(device)
    tokenized = data["tokenized_data"]
    input_ids = tokenized.pop("input_ids").to(device)
    input_ids = model.fuse_traj_tokens(
        input_ids, {"ego_history_xyz": history_xyz, "ego_history_rot": history_rot}
    )
    tokenized = {
        key: value.to(device) if hasattr(value, "to") else value for key, value in tokenized.items()
    }
    prompt_length = int(input_ids.shape[1])
    cleaned = (
        " ".join(_SPECIAL_TOKEN.sub(" ", coc_text).split())
        or "Continue safely according to the visible scene and route."
    )
    coc_ids = model.tokenizer.encode(cleaned, add_special_tokens=False)[:max_tokens]
    suffix = coc_ids + [
        model.tokenizer.convert_tokens_to_ids(to_special_token("cot_end")),
        model.tokenizer.convert_tokens_to_ids(to_special_token("traj_future_start")),
    ]
    suffix_tensor = torch.asarray(suffix, dtype=torch.long, device=device).unsqueeze(0)
    full_ids = torch.cat([input_ids, suffix_tensor], dim=1)
    full_length = int(full_ids.shape[1])
    prompt_attention = tokenized.get("attention_mask", torch.ones_like(input_ids)).to(device)
    full_attention = torch.cat([prompt_attention, torch.ones_like(suffix_tensor)], dim=1)
    full_args, prompt_args = dict(tokenized), dict(tokenized)
    full_args["attention_mask"], prompt_args["attention_mask"] = full_attention, prompt_attention
    with torch.no_grad():
        full_output = model.vlm(input_ids=full_ids, use_cache=True, logits_to_keep=1, **full_args)
        prompt_output = model.vlm(
            input_ids=input_ids, use_cache=True, logits_to_keep=1, **prompt_args
        )
    expert_device = str(next(model.expert.parameters()).device)
    cache_coc = _move_cache(full_output.past_key_values, expert_device)
    cache_prompt = _move_cache(prompt_output.past_key_values, expert_device)
    rope_coc = getattr(full_output, "rope_deltas", None)
    if rope_coc is None:
        rope_coc = getattr(model.vlm.model, "rope_deltas")
    rope_prompt = getattr(prompt_output, "rope_deltas", None)
    if rope_prompt is None:
        rope_prompt = getattr(model.vlm.model, "rope_deltas")
    token_count = model.action_space.get_action_space_dims()[0]
    dtype = next(model.parameters()).dtype

    def position(prefill: int, rope, attention):
        offset = torch.full((1,), prefill, dtype=torch.long, device=expert_device)
        position_ids, mask = Alpamayo1_5._build_expert_pos_ids_and_attn_mask(
            offset=offset,
            rope_deltas=rope.to(expert_device),
            kv_cache_seq_len=prefill,
            n_diffusion_tokens=token_count,
            b_star=1,
            device=expert_device,
            prefix_mask=attention.to(expert_device),
        )
        return position_ids, mask.to(dtype=dtype)

    position_coc, attention_coc = position(full_length, rope_coc, full_attention)
    position_prompt, attention_prompt = position(prompt_length, rope_prompt, prompt_attention)
    return DiffusionContext(
        model=model,
        cache_coc=cache_coc,
        cache_prompt=cache_prompt,
        coc_prefill=full_length,
        prompt_prefill=prompt_length,
        step_coc=_step_function(
            model, cache_coc, full_length, position_coc, attention_coc, expert_device
        ),
        step_prompt=_step_function(
            model, cache_prompt, prompt_length, position_prompt, attention_prompt, expert_device
        ),
        history_xyz=history_xyz[:, -1].to(expert_device),
        history_rot=history_rot[:, -1].to(expert_device),
        device=expert_device,
    )


def guided_velocity(v_coc: torch.Tensor, v_prompt: torch.Tensor, weight: float) -> torch.Tensor:
    return v_prompt + float(weight) * (v_coc - v_prompt)


def sample_with_policy(
    context: DiffusionContext,
    command: str,
    scene_feature: float,
    policy: QEnsemblePolicy | None,
    seed: int = 42,
    steps: int = NUM_DIFFUSION_STEPS,
    fixed_weight: float = 1.0,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    x = torch.randn(1, *context.model.diffusion.x_dims, device=context.device)
    time = torch.linspace(0.0, 1.0, steps + 1, device=context.device)
    previous = float(fixed_weight)
    log: list[dict[str, Any]] = []
    for index in range(steps):
        dt_scalar = time[index + 1] - time[index]
        shape = (1,) + (1,) * len(context.model.diffusion.x_dims)
        t = time[index].view(shape)
        dt = dt_scalar.view(shape)
        v_coc, v_prompt = context.velocities(x, t)
        if policy is None:
            weight, details = float(fixed_weight), {}
        else:
            state = make_state(
                command,
                index,
                steps,
                float(time[index]),
                float(dt_scalar),
                1.0,
                previous,
                x,
                v_coc,
                v_prompt,
            )
            weight, details = policy.select(scene_feature, state)
        x = (x + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, weight)).detach()
        previous = weight
        log.append({"step": index, "weight": weight, **details})
    return x, log
