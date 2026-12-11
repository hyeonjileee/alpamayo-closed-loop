# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 1.5 prompt helpers for ordinary navigation conditioning.

The JM adaptive image cache intentionally keeps the non-image processor output
as a template.  Route text is dynamic, however, so callers must replace the
cached route section before every inference.  This module keeps that operation
small, explicit, and independently testable.
"""

from __future__ import annotations

import re
from typing import Any

import torch

CONTINUE_STRAIGHT = "Continue straight"
_ROUTE_START = "<|route_start|>"
_ROUTE_END = "<|route_end|>"
_NAV_TEXT_PATTERN = re.compile(
    r"(?:Continue straight|Turn (?:left|right) in (?:[5-9]|[12][0-9]|3[0-9]|40)m)"
)


def validate_navigation_text(nav_text: str) -> str:
    """Validate the deliberately narrow Alpamayo navigation vocabulary."""

    if _NAV_TEXT_PATTERN.fullmatch(nav_text) is None:
        raise ValueError(f"unsupported Alpamayo navigation text: {nav_text!r}")
    return nav_text


def create_navigation_message(
    *,
    helper_module: Any,
    flattened_frames: torch.Tensor,
    camera_ids: list[str],
    camera_name_to_index: dict[str, int],
    context_length: int,
    nav_text: str,
) -> list[Any]:
    """Build the stock Alpamayo 1.5 camera-index prompt with route text."""

    validate_navigation_text(nav_text)
    sorted_camera_ids = sorted(
        camera_ids,
        key=lambda camera_id: camera_name_to_index[camera_id],
    )
    camera_indices = torch.tensor(
        [camera_name_to_index[camera_id] for camera_id in sorted_camera_ids]
    )
    return helper_module.create_message(
        flattened_frames,
        camera_indices,
        num_frames_per_camera=context_length,
        nav_text=nav_text,
    )


def _encode(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.detach().cpu().tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("route token encoding unexpectedly returned a batch")
        encoded = encoded[0]
    return [int(token_id) for token_id in encoded]


def replace_cached_navigation_tokens(
    tokenized_data: dict[str, Any],
    *,
    tokenizer: Any,
    nav_text: str,
    template_nav_text: str = CONTINUE_STRAIGHT,
) -> dict[str, Any]:
    """Return cached processor output with an exact, current route section.

    Only sequence tensors are copied; cached image tensors are deliberately
    shared.  The function fails loudly if the known template cannot be found,
    which is safer than silently running inference with stale navigation.
    """

    validate_navigation_text(nav_text)
    validate_navigation_text(template_nav_text)
    input_ids = tokenized_data.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise TypeError("tokenized_data['input_ids'] must be a rank-2 tensor")
    if input_ids.shape[0] != 1:
        raise ValueError("cached Alpamayo route replacement requires batch size one")

    template_section = f"{_ROUTE_START}{template_nav_text}{_ROUTE_END}"
    desired_section = f"{_ROUTE_START}{nav_text}{_ROUTE_END}"
    original = [int(value) for value in input_ids[0].detach().cpu().tolist()]
    decoded = tokenizer.decode(
        original,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if decoded.count(template_section) != 1:
        raise RuntimeError(
            "cached prompt must contain exactly one navigation route section; "
            f"found {decoded.count(template_section)}"
        )
    # Byte-level tokenization can merge across the route marker boundary, so
    # replacing an isolated token subsequence is not generally exact.  A
    # decode/encode round trip is cheap compared with image processing and lets
    # us prove the cached sequence is lossless before changing it.
    if _encode(tokenizer, decoded) != original:
        raise RuntimeError("cached prompt is not losslessly round-trippable")
    desired_ids = _encode(tokenizer, decoded.replace(template_section, desired_section))

    replaced_ids = torch.tensor(
        desired_ids,
        dtype=input_ids.dtype,
        device=input_ids.device,
    ).unsqueeze(0)
    result = dict(tokenized_data)
    result["input_ids"] = replaced_ids

    attention_mask = tokenized_data.get("attention_mask")
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor):
            raise TypeError("tokenized_data['attention_mask'] must be a tensor")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must align with cached input_ids")
        if not bool(torch.all(attention_mask != 0)):
            raise RuntimeError("cached batch-one prompt unexpectedly contains padding")
        result["attention_mask"] = torch.ones(
            replaced_ids.shape,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )

    ignored_sequence_keys = {"input_ids", "attention_mask"}
    for key, value in tokenized_data.items():
        if key in ignored_sequence_keys or not isinstance(value, torch.Tensor):
            continue
        if value.ndim == 2 and value.shape == input_ids.shape:
            raise RuntimeError(
                f"unsupported token-aligned processor field during route replacement: {key}"
            )
    return result


__all__ = [
    "CONTINUE_STRAIGHT",
    "create_navigation_message",
    "replace_cached_navigation_tokens",
    "validate_navigation_text",
]
