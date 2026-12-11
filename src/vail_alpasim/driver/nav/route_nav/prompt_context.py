# SPDX-License-Identifier: Apache-2.0

"""Thread-local navigation text hand-off from the service to a model.

AlpaSim prepares model inputs on a background inference thread.  Passing the
text through an asyncio task-local variable therefore loses it at the queue
boundary.  The service adapter binds this context in ``_run_batch`` instead,
which executes on the same thread as ``predict_batch`` and ``predict``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

DEFAULT_NAVIGATION_TEXT = "Continue straight"

_BATCH_NAVIGATION_TEXTS: ContextVar[tuple[str, ...]] = ContextVar(
    "jm_route_nav_batch_navigation_texts",
    default=(),
)
_ITEM_NAVIGATION_TEXT: ContextVar[str | None] = ContextVar(
    "jm_route_nav_item_navigation_text",
    default=None,
)


def _checked_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"navigation text must be str, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("navigation text must not be empty")
    return text


@contextmanager
def bind_navigation_texts(texts: tuple[str, ...]) -> Iterator[None]:
    """Bind the ordered navigation texts for one service inference batch."""

    if not isinstance(texts, tuple):
        raise TypeError("navigation texts must be provided as a tuple")
    checked = tuple(_checked_text(text) for text in texts)
    batch_token = _BATCH_NAVIGATION_TEXTS.set(checked)
    item_token = _ITEM_NAVIGATION_TEXT.set(None)
    try:
        yield
    finally:
        _ITEM_NAVIGATION_TEXT.reset(item_token)
        _BATCH_NAVIGATION_TEXTS.reset(batch_token)


@contextmanager
def bind_navigation_text(text: str) -> Iterator[None]:
    """Bind one item while a model iterates over a prediction batch."""

    token = _ITEM_NAVIGATION_TEXT.set(_checked_text(text))
    try:
        yield
    finally:
        _ITEM_NAVIGATION_TEXT.reset(token)


def current_navigation_texts() -> tuple[str, ...]:
    """Return the active batch texts in the same order as prediction inputs."""

    return _BATCH_NAVIGATION_TEXTS.get()


def current_navigation_text() -> str:
    """Return the item text, with a safe straight-driving default.

    A singleton batch can be consumed directly.  For a multi-item batch, the
    model adapter should use :func:`bind_navigation_text` for each item; an
    unbound item deliberately falls back to the neutral instruction instead of
    leaking a neighbouring session's instruction.
    """

    item_text = _ITEM_NAVIGATION_TEXT.get()
    if item_text is not None:
        return item_text
    batch_texts = _BATCH_NAVIGATION_TEXTS.get()
    if len(batch_texts) == 1:
        return batch_texts[0]
    return DEFAULT_NAVIGATION_TEXT


__all__ = [
    "DEFAULT_NAVIGATION_TEXT",
    "bind_navigation_text",
    "bind_navigation_texts",
    "current_navigation_text",
    "current_navigation_texts",
]
